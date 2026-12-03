"""Fine-tuning with an arc-flux term (CPU).
Question: fine-tuning the realistic pre-trained EDSR on real VI.B pairs brings back an arc-flux bias (about -4.5 % without
adaptation, -4 to -18 % after it). Does adding a flux term to the L1 loss remove that bias, and what does it cost in PSNR?

Loss: L1(SR, HR) + lam * mean_i |F_i(SR) / F_i(HR) - 1|, where F is the background-subtracted flux inside the lensed-light
aperture of the HR image (HR > border median + 10 % of peak above it), the same quantity physics_checks.flux_report measures.
Everything else is as in adapt_fewshot.py: same start (runs/pilot/edsr_realistic_pretrained.pt), same real-pair subsets
and seeds, same steps, schedule and learning rates, and the checkpoint is still chosen on validation PSNR. lam = 0 is the
existing runs/adapt result for the same method, N and subset.

Because the loss uses the same aperture as the 10 % flux score, the test also reports flux in 5 % and 25 % apertures,
the flux-weighted ring radius and the total-image flux, which the loss does not see. Validation flux error is logged at
every evaluation. Each run writes runs/flux/<run>.json; finished runs are skipped. Split work with WORKER / NWORKERS.
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402
from adapt_fewshot import LR, Adapted, load_base  # noqa: E402
from sweep_realpairs import affine_psnr  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / ("runs/flux_smoke" if SMOKE else "runs/flux")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
STEPS = 40 if SMOKE else 1600
EVAL = 20 if SMOKE else 40
WARM = 10 if SMOKE else 80
NS = [10, 30]
SUBSETS = 3
METHODS = os.environ.get("METHODS", "tail,full").split(",")
LAMS = [float(x) for x in os.environ.get("LAMS", "0.03,0.1,0.3").split(",")]
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def border_bg_t(X, w=8):
    """Median of the border pixels per image, as physics_checks.border_bg. X: (B, 1, H, W)."""
    m = torch.ones(X.shape[-2:], dtype=torch.bool)
    m[w:-w, w:-w] = False
    return X[:, 0][:, m].median(dim=1).values


def aperture_t(HR, frac=0.1):
    bg = border_bg_t(HR)
    pk = HR.amax(dim=(1, 2, 3))
    return (HR > (bg + frac * (pk - bg))[:, None, None, None]).float()


def flux_t(X, mask):
    bg = border_bg_t(X)
    return (F.relu(X - bg[:, None, None, None]) * mask).sum(dim=(1, 2, 3))


def flux_loss(SR, HR):
    mask = aperture_t(HR)
    with torch.no_grad():
        fh = flux_t(HR, mask).clamp_min(1e-6)
    return (flux_t(SR, mask) / fh - 1).abs().mean()


def flux_extra(SR, HR):
    """Flux in apertures the loss does not use (5 % and 25 % of the HR peak above background)."""
    out = {}
    for frac in (0.05, 0.25):
        mask = P.aperture(HR, frac)
        f, _ = P.flux_and_radius(SR, mask)
        fh, _ = P.flux_and_radius(HR, mask)
        out[f"flux{int(frac * 100):02d}_rel_err_mean"] = float((f / fh - 1).mean())
    return out


def evaluate_valid(model, LRm, HR, va):
    pred = S.predict_sr(model, LRm, va, torch.device("cpu"))
    return float(S.metrics(pred, HR[va]).psnr.mean()), P.flux_report(pred, HR[va])["flux_rel_err_mean"]


def run(method, lam, idx, LRm, HR, va, seed):
    torch.manual_seed(seed)
    model = Adapted(load_base(), method)
    n_train = sum(p.numel() for p in model.trainable)
    opt = torch.optim.Adam(model.trainable, lr=LR[method], betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / WARM if s < WARM else 0.5 * (1 + np.cos(np.pi * min(1.0, (s - WARM) / (STEPS - WARM)))))
    gen = torch.Generator().manual_seed(seed)
    bs = min(16, len(idx))
    v0 = evaluate_valid(model, LRm, HR, va)
    hist = [(0, *v0)]
    best = {"psnr": v0[0], "step": 0, "state": copy.deepcopy(model.state_dict())}
    order, pos = idx[torch.randperm(len(idx), generator=gen).numpy()], 0
    terms = []
    for step in range(1, STEPS + 1):
        model.train()
        if pos + bs > len(order):
            order, pos = idx[torch.randperm(len(idx), generator=gen).numpy()], 0
        b = order[pos:pos + bs]
        pos += bs
        lr_b, hr_b = S.augment_pair(torch.from_numpy(LRm[b])[:, None], torch.from_numpy(HR[b])[:, None])
        sr = model(lr_b)
        l1 = F.l1_loss(sr, hr_b)
        fl = flux_loss(sr, hr_b)
        loss = l1 + lam * fl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        terms.append((l1.item(), fl.item()))
        if step % EVAL == 0:
            v = evaluate_valid(model, LRm, HR, va)
            hist.append((step, *v))
            if v[0] > best["psnr"]:
                best = {"psnr": v[0], "step": step, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    t = np.array(terms)
    return model, best, hist, n_train, dict(l1_first=float(t[:EVAL, 0].mean()), l1_last=float(t[-EVAL:, 0].mean()),
                                            flux_first=float(t[:EVAL, 1].mean()), flux_last=float(t[-EVAL:, 1].mean()))


def jobs():
    return [(n, s, m, lam) for n in NS for s in range(SUBSETS) for m in METHODS for lam in LAMS]


if __name__ == "__main__":
    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LRm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
    sp = S.load_split("b")
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    tr_clean = tr[tr != 11]  # HR_12.npy is corrupt
    w, nw = int(os.environ.get("WORKER", "0")), int(os.environ.get("NWORKERS", "1"))
    todo = jobs()[w::nw] if not SMOKE else [(10, 0, m, 0.1) for m in METHODS]
    for n, s, method, lam in todo:
        name = f"n{n:03d}_s{s}_{method}_lam{lam:g}"
        if (OUT / f"{name}.json").exists():
            log("skip", name)
            continue
        idx = np.random.default_rng(1000 + s).permutation(tr_clean)[:n]  # same subsets as sweep_realpairs.py
        t0 = time.time()
        model, best, hist, n_train, terms = run(method, lam, idx, LRm, HR_B, va, 42 + s)
        pred = S.predict_sr(model, LRm, te, torch.device("cpu"))
        m = S.metrics(pred, HR_B[te])
        res = dict(n=n, subset=s, method=method, lam=lam, lr=LR[method], trainable_params=n_train,
                   best_step=best["step"], valid_psnr=best["psnr"], valid_history=hist, loss_terms=terms,
                   minutes=(time.time() - t0) / 60, test_idx=te.tolist(), psnr=m.psnr.tolist(), ssim=m.ssim.tolist(),
                   psnr_affine=affine_psnr(pred, HR_B[te]).tolist(),
                   flux={**P.flux_report(pred, HR_B[te]), **flux_extra(pred, HR_B[te])})
        np.save(OUT / f"{name}_pred.npy", pred.astype(np.float16))
        (OUT / f"{name}.json").write_text(json.dumps(res, default=float))
        log(f"{name}: test PSNR {m.psnr.mean():.3f} | oracle {np.mean(res['psnr_affine']):.3f} | "
            f"flux {res['flux']['flux_rel_err_mean']:+.3f} | radius {res['flux']['radius_rel_err_mean']:+.3f} | "
            f"valid {best['psnr']:.3f} @ step {best['step']} | {res['minutes']:.1f} min")
    log("worker done")
