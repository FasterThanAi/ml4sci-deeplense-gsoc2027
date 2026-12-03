"""Realistic-degradation pilot (CPU).
Stage 1: start from the VI.A EDSR, train on VI.A HR images degraded on the fly with pilot_degrade (HSC-like);
         the epoch is chosen by PSNR on the 27 VI.B validation pairs.
Stage 2: fine-tune that model on the 243 VI.B train pairs with the notebook-05 recipe (lr 1e-4, 200 epochs, batch 16).
Stage 3: evaluate once on VI.B test (all 30 pairs, and the 29 without the corrupt LR_192.npy), against the models
         from notebook 05, with paired bootstrap CIs and the flux / ring-size checks.
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402
import pilot_degrade as D  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / ("runs/pilot_smoke" if SMOKE else "runs/pilot")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
DEV = torch.device("cpu")
SEED = 42
CORRUPT_TEST = 191  # LR_192.npy: horizontal stripes, no source
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def load_model(path_or_state):
    m = S.EDSR()
    st = path_or_state if isinstance(path_or_state, dict) else \
        torch.load(path_or_state, map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict(st)
    return m


def valid_psnr(model, LRm, HR, idx):
    return S.metrics(S.predict_sr(model, LRm, idx, DEV), HR[idx]).psnr.mean()


def pretrain(HR_A, tr_a, LR_Bm, HR_B, va_b, cfg, out=None, seed=None, dcfg=None):
    """Stage 1. Checkpoints every epoch to <out>/stage1_last.pt and resumes from it.
    out, seed and dcfg (degradation config) default to OUT, SEED and pilot_degrade.CFG; ablate_degrade.py changes them."""
    out = OUT if out is None else out
    seed = SEED if seed is None else seed
    dcfg = D.CFG if dcfg is None else dcfg
    model = load_model(ROOT / "weights/edsr_superres_a_best.pt")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.99))
    spe = int(np.ceil(len(tr_a) / cfg["batch_size"]))
    total, warm = cfg["epochs"] * spe, cfg["warmup_epochs"] * spe

    def lr_factor(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + np.cos(np.pi * min(1.0, (s - warm) / max(1, total - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    history, best, start = [], {"psnr": valid_psnr(model, LR_Bm, HR_B, va_b), "epoch": 0}, 1
    best["state"] = copy.deepcopy(model.state_dict())
    log(f"stage 1 start: VI.B valid PSNR of the VI.A model {best['psnr']:.3f} dB")
    ck = out / "stage1_last.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        history, best, start = c["history"], c["best"], c["epoch"] + 1
        log(f"resumed after epoch {c['epoch']}")
    for epoch in range(start, cfg["epochs"] + 1):
        model.train()
        gen = torch.Generator().manual_seed(seed * 1000 + epoch)
        order = tr_a[torch.randperm(len(tr_a), generator=gen).numpy()]
        t0, losses = time.time(), []
        for s in range(0, len(order), cfg["batch_size"]):
            hr = torch.from_numpy(HR_A[order[s:s + cfg["batch_size"]]])[:, None]
            lr_b, hr_b = D.degrade(hr, gen, dcfg)
            lr_b, hr_b = S.augment_pair(lr_b, hr_b)
            loss = F.l1_loss(model(lr_b), hr_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        v = valid_psnr(model, LR_Bm, HR_B, va_b)
        history.append(dict(epoch=epoch, train_l1=float(np.mean(losses)), valid_b_psnr=float(v),
                            lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        if v > best["psnr"]:
            best = {"psnr": float(v), "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        log(f"stage 1 epoch {epoch:2d} | train L1 {np.mean(losses):.5f} | VI.B valid PSNR {v:.3f} dB "
            f"(best {best['psnr']:.3f} @ {best['epoch']}) | {time.time() - t0:.0f}s")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), history=history,
                        best=best, epoch=epoch), ck)
    pd.DataFrame(history).to_csv(out / "stage1_history.csv", index=False)
    torch.save({"state_dict": best["state"], "cfg": cfg, "epoch": best["epoch"], "valid_psnr": best["psnr"],
                "degrade_cfg": dcfg}, out / "edsr_realistic_pretrained.pt")
    return best


def evaluate(models, LR_B, LR_Bm, HR_B, fit, te):
    out = {"bicubic + brightness fit": fit["a"] * S.upsample_np(LR_B[te]) + fit["b"]}
    for k, m in models.items():
        out[k] = S.predict_sr(m, LR_Bm, te, DEV)
    res = {}
    clean = te != CORRUPT_TEST
    per = {k: S.metrics(v, HR_B[te]) for k, v in out.items()}
    for subset, sel in [("all_30", np.ones(len(te), bool)), ("clean_29", clean)]:
        r = {}
        for k, v in out.items():
            m = per[k][sel]
            r[k] = dict(psnr=float(m.psnr.mean()), ssim=float(m.ssim.mean()), mse=float(m.mse.mean()),
                        **P.flux_report(v[sel], HR_B[te][sel]))
        comps = {}
        for a, b in [("realistic, no fine-tuning", "bicubic + brightness fit"),
                     ("old VI.A, no fine-tuning", "bicubic + brightness fit"),
                     ("realistic, no fine-tuning", "old VI.A, no fine-tuning"),
                     ("realistic, fine-tuned", "old VI.A, fine-tuned"),
                     ("realistic, fine-tuned", "old, from scratch"),
                     ("realistic, fine-tuned", "bicubic + brightness fit")]:
            if a in per and b in per:
                d = S.bootstrap_diff(per[a].psnr.values[sel], per[b].psnr.values[sel])
                comps[f"{a} - {b}"] = dict(diff=float(d[0]), ci_low=float(d[1]), ci_high=float(d[2]), share_positive=float(d[3]))
        res[subset] = dict(methods=r, psnr_comparisons=comps)
    np.savez_compressed(OUT / "test_preds_b.npz", idx=te, **{k.replace(" ", "_").replace(",", ""): v.astype(np.float16)
                                                              for k, v in out.items()})
    return res


if __name__ == "__main__":
    LR_A, HR_A, _ = S.load_pairs("a")
    del LR_A
    sp_a, sp_b = S.load_split("a"), S.load_split("b")
    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LR_Bm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
    tr_a, tr_b, va_b, te_b = sp_a["train"], sp_b["train"], sp_b["valid"], sp_b["test"]

    cfg1 = dict(epochs=15, batch_size=32, lr=1e-4, warmup_epochs=1, seed=SEED)
    cfg2 = dict(epochs=200, batch_size=16, warmup_epochs=5, eval_every=5, seed=SEED, lr=1e-4)  # notebook 05, fine-tuned
    if SMOKE:
        tr_a = tr_a[:64]
        cfg1.update(epochs=2)
        cfg2.update(epochs=2, eval_every=1, warmup_epochs=1)

    best1 = pretrain(HR_A, tr_a, LR_Bm, HR_B, va_b, cfg1)
    log(f"stage 1 done: best VI.B valid PSNR {best1['psnr']:.3f} dB at epoch {best1['epoch']}")
    del HR_A

    # Stage 2: same recipe and same 243 train pairs as notebook 05's "fine-tuned" model
    torch.manual_seed(SEED)
    m2 = load_model(best1["state"])
    h2, best2 = S.train_sr(m2, LR_Bm, HR_B, tr_b, va_b, cfg2, DEV,
                           log=lambda s: log("stage 2", s) if (int(s.split()[1]) % 25 == 0 or SMOKE) else None)
    h2.to_csv(OUT / "stage2_history.csv", index=False)
    torch.save({"state_dict": best2["state"], "cfg": cfg2, "epoch": best2["epoch"], "valid_psnr": best2["psnr"]},
               OUT / "edsr_realistic_finetuned.pt")
    log(f"stage 2 done: best VI.B valid PSNR {best2['psnr']:.3f} dB at epoch {best2['epoch']}")

    W = ROOT / "weights"
    models = {
        "old VI.A, no fine-tuning": load_model(W / "edsr_superres_a_best.pt"),
        "realistic, no fine-tuning": load_model(best1["state"]),
        "old VI.A, fine-tuned": load_model(W / "edsr_superres_b_finetuned.pt"),
        "old, from scratch": load_model(W / "edsr_superres_b_from_scratch.pt"),
        "realistic, fine-tuned": load_model(best2["state"]),
    }
    valid = {k: float(valid_psnr(m, LR_Bm, HR_B, va_b)) for k, m in models.items()}
    log("VI.B valid PSNR:", {k: round(v, 3) for k, v in valid.items()})
    test = evaluate(models, LR_B, LR_Bm, HR_B, fit, te_b)
    results = dict(stage1=dict(cfg=cfg1, best_epoch=best1["epoch"], best_valid_psnr=best1["psnr"], degrade_cfg=D.CFG),
                   stage2=dict(cfg=cfg2, best_epoch=best2["epoch"], best_valid_psnr=best2["psnr"]),
                   valid_psnr=valid, test=test)
    (OUT / "pilot_results.json").write_text(json.dumps(results, indent=2, default=float))
    for subset in ("all_30", "clean_29"):
        log(f"--- VI.B test, {subset}")
        for k, v in test[subset]["methods"].items():
            log(f"  {k:28s} PSNR {v['psnr']:.3f} | SSIM {v['ssim']:.4f} | arc flux {v['flux_rel_err_mean']:+.3f} | "
                f"radius {v['radius_rel_err_mean']:+.3f}")
        for k, v in test[subset]["psnr_comparisons"].items():
            log(f"  {k}: {v['diff']:+.3f} dB [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]")
    log("done")
