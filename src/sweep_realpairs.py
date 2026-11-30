"""Real-pair data-size sweep (CPU).
Question: how many real VI.B pairs are needed before the realistic-degradation pre-training stops helping?
For N in {10, 30, 100, 243} real train pairs, fine-tune two start points with the same recipe:
  old       = weights/edsr_superres_a_best.pt          (VI.A simulations, original degradation)
  realistic = runs/pilot/edsr_realistic_pretrained.pt  (VI.A simulations, HSC-like degradation)
Fixed budget of STEPS optimizer steps for every N (batch 16, lr 1e-4, warm-up then cosine), so small N is not
under-trained. Weights are chosen by PSNR on the 27 VI.B validation pairs. Three random nested subsets for N < 243.
Each run writes runs/sweep/<run>.json and test predictions; finished runs are skipped, so a rerun resumes.
Split work with WORKER / NWORKERS env vars. No checkpoints are saved (disk is nearly full).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / ("runs/sweep_smoke" if SMOKE else "runs/sweep")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
DEV = torch.device("cpu")
STEPS = 40 if SMOKE else 1600
EVAL_STEPS = 20 if SMOKE else 80
NS = [10, 30, 100, 243]
SUBSETS = 3
INITS = {"old": ROOT / "weights/edsr_superres_a_best.pt",
         "realistic": ROOT / "runs/pilot/edsr_realistic_pretrained.pt"}
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def load_model(path):
    m = S.EDSR()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
    return m


def affine_psnr(SR, HR):
    """Oracle diagnostic: PSNR after the best per-image a*SR+b against HR (removes brightness / offset errors)."""
    out = []
    for p, h in zip(SR, HR):
        A = np.c_[p.ravel(), np.ones(p.size)]
        c = np.linalg.lstsq(A, h.ravel(), rcond=None)[0]
        out.append((A @ c).reshape(p.shape))
    return S.metrics(np.array(out, np.float32), HR).psnr.values


def runs():
    out = []
    for n in NS:
        for s in (range(SUBSETS) if n < 243 else [0]):
            for init in INITS:
                out.append((n, s, init))
    return out


if __name__ == "__main__":
    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LR_Bm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
    sp = S.load_split("b")
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    tr_clean = tr[tr != 11]  # HR_12.npy is corrupt (stripes): not used as a training pair here
    w, nw = int(os.environ.get("WORKER", "0")), int(os.environ.get("NWORKERS", "1"))
    todo = runs()[w::nw]
    if SMOKE:
        todo = [(10, 0, "old"), (10, 0, "realistic")]
    for n, s, init in todo:
        name = f"n{n:03d}_s{s}_{init}"
        if (OUT / f"{name}.json").exists():
            log("skip", name)
            continue
        perm = np.random.default_rng(1000 + s).permutation(tr_clean)  # nested: N=10 is inside N=30 is inside N=100
        idx = perm[:min(n, len(perm))]
        spe = int(np.ceil(len(idx) / 16))
        epochs = int(np.ceil(STEPS / spe))
        cfg = dict(epochs=epochs, batch_size=16, lr=1e-4, seed=42 + s,
                   warmup_epochs=max(1, EVAL_STEPS // spe), eval_every=max(1, EVAL_STEPS // spe))
        torch.manual_seed(42 + s)
        model = load_model(INITS[init])
        t0 = time.time()
        hist, best = S.train_sr(model, LR_Bm, HR_B, idx, va, cfg, DEV, log=lambda m: None)
        model.load_state_dict(best["state"])
        pred = S.predict_sr(model, LR_Bm, te, DEV)
        m = S.metrics(pred, HR_B[te])
        res = dict(n=n, subset=s, init=init, n_used=len(idx), cfg=cfg, best_epoch=best["epoch"],
                   best_step=best["epoch"] * spe, valid_psnr=float(best["psnr"]), minutes=(time.time() - t0) / 60,
                   test_idx=te.tolist(), psnr=m.psnr.tolist(), ssim=m.ssim.tolist(),
                   psnr_affine=affine_psnr(pred, HR_B[te]).tolist(), flux=P.flux_report(pred, HR_B[te]),
                   valid_history=hist[["epoch", "valid_psnr"]].values.tolist())
        np.save(OUT / f"{name}_pred.npy", pred.astype(np.float16))
        (OUT / f"{name}.json").write_text(json.dumps(res, default=float))
        log(f"{name}: test PSNR {m.psnr.mean():.3f} | affine {np.mean(res['psnr_affine']):.3f} | "
            f"valid {best['psnr']:.3f} @ step {res['best_step']} | {res['minutes']:.1f} min")
    log("worker done")
