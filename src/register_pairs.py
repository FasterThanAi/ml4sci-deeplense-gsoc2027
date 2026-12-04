"""Register the VI.B pairs, then fine-tune on registered pairs (CPU).

sim_deficit.py found the HSC and HST images offset by a median of ~1 HR px. Here every VI.B pair is registered once,
before any model, from the pair alone: the sub-pixel shift (phase correlation, 1/20 px) between the bicubic-upsampled,
brightness-matched LR image and the HR image, applied to the HR image (cubic spline), so the input is untouched and the
target moves into the LR frame. Shifts above 4 HR px count as failed registrations and the pair is left as it is.

Then the pilot model is adapted on registered pairs with the adapt_fewshot.py recipe (same subsets, seeds, steps and
validation schedule; validation also on registered pairs): tail and full fine-tuning at 10 and 30 pairs, 3 subsets.
Results go to runs/register/; finished runs are skipped. Split work with WORKER / NWORKERS.

SUMMARY=1 compares, on the registered test pairs (and on the raw ones), the runs on registered pairs with the same runs
on raw pairs (runs/adapt), by paired bootstrap over the test images, and writes report/results_13_register.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import shift as nd_shift
from skimage.registration import phase_cross_correlation

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import adapt_fewshot as A  # noqa: E402
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402
from sim_deficit import deficit, smooth  # noqa: E402
from sweep_realpairs import affine_psnr  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / ("runs/register_smoke" if SMOKE else "runs/register")
OUT.mkdir(parents=True, exist_ok=True)
MAX_SHIFT = 4.0
JOBS = [(n, s, m) for n in (10, 30) for s in range(A.SUBSETS) for m in ("tail", "full")]
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def register(LRm, HR):
    """Shift of each HR image onto its bicubic-upsampled LR image; returns registered HR, shifts, failed mask."""
    up = S.upsample_np(LRm)
    sh = np.array([phase_cross_correlation(u, h, upsample_factor=20, normalization=None)[0] for u, h in zip(up, HR)])
    failed = np.hypot(*sh.T) > MAX_SHIFT
    sh[failed] = 0
    HRr = np.array([nd_shift(h, v, order=3, mode="nearest") for h, v in zip(HR, sh)], np.float32)
    return HRr, sh, failed


def load():
    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LRm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
    path = OUT / "registration.npz"
    if path.exists():
        z = np.load(path)
        sh, failed = z["shift"], z["failed"]
        HRr = np.array([nd_shift(h, v, order=3, mode="nearest") for h, v in zip(HR_B, sh)], np.float32)
    else:
        HRr, sh, failed = register(LRm, HR_B)
        np.savez(path, shift=sh, failed=failed)
    return LRm, HR_B, HRr, sh, failed


def summary(LRm, HR_B, HRr, sh, failed):
    sp = S.load_split("b")
    te = np.array(sp["test"])
    mag = np.hypot(*sh.T)
    out = {"registration": {k: dict(n=int(len(i)), failed=int(failed[i].sum()),
                                    offset_median=float(np.median(mag[i][~failed[i]])),
                                    offset_over_half_px=int((mag[i][~failed[i]] > 0.5).sum()))
                            for k, i in (("train", np.array(sp["train"])), ("valid", np.array(sp["valid"])), ("test", te))}}
    targets = {"registered test": HRr[te], "raw test": HR_B[te]}
    pilot = np.load(ROOT / "runs/pilot/test_preds_b.npz")
    base = {"bicubic + brightness fit": pilot["bicubic_+_brightness_fit"], "VI.A EDSR": pilot["old_VI.A_no_fine-tuning"],
            "pilot model, no fine-tuning": pilot["realistic_no_fine-tuning"]}

    def scores(preds, H):
        preds = [p.astype(np.float32) for p in preds]
        return dict(psnr=np.mean([S.metrics(p, H).psnr.values for p in preds], 0),
                    refit_flux=np.mean([deficit(p, H, smooth(H)) for p in preds], 0))

    for tname, H in targets.items():
        res = {k: {m: float(v.mean()) for m, v in scores([p], H).items()} for k, p in base.items()}
        for n, m in sorted({(n, m) for n, _, m in JOBS}):
            raw = scores([np.load(ROOT / f"runs/adapt/n{n:03d}_s{s}_{m}_pred.npy") for s in range(A.SUBSETS)], H)
            files = [OUT / f"n{n:03d}_s{s}_{m}_pred.npy" for s in range(A.SUBSETS)]
            if not all(f.exists() for f in files):
                continue
            reg = scores([np.load(f) for f in files], H)
            d = S.bootstrap_diff(reg["psnr"], raw["psnr"])[:3]
            dfl = S.bootstrap_diff(reg["refit_flux"], raw["refit_flux"])[:3]
            res[f"{m}, {n} pairs"] = {
                "PSNR, raw pairs": float(raw["psnr"].mean()), "PSNR, registered pairs": float(reg["psnr"].mean()),
                "PSNR difference": [float(x) for x in d],
                "refit arc flux, raw pairs": float(raw["refit_flux"].mean()),
                "refit arc flux, registered pairs": float(reg["refit_flux"].mean()),
                "refit arc flux difference": [float(x) for x in dfl]}
        out[f"scored on {tname} (n = {len(te)})"] = res
    (ROOT / "report/results_13_register.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["registration"], indent=1))
    for k, v in out.items():
        if k == "registration":
            continue
        print(f"=== {k}")
        for name, r in v.items():
            if "PSNR difference" in r:
                d, f = r["PSNR difference"], r["refit arc flux difference"]
                print(f"  {name:28s} PSNR raw {r['PSNR, raw pairs']:.2f} -> registered {r['PSNR, registered pairs']:.2f} "
                      f"({d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]) | refit flux {r['refit arc flux, raw pairs']:+.3f} -> "
                      f"{r['refit arc flux, registered pairs']:+.3f} ({f[0]:+.3f} [{f[1]:+.3f}, {f[2]:+.3f}])")
            else:
                print(f"  {name:28s} PSNR {r['psnr']:.2f} | refit flux {r['refit_flux']:+.3f}")


if __name__ == "__main__":
    LRm, HR_B, HRr, sh, failed = load()
    if os.environ.get("SUMMARY") == "1":
        summary(LRm, HR_B, HRr, sh, failed)
        sys.exit()
    sp = S.load_split("b")
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    tr_clean = tr[tr != 11]  # HR_12.npy is corrupt
    log("registered; median offset %.2f HR px, %d failed" % (np.median(np.hypot(*sh[~failed].T)), failed.sum()))
    w, nw = int(os.environ.get("WORKER", "0")), int(os.environ.get("NWORKERS", "1"))
    todo = JOBS[w::nw] if not SMOKE else [(10, 0, "tail")]
    for n, s, method in todo:
        name = f"n{n:03d}_s{s}_{method}"
        if (OUT / f"{name}.json").exists():
            log("skip", name)
            continue
        idx = np.random.default_rng(1000 + s).permutation(tr_clean)[:n]  # same subsets as adapt_fewshot.py
        t0 = time.time()
        model, best, hist, n_train = A.run(method, idx, LRm, HRr, va, 42 + s)
        pred = S.predict_sr(model, LRm, te, torch.device("cpu"))
        res = dict(n=n, subset=s, method=method, best_step=best["step"], valid_psnr=best["psnr"], valid_history=hist,
                   minutes=(time.time() - t0) / 60, test_idx=list(map(int, te)))
        for tname, H in (("registered", HRr[te]), ("raw", HR_B[te])):
            m = S.metrics(pred, H)
            res[tname] = dict(psnr=m.psnr.tolist(), ssim=m.ssim.tolist(), psnr_affine=affine_psnr(pred, H).tolist(),
                              flux=P.flux_report(pred, H))
        np.save(OUT / f"{name}_pred.npy", pred.astype(np.float16))
        (OUT / f"{name}.json").write_text(json.dumps(res, default=float))
        log(f"{name}: test PSNR registered {np.mean(res['registered']['psnr']):.3f} | raw {np.mean(res['raw']['psnr']):.3f} | "
            f"valid {best['psnr']:.3f} @ step {best['step']} | {res['minutes']:.1f} min")
    log("worker done")
