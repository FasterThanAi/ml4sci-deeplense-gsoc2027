"""Summarise runs/adapt: which part of the realistic pre-trained EDSR to adapt with 10 or 30 real VI.B pairs.
Per method and N, per-image test PSNR is averaged over the 3 subsets; differences are paired bootstraps over the 30 test
images. Reference rows: the realistic model without adaptation (pilot) and the VI.A start, fully fine-tuned (sweep)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402
from adapt_fewshot import METHODS, NS  # noqa: E402
from sweep_realpairs import affine_psnr  # noqa: E402

ALL = [json.loads(p.read_text()) for p in sorted((ROOT / "runs/adapt").glob("n*_s*_*.json"))]
R = [r for r in ALL if r.get("start", "realistic") == "realistic"]
OLD = [r for r in ALL if r.get("start") == "old"]  # VI.A start, full fine-tuning, same checkpoints as R
SW = [json.loads(p.read_text()) for p in sorted((ROOT / "runs/sweep").glob("n*_s*_old.json"))]  # coarse checkpoints
te = np.array(R[0]["test_idx"])
_, HR, _ = S.load_pairs("b")
z = np.load(ROOT / "runs/pilot/test_preds_b.npz")["realistic_no_fine-tuning"].astype(np.float32)
zero = dict(psnr=S.metrics(z, HR[te]).psnr.values, psnr_affine=affine_psnr(z, HR[te]),
            flux=P.flux_report(z, HR[te])["flux_rel_err_mean"])


def per_image(rows, key):
    return np.mean([r[key] for r in rows], axis=0)


out = {}
for n in NS:
    rows = {m: [r for r in R if r["n"] == n and r["method"] == m] for m in METHODS}
    rows["VI.A start, full"] = [r for r in OLD if r["n"] == n and r["method"] == "full"]
    rows["VI.A start, full (sweep, coarse)"] = [r for r in SW if r["n"] == n]
    full = {k: per_image(rows["full"], k) for k in ("psnr", "psnr_affine")}
    res = {"no adaptation": dict(psnr=float(zero["psnr"].mean()), psnr_affine=float(zero["psnr_affine"].mean()),
                                 flux=float(zero["flux"]), params=0)}
    for m, rr in rows.items():
        if not rr:
            continue
        p, pa = per_image(rr, "psnr"), per_image(rr, "psnr_affine")
        d = S.bootstrap_diff(p, full["psnr"])
        da = S.bootstrap_diff(pa, full["psnr_affine"])
        d0 = S.bootstrap_diff(p, zero["psnr"])
        res[m] = dict(psnr=float(p.mean()), psnr_affine=float(pa.mean()), ssim=float(per_image(rr, "ssim").mean()),
                      flux=float(np.mean([r["flux"]["flux_rel_err_mean"] for r in rr])),
                      params=rr[0].get("trainable_params"), best_steps=[r.get("best_step") for r in rr],
                      runs=len(rr), vs_full=[float(x) for x in d[:3]], vs_full_oracle=[float(x) for x in da[:3]],
                      vs_no_adaptation=[float(x) for x in d0[:3]],
                      per_subset_psnr=[round(float(np.mean(r["psnr"])), 3) for r in rr])
    out[n] = res
    print(f"\n=== N = {n} real pairs (test, 30 pairs; diffs vs realistic full fine-tuning)")
    print(f"{'method':18s} {'params':>9s} {'PSNR':>7s} {'oracle':>7s} {'flux':>7s}  {'PSNR - full':>24s}  {'oracle - full':>24s}  best steps")
    for m, v in res.items():
        a = v.get("vs_full")
        b = v.get("vs_full_oracle")
        fa = f"{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]" if a else ""
        fb = f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]" if b else ""
        print(f"{m:18s} {str(v['params']):>9s} {v['psnr']:7.3f} {v['psnr_affine']:7.3f} {v['flux']:+7.3f}  {fa:>24s}  {fb:>24s}  "
              f"{v.get('best_steps', '')}")
(ROOT / "runs/adapt/adapt_summary.json").write_text(json.dumps(out, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
names = ["no adaptation"] + METHODS + ["VI.A start, full"]
for k, (key, title) in enumerate([("psnr", "VI.B test PSNR"), ("psnr_affine", "PSNR, per-image brightness oracle")]):
    for j, (n, mk) in enumerate([(10, "o"), (30, "s")]):
        ys = [out[n][m][key] if m in out[n] else np.nan for m in names]
        ax[k].plot(np.arange(len(names)) + (j - 0.5) * 0.15, ys, mk, label=f"{n} real pairs")
    ax[k].set_xticks(range(len(names)))
    ax[k].set_xticklabels(names, rotation=30, ha="right")
    ax[k].set_ylabel("PSNR (dB)")
    ax[k].set_title(title)
    ax[k].grid(alpha=0.3)
    ax[k].legend()
fig.tight_layout()
fig.savefig(ROOT / "runs/adapt/adapt_methods.png", dpi=120)
print("figure written")
