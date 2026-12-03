"""Summarise runs/ablate: each variant of the degradation against the full degradation (runs/pilot and runs/adapt).
For the pre-trained model without fine-tuning and after tail adaptation on 10 real pairs (mean over 3 subsets), per-image
test values are compared with the full degradation by a paired bootstrap over the 30 VI.B test images. Also reported:
the VI.A model with no realistic degradation, and the arc-flux error after refitting each output's brightness to its HST
image (an oracle diagnostic, as in flux_summary.py) to see which part drives the 13 % arc deficit."""
import json
import os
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
from ablate_degrade import VARIANTS  # noqa: E402
from sweep_realpairs import affine_psnr  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / ("runs/ablate_smoke" if SMOKE else "runs/ablate")
JSON_OUT = OUT / "ablate_summary.json" if SMOKE else ROOT / "report/results_11_ablation.json"
FIG_OUT = OUT / "ablate_variants.png" if SMOKE else ROOT / "report/figures/11_ablation.png"
_, HR, _ = S.load_pairs("b")
te = np.array(S.load_split("b")["test"])
H = HR[te].astype(np.float32)
mask10 = P.aperture(H, 0.1)
fh10, rh10 = P.flux_and_radius(H, mask10)


def refit(X):
    out = []
    for s, h in zip(X, H):
        a, b = np.linalg.lstsq(np.c_[s.ravel(), np.ones(s.size)], h.ravel(), rcond=None)[0]
        out.append(a * s + b)
    return np.array(out, np.float32)


def per_image(pred):
    f, r = P.flux_and_radius(pred, mask10)
    fo, _ = P.flux_and_radius(refit(pred), mask10)
    return dict(psnr=S.metrics(pred, H).psnr.values, psnr_affine=affine_psnr(pred, H), flux10=f / fh10 - 1,
                radius=r / rh10 - 1, refit_flux10=fo / fh10 - 1)


def mean_runs(preds):
    rows = [per_image(p.astype(np.float32)) for p in preds]
    return {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}


def describe(cur, ref=None):
    d = {k: float(v.mean()) for k, v in cur.items()}
    d["flux10_abs"] = float(np.abs(cur["flux10"]).mean())
    if ref is not None:
        for k in ("psnr", "psnr_affine", "flux10", "radius", "refit_flux10"):
            d[f"{k}_vs_full"] = [float(x) for x in S.bootstrap_diff(cur[k], ref[k])[:3]]
    return d


pilot = np.load(ROOT / "runs/pilot/test_preds_b.npz")
full0 = mean_runs([pilot["realistic_no_fine-tuning"]])
full_tail = mean_runs([np.load(ROOT / f"runs/adapt/n010_s{s}_tail_pred.npy") for s in range(3)])
out = {"no fine-tuning": {"full (runs/pilot)": describe(full0),
                          "VI.A model, no realistic degradation": describe(mean_runs([pilot["old_VI.A_no_fine-tuning"]]), full0),
                          "bicubic + brightness fit": describe(mean_runs([pilot["bicubic_+_brightness_fit"]]), full0)},
       "tail, 10 pairs": {"full (runs/adapt)": describe(full_tail)}}
for name in VARIANTS:
    d = OUT / name
    if (d / "no_finetuning_pred.npy").exists():
        r = json.loads((d / "no_finetuning.json").read_text())
        out["no fine-tuning"][name] = describe(mean_runs([np.load(d / "no_finetuning_pred.npy")]), full0) | dict(
            best_epoch=r["best_epoch"], valid_psnr=r["valid_psnr"])
    tails = sorted(d.glob("n010_s*_tail_pred.npy"))
    if len(tails) == 3:
        steps = [json.loads(p.with_name(p.name.replace("_pred.npy", ".json")).read_text())["best_step"] for p in tails]
        out["tail, 10 pairs"][name] = describe(mean_runs([np.load(p) for p in tails]), full_tail) | dict(best_steps=steps)

for part, rows in out.items():
    print(f"\n=== {part} (VI.B test, 30 pairs; differences vs the full degradation, paired bootstrap 95 % CI)")
    print(f"{'':38s} {'PSNR':>7s} {'oracle':>7s} {'flux':>7s} {'|flux|':>7s} {'radius':>7s} {'refit':>7s}  "
          f"{'PSNR - full':>24s}  {'refit flux - full':>24s}")
    for name, r in rows.items():
        a, b = r.get("psnr_vs_full"), r.get("refit_flux10_vs_full")
        fa = f"{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]" if a else ""
        fb = f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]" if b else ""
        print(f"{name:38s} {r['psnr']:7.3f} {r['psnr_affine']:7.3f} {r['flux10']:+7.3f} {r['flux10_abs']:7.3f} "
              f"{r['radius']:+7.3f} {r['refit_flux10']:+7.3f}  {fa:>24s}  {fb:>24s}")
JSON_OUT.write_text(json.dumps(out, indent=1))

names = [n for n in VARIANTS if n in out["no fine-tuning"]]
if names:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    y = np.arange(len(names))
    for k, (part, off) in enumerate((("no fine-tuning", -0.18), ("tail, 10 pairs", 0.18))):
        rows = out[part]
        for j, n in enumerate(names):
            if n not in rows:
                continue
            for i, key in enumerate(("psnr_vs_full", "refit_flux10_vs_full")):
                m, lo, hi = rows[n][key]
                s = 100 if i else 1
                ax[i].errorbar(m * s, j + off, xerr=[[(m - lo) * s], [(hi - m) * s]], fmt="o", color=f"C{k}",
                               label=part if j == 0 else None)
    for i, lab in enumerate(("VI.B test PSNR minus full degradation (dB)",
                             "arc-flux error after brightness refit, minus full (points of %)")):
        ax[i].axvline(0, color="k", lw=0.8)
        ax[i].set_yticks(y, names)
        ax[i].set_xlabel(lab)
        ax[i].grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=120)
    print("figure written")
