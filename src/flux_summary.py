"""Summarise runs/flux: fine-tuning with an arc-flux term, against the same runs without it (runs/adapt, lam = 0).
Per method, N and lam, per-image test values are averaged over the 3 subsets, then compared with lam = 0 by a paired
bootstrap over the 30 test images. Flux errors are recomputed per image from the saved predictions: the 10 % aperture
the loss uses, plus 5 % and 25 % apertures, the ring radius and the total-image flux, which the loss does not see."""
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
from adapt_flux import LAMS, METHODS, NS, SUBSETS  # noqa: E402
from sweep_realpairs import affine_psnr  # noqa: E402

_, HR, _ = S.load_pairs("b")
te = np.array(S.load_split("b")["test"])
H = HR[te].astype(np.float32)


def per_image(pred):
    out = dict(psnr=S.metrics(pred, H).psnr.values, psnr_affine=affine_psnr(pred, H))
    for frac in (0.05, 0.1, 0.25):
        mask = P.aperture(H, frac)
        f, r = P.flux_and_radius(pred, mask)
        fh, rh = P.flux_and_radius(H, mask)
        out[f"flux{int(frac * 100):02d}"] = f / fh - 1
        if frac == 0.1:
            out["radius"] = r / rh - 1
    out["total_flux"] = pred.sum(axis=(1, 2)) / H.sum(axis=(1, 2)) - 1
    return out


def load(path):
    return per_image(np.load(path).astype(np.float32))


def mean_over_subsets(paths):
    rows = [load(p) for p in paths]
    return {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}


def ci(a, b):
    d = S.bootstrap_diff(a, b)
    return [float(x) for x in d[:3]]


zero = per_image(np.load(ROOT / "runs/pilot/test_preds_b.npz")["realistic_no_fine-tuning"].astype(np.float32))
KEYS = ["psnr", "psnr_affine", "flux10", "flux05", "flux25", "radius", "total_flux"]
out = {"no adaptation": {k: float(zero[k].mean()) for k in KEYS} | {"flux10_abs": float(np.abs(zero["flux10"]).mean())}}
print("no adaptation: " + " | ".join(f"{k} {out['no adaptation'][k]:+.3f}" for k in KEYS))
for n in NS:
    for m in METHODS:
        base_paths = [ROOT / f"runs/adapt/n{n:03d}_s{s}_{m}_pred.npy" for s in range(SUBSETS)]
        base = mean_over_subsets(base_paths)
        print(f"\n=== N = {n}, {m} (test, 30 pairs; differences vs the same runs without the flux term)")
        print(f"{'lam':>5s} {'PSNR':>7s} {'oracle':>7s} {'flux10':>7s} {'|flux10|':>8s} {'flux05':>7s} {'flux25':>7s} "
              f"{'radius':>7s} {'total':>7s}  {'PSNR diff':>24s}  {'|flux10| diff':>24s}  best steps  valid flux")
        for lam in [0.0] + LAMS:
            if lam == 0:
                cur, runs = base, [json.loads(p.with_name(p.name.replace("_pred.npy", ".json")).read_text())
                                   for p in base_paths]
            else:
                paths = [ROOT / f"runs/flux/n{n:03d}_s{s}_{m}_lam{lam:g}_pred.npy" for s in range(SUBSETS)]
                if not all(p.exists() for p in paths):
                    print(f"{lam:5g} (not finished)")
                    continue
                cur = mean_over_subsets(paths)
                runs = [json.loads(p.with_name(p.name.replace("_pred.npy", ".json")).read_text()) for p in paths]
            vflux = []
            for r in runs:
                h = {row[0]: row for row in r["valid_history"]}
                row = h.get(r["best_step"])
                vflux.append(round(row[2], 3) if row is not None and len(row) > 2 else None)
            res = {k: float(cur[k].mean()) for k in KEYS}
            res["flux10_abs"] = float(np.abs(cur["flux10"]).mean())
            res["best_steps"] = [r["best_step"] for r in runs]
            res["valid_psnr"] = [round(r["valid_psnr"], 3) for r in runs]
            res["valid_flux10_at_best"] = vflux
            if lam > 0:
                res["psnr_vs_lam0"] = ci(cur["psnr"], base["psnr"])
                res["psnr_affine_vs_lam0"] = ci(cur["psnr_affine"], base["psnr_affine"])
                res["flux10_vs_lam0"] = ci(cur["flux10"], base["flux10"])
                res["flux10_abs_vs_lam0"] = ci(np.abs(cur["flux10"]), np.abs(base["flux10"]))
                res["radius_vs_lam0"] = ci(cur["radius"], base["radius"])
            out.setdefault(str(n), {}).setdefault(m, {})[f"{lam:g}"] = res
            a, b = res.get("psnr_vs_lam0"), res.get("flux10_abs_vs_lam0")
            fa = f"{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]" if a else ""
            fb = f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]" if b else ""
            print(f"{lam:5g} {res['psnr']:7.3f} {res['psnr_affine']:7.3f} {res['flux10']:+7.3f} {res['flux10_abs']:8.3f} "
                  f"{res['flux05']:+7.3f} {res['flux25']:+7.3f} {res['radius']:+7.3f} {res['total_flux']:+7.3f}  "
                  f"{fa:>24s}  {fb:>24s}  {res['best_steps']}  {vflux}")
# Is the per-image flux error brightness or structure? Refit each output to its HR image with the best a * SR + b
# (an oracle that uses the test HR images, so a diagnostic only) and measure the flux error again.
mask10 = P.aperture(H, 0.1)
fh10, _ = P.flux_and_radius(H, mask10)


def flux_err(X):
    f, _ = P.flux_and_radius(X, mask10)
    return f / fh10 - 1


def refit(X):
    out_ = []
    for s, h in zip(X, H):
        A = np.c_[s.ravel(), np.ones(s.size)]
        a, b = np.linalg.lstsq(A, h.ravel(), rcond=None)[0]
        out_.append(a * s + b)
    return np.array(out_, np.float32)


z_err = flux_err(np.load(ROOT / "runs/pilot/test_preds_b.npz")["realistic_no_fine-tuning"].astype(np.float32))
diag = {}
print("\n=== Arc-flux error before and after a per-image brightness refit (oracle diagnostic)")
cases = [("no adaptation", None)] + [(f"{m}, {n} pairs, lam {lam:g}", (n, m, lam))
                                     for n in NS for m in METHODS for lam in [0.0] + LAMS]
for label, key in cases:
    if key is None:
        preds = [np.load(ROOT / "runs/pilot/test_preds_b.npz")["realistic_no_fine-tuning"].astype(np.float32)]
    else:
        n, m, lam = key
        pat = (f"runs/adapt/n{n:03d}_s{{}}_{m}_pred.npy" if lam == 0 else f"runs/flux/n{n:03d}_s{{}}_{m}_lam{lam:g}_pred.npy")
        preds = [np.load(ROOT / pat.format(s)).astype(np.float32) for s in range(SUBSETS)]
    e = np.mean([flux_err(p) for p in preds], axis=0)
    eo = np.mean([flux_err(refit(p)) for p in preds], axis=0)
    diag[label] = dict(flux10=float(e.mean()), flux10_abs=float(np.abs(e).mean()), refit_flux10=float(eo.mean()),
                       refit_flux10_abs=float(np.abs(eo).mean()), corr_with_no_adaptation=float(np.corrcoef(e, z_err)[0, 1]))
    d = diag[label]
    print(f"{label:28s} flux {d['flux10']:+.3f} |abs| {d['flux10_abs']:.3f} | refit: flux {d['refit_flux10']:+.3f} "
          f"|abs| {d['refit_flux10_abs']:.3f} | corr with no adaptation {d['corr_with_no_adaptation']:.2f}")
out["brightness_refit_diagnostic"] = diag
(ROOT / "runs/flux/flux_summary.json").write_text(json.dumps(out, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n, mk in ((10, "o"), (30, "s")):
    for m, ls in (("tail", "-"), ("full", "--")):
        d = out.get(str(n), {}).get(m, {})
        lams = sorted(d, key=float)
        x = [float(v) for v in lams]
        xs = [v if v > 0 else 0.01 for v in x]
        ax[0].plot(xs, [d[v]["psnr"] for v in lams], ls, marker=mk, label=f"{m}, {n} pairs")
        ax[1].plot(xs, [d[v]["flux10"] * 100 for v in lams], ls, marker=mk, label=f"{m}, {n} pairs")
for a in ax:
    a.set_xscale("log")
    a.set_xlabel("flux weight lambda (0 plotted at 0.01)")
    a.grid(alpha=0.3)
ax[0].set_ylabel("VI.B test PSNR (dB)")
ax[1].set_ylabel("mean arc-flux error (%)")
ax[1].axhline(out["no adaptation"]["flux10"] * 100, color="k", lw=0.8, ls=":", label="no adaptation")
ax[1].axhline(0, color="k", lw=0.5)
ax[0].legend()
ax[1].legend()
fig.tight_layout()
fig.savefig(ROOT / "runs/flux/flux_lambda.png", dpi=120)
print("figure written")
