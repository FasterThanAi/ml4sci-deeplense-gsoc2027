"""Closure test and preview for the realistic degradation (no training).
Measures synthetic LR (from VI.A train HR) with the same code used on real VI.B LR, and checks that the per-image
PSF fit recovers the injected PSF width."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import measure_vib as M  # noqa: E402
import pilot_degrade as D  # noqa: E402
import pilot_params as PP  # noqa: E402

torch.set_num_threads(8)
OUT = ROOT / "runs/pilot"

LR_A, HR_A, _ = S.load_pairs("a")
tr_a = S.load_split("a")["train"][:600]
LR_B, HR_B, _ = S.load_pairs("b")
fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
LR_Bm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
tr_b = S.load_split("b")["train"]
tr_b = tr_b[~np.isin(tr_b, [11])]  # HR_12.npy is corrupt (stripes)

gen = torch.Generator().manual_seed(0)
lr_s, hr_s, prm = D.degrade(torch.from_numpy(HR_A[tr_a])[:, None], gen, return_params=True)
lr_s, hr_s = lr_s[:, 0].numpy(), hr_s[:, 0].numpy()


def per_image(L, w=6):
    m = M.frame(L.shape[1], w)
    B = L[:, m] - np.median(L[:, m], axis=1, keepdims=True)
    return 1.4826 * np.median(np.abs(B), axis=1)


def q(x):
    return [round(float(np.quantile(x, p)), 4) for p in (0.1, 0.5, 0.9)]


dn = {k: PP.dark_noise(v) for k, v in [("orig", LR_A[tr_a]), ("syn", lr_s), ("real", LR_Bm[tr_b])]}
real = M.noise_stats(LR_Bm[tr_b])
syn = M.noise_stats(lr_s)
orig = M.noise_stats(LR_A[tr_a])
rows = {
    "sky noise std (dark pixels), q10/50/90": (q(dn["orig"][0]), q(dn["syn"][0]), q(dn["real"][0])),
    "noise lag-1 corr (dark pixels, high-passed), median": tuple(round(float(np.median(dn[k][1])), 3) for k in ("orig", "syn", "real")),
    "sky level (border median), q10/50/90": (q(np.median(LR_A[tr_a][:, M.frame(75, 6)], 1)), q(np.median(lr_s[:, M.frame(64, 6)], 1)),
                                             q(np.median(LR_Bm[tr_b][:, M.frame(64, 6)], 1))),
    "peak of input, q10/50/90": (q(LR_A[tr_a].max((1, 2))), q(lr_s.max((1, 2))), q(LR_Bm[tr_b].max((1, 2)))),
    "HR flux-weighted radius px, q10/50/90": (
        q(M.P.flux_and_radius(HR_A[tr_a], M.P.aperture(HR_A[tr_a]))[1]),
        q(M.P.flux_and_radius(hr_s, M.P.aperture(hr_s))[1]),
        q(M.P.flux_and_radius(HR_B[tr_b], M.P.aperture(HR_B[tr_b]))[1])),
    "HR aperture fraction, median": (
        round(float(np.median(M.P.aperture(HR_A[tr_a]).mean((1, 2)))), 4),
        round(float(np.median(M.P.aperture(hr_s).mean((1, 2)))), 4),
        round(float(np.median(M.P.aperture(HR_B[tr_b]).mean((1, 2)))), 4)),
}
# PSF closure: refit per image on 150 synthetic pairs
sig = np.arange(0, 6.01, 0.25)
idx = np.arange(150)
fitted = M.per_image_psf(lr_s, hr_s, idx, sig)
inj = prm["psf"].numpy()[idx]
rows["PSF sigma HR px (fitted), q10/50/90"] = (
    q(M.per_image_psf(LR_A, HR_A, tr_a[:150], sig)), q(fitted), q(M.per_image_psf(LR_Bm, HR_B, tr_b, sig)))
closure = dict(psf_injected_median=float(np.median(inj)), psf_fitted_median=float(np.median(fitted)),
               psf_abs_err_median=float(np.median(np.abs(fitted - inj))),
               psf_corr=float(np.corrcoef(fitted, inj)[0, 1]))

table = {k: dict(zip(["VI.A original LR", "VI.A realistic LR (new)", "VI.B real HSC LR"], v)) for k, v in rows.items()}
res = dict(table=table, psf_closure=closure, noise_vs_signal=dict(orig=orig["noise_vs_signal"], syn=syn["noise_vs_signal"],
                                                                   real=real["noise_vs_signal"]))
print(json.dumps(res, indent=1))
(OUT / "closure.json").write_text(json.dumps(res, indent=1))

# preview figure: 3 rows x 6. Row 1: VI.A original LR, row 2: same images degraded, row 3: real VI.B LR.
pick = np.arange(6)
rb = np.random.default_rng(1).choice(tr_b, 6, replace=False)
fig, ax = plt.subplots(5, 6, figsize=(15, 13))
for j in range(6):
    i = tr_a[pick[j]]
    panels = [(LR_A[i], "VI.A original LR"), (hr_s[pick[j]], f"target HR (zoom {prm['zoom'][pick[j]]:.2f})"),
              (lr_s[pick[j]], f"realistic LR  psf {prm['psf'][pick[j]]:.1f}"), (LR_Bm[rb[j]], f"real HSC LR #{rb[j]}"),
              (HR_B[rb[j]], f"real HST HR #{rb[j]}")]
    for r, (img, t) in enumerate(panels):
        ax[r, j].imshow(img, cmap="magma", origin="lower", vmin=0, vmax=max(0.05, float(np.quantile(img, 0.999))))
        ax[r, j].set_title(t, fontsize=8)
        ax[r, j].axis("off")
fig.tight_layout()
fig.savefig(OUT / "pilot_degradation_preview.png", dpi=110)

# noise-vs-signal figure
fig, a = plt.subplots(figsize=(5.5, 3.8))
for k, lab in [("orig", "VI.A original LR"), ("syn", "VI.A realistic LR"), ("real", "VI.B real HSC LR")]:
    d = res["noise_vs_signal"][k]
    a.plot([r["signal"] for r in d], [r["diff_std"] for r in d], "o-", label=lab)
a.set_xscale("symlog", linthresh=0.01)
a.set_xlabel("local signal above sky")
a.set_ylabel("neighbour-difference std")
a.legend()
fig.tight_layout()
fig.savefig(OUT / "pilot_noise_vs_signal.png", dpi=110)
print("figures written")
