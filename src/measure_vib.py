"""Measure how real HSC LR images (VI.B, train split only) differ from VI.A simulated LR images.
Everything is in the brightness-matched scale the networks see (LR_m = a * LR + b, HR scale)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402


def frame(n, w):
    m = np.ones((n, n), bool)
    m[w:-w, w:-w] = False
    return m


def noise_stats(L, w=6):
    """Sky level, sky noise std and lag-1 noise correlation from the border frame (median-subtracted per image),
    and signal-dependent noise from neighbour differences binned by smoothed intensity."""
    m = frame(L.shape[1], w)
    B = L[:, m] - np.median(L[:, m], axis=1, keepdims=True)
    sky = float(np.median(np.median(L[:, m], axis=1)))
    mad_std = float(np.median(1.4826 * np.median(np.abs(B), axis=1)))
    # lag-1 correlation of the frame pixels (top and bottom strips, horizontal neighbours)
    strips = np.concatenate([L[:, :w, :], L[:, -w:, :]], axis=1)
    strips = strips - strips.mean(axis=2, keepdims=True)
    c = np.mean([np.corrcoef(s[:, :-1].ravel(), s[:, 1:].ravel())[0, 1] for s in strips])
    # signal dependence: var of horizontal neighbour difference / 2 vs smoothed intensity (corr-corrected later)
    d = (L[:, :, 1:] - L[:, :, :-1]) / np.sqrt(2)
    sm = gaussian_filter(L, (0, 1.0, 1.0))[:, :, 1:]
    sky_each = np.median(L[:, m], axis=1)[:, None, None]
    x = (sm - sky_each).ravel()
    y = d.ravel()
    edges = np.quantile(x, [0, .5, .8, .9, .95, .98, .995, 1])
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (x >= lo) & (x < hi)
        rows.append(dict(signal=float(x[s].mean()), diff_std=float(1.4826 * np.median(np.abs(y[s] - np.median(y[s]))))))
    return dict(sky=sky, sky_noise_std=mad_std, lag1_corr=float(c), noise_vs_signal=rows)


def per_image_psf(LRm, HR, idx, sigmas):
    out = []
    for i in idx:
        L = LRm[i]
        best = max(sigmas, key=lambda s: np.corrcoef(P.degrade(HR[i:i + 1], s)[0].ravel(), L.ravel())[0, 1])
        out.append(best)
    return np.array(out)


def radius_stats(HR):
    f, r = P.flux_and_radius(HR, P.aperture(HR))
    return dict(radius_px_median=float(np.median(r)), radius_frac_median=float(np.median(r / HR.shape[1])),
                radius_px_q10_q90=[float(np.quantile(r, .1)), float(np.quantile(r, .9))],
                aperture_frac_median=float(np.median(P.aperture(HR).mean(axis=(1, 2)))))


if __name__ == "__main__":
    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LR_Bm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
    tr_b = S.load_split("b")["train"]
    LR_A, HR_A, _ = S.load_pairs("a")
    tr_a = S.load_split("a")["train"][:1000]

    res = {}
    res["vib_lr_noise"] = noise_stats(LR_Bm[tr_b])
    res["via_lr_noise"] = noise_stats(LR_A[tr_a])
    res["vib_hr_noise"] = noise_stats(HR_B[tr_b])
    sig = np.arange(0, 6.01, 0.25)
    psf = per_image_psf(LR_Bm, HR_B, tr_b, sig)
    res["vib_psf_sigma_hr_px"] = dict(median=float(np.median(psf)), q10=float(np.quantile(psf, .1)),
                                      q25=float(np.quantile(psf, .25)), q75=float(np.quantile(psf, .75)),
                                      q90=float(np.quantile(psf, .9)), hist=np.histogram(psf, bins=sig)[0].tolist())
    res["vib_hr_radius"] = radius_stats(HR_B[tr_b])
    res["via_hr_radius"] = radius_stats(HR_A[tr_a])
    # peak brightness of the input the network sees
    res["vib_lr_peak_median"] = float(np.median(LR_Bm[tr_b].max(axis=(1, 2))))
    res["via_lr_peak_median"] = float(np.median(LR_A[tr_a].max(axis=(1, 2))))
    res["vib_hr_sky"] = float(np.median(P.border_bg(HR_B[tr_b])))
    print(json.dumps(res, indent=1))
    (ROOT / "runs/pilot").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs/pilot/vib_measurements.json").write_text(json.dumps(res, indent=1))
