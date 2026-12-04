"""Is the -13 % arc deficit on VI.B also there in simulation, where the true HR image is known exactly?

The brightness-refit diagnostic of flux_summary.py / ablate_summary.py (fit a*SR+b to the HR image per image, then
measure the flux in the 10 % aperture of the HR image) applied to the held-out VI.A test images (1000):
  clean     VI.A test LR -> SR, as in notebook 05: bicubic and the VI.A EDSR.
  HSC-like  VI.A test HR degraded with pilot_degrade (fixed seed) -> SR: bicubic, the VI.A EDSR and the pilot model
            pre-trained on that degradation (runs/pilot/edsr_realistic_pretrained.pt).
If the pilot model also misses arc flux on HSC-like simulations, the deficit comes from the model and loss on this
kind of input (blur + noise), not from a sim-to-real mismatch. The HSC-like results are also split by the per-image
zoom (arc size; VI.B arcs match zoom ~0.3), PSF sigma and sky noise.
Two effects of the real VI.B pairs are then measured: noise in the HST image biasing the aperture (VI.B-level noise
added to the simulated HR targets; aperture from a smoothed copy, s = 1 HR px), and the sub-pixel offset between the
HSC and HST images (outputs shifted onto the HST image). CPU only.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as nd_shift
from skimage.registration import phase_cross_correlation

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402
import pilot_degrade as D  # noqa: E402
import pilot_train as PT  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "12")))
CPU = torch.device("cpu")


def refit(X, H):
    out = []
    for s, h in zip(X, H):
        a, b = np.linalg.lstsq(np.c_[s.ravel(), np.ones(s.size)], h.ravel(), rcond=None)[0]
        out.append(a * s + b)
    return np.array(out, np.float32)


def per_image(pred, H):
    mask = P.aperture(H, 0.1)
    fh, rh = P.flux_and_radius(H, mask)
    f, r = P.flux_and_radius(pred, mask)
    fo, ro = P.flux_and_radius(refit(pred, H), mask)
    return dict(psnr=S.metrics(pred, H).psnr.values, flux10=f / fh - 1, radius=r / rh - 1,
                refit_flux10=fo / fh - 1, refit_radius=ro / rh - 1)


def describe(d):
    out = {k: float(np.mean(v)) for k, v in d.items()}
    _, lo, hi = S.bootstrap_diff(d["refit_flux10"], np.zeros_like(d["refit_flux10"]))[:3]
    out["refit_flux10_ci"] = [float(lo), float(hi)]
    out["refit_flux10_frac_negative"] = float((d["refit_flux10"] < 0).mean())
    return out


def smooth(X, s=1.0):
    return np.array([gaussian_filter(x, s) for x in X], np.float32)


def deficit(pred, H, mask_src):
    """Refit arc-flux error with the 10 % aperture taken from mask_src (H itself, or a smoothed copy)."""
    mask = P.aperture(mask_src, 0.1)
    fh, _ = P.flux_and_radius(H, mask)
    fo, _ = P.flux_and_radius(refit(pred, H), mask)
    return fo / fh - 1


def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    LR_A, HR_A, _ = S.load_pairs("a")
    te = np.array(S.load_split("a")["test"])
    m_a = PT.load_model(ROOT / "weights/edsr_superres_a_best.pt").eval()
    m_p = PT.load_model(ROOT / "runs/pilot/edsr_realistic_pretrained.pt").eval()
    res = {}

    H = HR_A[te]
    with torch.no_grad():
        clean = {"bicubic": S.upsample_np(LR_A[te]), "VI.A EDSR": S.predict_sr(m_a, LR_A, te, CPU)}
    res["clean VI.A test"] = {k: describe(per_image(v, H)) for k, v in clean.items()}

    gen = torch.Generator().manual_seed(2026)
    lrs, tgts, prm = [], [], []
    hr = torch.from_numpy(H)[:, None]
    for s in range(0, len(te), 50):
        lr, tgt, p = D.degrade(hr[s:s + 50], gen, D.CFG, return_params=True)
        lrs.append(lr[:, 0])
        tgts.append(tgt[:, 0])
        prm.append(p)
    LRd = torch.cat(lrs).numpy().astype(np.float32)
    Hd = torch.cat(tgts).numpy().astype(np.float32)
    par = {k: torch.cat([p[k] for p in prm]).numpy() for k in ("zoom", "psf", "s0")}
    idx = np.arange(len(LRd))
    with torch.no_grad():
        hsc = {"bicubic": S.upsample_np(LRd), "VI.A EDSR": S.predict_sr(m_a, LRd, idx, CPU),
               "pilot model (full degradation)": S.predict_sr(m_p, LRd, idx, CPU)}
    rows = {k: per_image(v, Hd) for k, v in hsc.items()}
    res["HSC-like VI.A test"] = {k: describe(v) for k, v in rows.items()}

    pm = rows["pilot model (full degradation)"]["refit_flux10"]
    z = par["zoom"]
    bins = {"zoom < 0.35 (VI.B-sized arcs)": z < 0.35, "0.35 <= zoom < 0.6": (z >= 0.35) & (z < 0.6),
            "0.6 <= zoom < 1": (z >= 0.6) & (z < 1), "no zoom (VI.A-sized arcs)": z >= 1}
    split = {}
    for name, rws in rows.items():
        split[name] = {b: dict(n=int(m.sum()), refit_flux10=float(rws["refit_flux10"][m].mean()),
                               psnr=float(rws["psnr"][m].mean())) for b, m in bins.items()}
    res["HSC-like, split by zoom"] = split
    res["pilot model: rank correlation of refit arc flux with"] = {
        "zoom (arc size)": rank_corr(pm, z), "PSF sigma": rank_corr(pm, par["psf"]),
        "sky noise s0": rank_corr(pm, par["s0"])}
    psf_t = np.quantile(par["psf"], [1 / 3, 2 / 3])
    s0_t = np.quantile(par["s0"], [1 / 3, 2 / 3])
    res["pilot model: refit arc flux by tercile (low, mid, high)"] = {
        "PSF sigma": [float(pm[np.digitize(par["psf"], psf_t) == i].mean()) for i in range(3)],
        "sky noise s0": [float(pm[np.digitize(par["s0"], s0_t) == i].mean()) for i in range(3)]}

    # 2. HR noise in the aperture: HST HR images are noisy, and an aperture of pixels above 10 % of the peak picks
    # positive noise, which a smooth output cannot match. Add VI.B-level HR noise to the simulated targets.
    _, HR_B, _ = S.load_pairs("b")
    teb = np.array(S.load_split("b")["test"])
    HB = HR_B[teb]
    ring = np.ones(HB.shape[1:], bool)
    ring[8:-8, 8:-8] = False
    rel = np.array([h[ring].std() for h in HB]) / (HB.max((1, 2)) - P.border_bg(HB))
    rng = np.random.default_rng(0)
    amp = rng.choice(rel, len(Hd)) * (Hd.max((1, 2)) - P.border_bg(Hd))
    Hn = Hd + amp[:, None, None] * rng.standard_normal(Hd.shape).astype(np.float32)
    Hn_s = smooth(Hn)
    sr_p, bic = hsc["pilot model (full degradation)"], hsc["bicubic"]
    res["HSC-like, VI.B-level noise added to the HR target"] = {
        "VI.B HR noise / (peak - bg), median": float(np.median(rel)),
        "pilot, aperture from noisy HR": float(deficit(sr_p, Hn, Hn).mean()),
        "pilot, aperture from smoothed noisy HR": float(deficit(sr_p, Hn, Hn_s).mean()),
        "bicubic, aperture from noisy HR": float(deficit(bic, Hn, Hn).mean()),
        "bicubic, aperture from smoothed noisy HR": float(deficit(bic, Hn, Hn_s).mean())}

    # 3. Registration of the real pairs: sub-pixel offset of each SR output from its HST image (phase correlation on
    # the pilot output, 1/20 px), then the refit diagnostic and PSNR with outputs shifted onto the HST image. This uses
    # the test HR images, so it is a diagnostic of what registration is worth, not a result.
    pilot = np.load(ROOT / "runs/pilot/test_preds_b.npz")
    preds = {"pilot model, no fine-tuning": [pilot["realistic_no_fine-tuning"]],
             "tail, 10 pairs (3 subsets)": [np.load(ROOT / f"runs/adapt/n010_s{s}_tail_pred.npy") for s in range(3)],
             "VI.A EDSR": [pilot["old_VI.A_no_fine-tuning"]], "bicubic + brightness fit": [pilot["bicubic_+_brightness_fit"]]}
    preds = {k: [p.astype(np.float32) for p in v] for k, v in preds.items()}
    sh = np.array([phase_cross_correlation(h, p, upsample_factor=20, normalization=None)[0]
                   for h, p in zip(HB, preds["pilot model, no fine-tuning"][0])])
    mag = np.hypot(*sh.T)
    failed = mag > 5
    sh[failed] = 0
    HB_s = smooth(HB)
    reg = {"offset HR px, median": float(np.median(mag)), "offset > 0.5 px": int((mag > 0.5).sum()),
           "registration failed (> 5 px, left unshifted)": int(failed.sum())}
    for k, ps in preds.items():
        al = [np.array([nd_shift(x, v, order=3, mode="nearest") for x, v in zip(p, sh)], np.float32) for p in ps]
        reg[k] = {"refit flux": float(np.mean([deficit(p, HB, HB).mean() for p in ps])),
                  "refit flux, aligned": float(np.mean([deficit(p, HB, HB).mean() for p in al])),
                  "refit flux, aligned, smoothed aperture": float(np.mean([deficit(p, HB, HB_s).mean() for p in al])),
                  "PSNR": float(np.mean([S.metrics(p, HB).psnr.mean() for p in ps])),
                  "PSNR, aligned": float(np.mean([S.metrics(p, HB).psnr.mean() for p in al]))}
    res["VI.B test: registration and aperture noise"] = reg

    (ROOT / "report/results_12_sim_deficit.json").write_text(json.dumps(res, indent=1))
    for part in ("clean VI.A test", "HSC-like VI.A test"):
        print(f"=== {part} (n = {len(te)})")
        for k, d in res[part].items():
            print(f"  {k:32s} PSNR {d['psnr']:6.2f} | flux {d['flux10']:+.3f} | refit flux {d['refit_flux10']:+.3f} "
                  f"[{d['refit_flux10_ci'][0]:+.3f}, {d['refit_flux10_ci'][1]:+.3f}] neg {d['refit_flux10_frac_negative']:.2f}"
                  f" | radius {d['radius']:+.3f} | refit radius {d['refit_radius']:+.3f}")
    print("=== HSC-like, refit arc flux by zoom")
    for k, d in split.items():
        print(f"  {k:32s} " + " | ".join(f"{b.split(' (')[0]}: {v['refit_flux10']:+.3f} (n={v['n']})" for b, v in d.items()))
    print("rank corr:", res["pilot model: rank correlation of refit arc flux with"])
    print("terciles:", res["pilot model: refit arc flux by tercile (low, mid, high)"])
    print("=== HSC-like, VI.B-level noise added to the HR target")
    for k, v in res["HSC-like, VI.B-level noise added to the HR target"].items():
        print(f"  {k:42s} {v:+.4f}")
    print("=== VI.B test: registration and aperture noise")
    for k, v in reg.items():
        print(f"  {k:32s}", v if not isinstance(v, dict) else " | ".join(f"{a}: {b:+.3f}" if abs(b) < 1 else f"{a}: {b:.2f}"
                                                                         for a, b in v.items()))
