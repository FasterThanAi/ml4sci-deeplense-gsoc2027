"""Prototype physics checks for DeepLense super-resolution (CPU only).

1. Re-degradation consistency: degrade the SR output with the telescope operator D (known for VI.A, fitted on train
   pairs for VI.B) and compare with the LR input, normalised by a signal-dependent noise model fitted on train pairs.
   Reduced chi2 ~ 1: consistent with the input. < 1: the output reproduces the input noise. > 1: inconsistent.
   This needs no HR image, so it also works on real survey images without a Hubble counterpart.
2. Flux and ring-size checks against HR: background-subtracted flux in the lensed-light aperture, and the
   flux-weighted radius (a simple Einstein-radius proxy).
3. Injection test: add a small Gaussian blob (a fake "hallucinated subhalo") to the SR output and measure how often the
   local consistency statistic flags it, with the threshold set on validation images (5 % false alarms).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.stats import spearmanr
from skimage.transform import resize

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / ("runs/physics_smoke" if SMOKE else "runs/physics")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
DEV = torch.device("cpu")
RNG = np.random.default_rng(0)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- degradation operator and noise model
def degrade(X, sigma):
    """Gaussian PSF blur (sigma in HR pixels; 0 = none), then anti-aliased bicubic 2x shrink."""
    h, w = X.shape[1] // 2, X.shape[2] // 2
    return np.stack([resize(gaussian_filter(x, sigma) if sigma > 0 else x, (h, w), order=3, anti_aliasing=True)
                     for x in X]).astype(np.float32)


def fit_operator(LRm, HR, idx, sigmas):
    """LR ~ alpha * degrade(HR, sigma) + beta, fitted on train pairs.
    sigma: highest mean per-image correlation (does not depend on alpha, beta). alpha: median ratio of
    background-subtracted aperture flux (a flux-conserving photometric scale); beta: median background offset.
    A plain least-squares slope is not used: on misaligned cross-instrument pairs it is pulled towards 0."""
    rows = []
    L = LRm[idx]
    mask = aperture(L)
    fl, _ = flux_and_radius(L, mask)
    for s in sigmas:
        d = degrade(HR[idx], s)
        corr = np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(d, L)])
        fd, _ = flux_and_radius(d, mask)
        al = float(np.median(fl / np.maximum(fd, 1e-12)))
        be = float(np.median(border_bg(L) - al * border_bg(d)))
        rms = float(np.sqrt(((L - (al * d + be)) ** 2).mean()))
        rows.append(dict(sigma=float(s), alpha=al, beta=be, corr=float(corr), rms=rms))
    best = max(rows, key=lambda r: r["corr"])
    return best, rows


def apply_op(X, op):
    return op["alpha"] * degrade(X, op["sigma"]) + op["beta"]


def fit_noise(LRm, HR, idx, op, n_bins=60):
    """Mean squared (LR - D(HR)) as a piecewise-constant function of max(D(HR), 0), in intensity bins with equal pixel counts
    on train pairs. Piecewise constant, so chi2 of D(HR) on the fitting pairs is exactly 1."""
    d = apply_op(HR[idx], op)
    r = (LRm[idx] - d).ravel()
    i = np.clip(d, 0, None).ravel()
    edges = np.unique(np.quantile(i, np.linspace(0, 1, n_bins + 1)))
    which = np.clip(np.digitize(i, edges) - 1, 0, len(edges) - 2)
    xs = np.array([i[which == b].mean() for b in range(len(edges) - 1)])
    vs = np.array([(r[which == b] ** 2).mean() for b in range(len(edges) - 1)])  # includes operator bias
    return dict(edges=edges.tolist(), bins_x=xs.tolist(), bins_var=vs.tolist())


def noise_var(noise, x):
    e, v = np.asarray(noise["edges"]), np.asarray(noise["bins_var"])
    return v[np.clip(np.digitize(np.clip(x, 0, None), e) - 1, 0, len(v) - 1)]


def consistency(SR, LRm, op, noise, win=5):
    """Per-image reduced chi2 and the max of a local (win x win LR pixels) chi2 map."""
    d = apply_op(SR, op)
    var = noise_var(noise, d)
    z2 = (LRm - d) ** 2 / var
    local = np.stack([uniform_filter(z, win, mode="reflect") for z in z2])
    return z2.mean(axis=(1, 2)), local.max(axis=(1, 2)), (LRm - d)


# ---------------------------------------------------------------- flux and ring size
def border_bg(X, w=8):
    m = np.ones(X.shape[1:], bool)
    m[w:-w, w:-w] = False
    return np.median(X[:, m], axis=1)


def aperture(HR, frac=0.1):
    bg = border_bg(HR)
    pk = HR.max(axis=(1, 2))
    return HR > (bg + frac * (pk - bg))[:, None, None]


def flux_and_radius(X, mask):
    bg = border_bg(X)
    Y = np.clip(X - bg[:, None, None], 0, None) * mask
    n = X.shape[1]
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    rr = np.hypot(yy, xx)
    flux = Y.sum(axis=(1, 2))
    return flux, (Y * rr).sum(axis=(1, 2)) / np.maximum(flux, 1e-12)


def flux_report(SR, HR):
    mask = aperture(HR)
    f, r = flux_and_radius(SR, mask)
    fh, rh = flux_and_radius(HR, mask)
    ef, er = f / fh - 1, r / rh - 1
    return dict(flux_rel_err_mean=float(ef.mean()), flux_rel_err_absmedian=float(np.median(np.abs(ef))),
                radius_rel_err_mean=float(er.mean()), radius_rel_err_absmedian=float(np.median(np.abs(er))),
                total_flux_rel_err_mean=float((SR.sum(axis=(1, 2)) / HR.sum(axis=(1, 2)) - 1).mean()))


# ---------------------------------------------------------------- injection test
def inject(SR, HR, amp, s=1.5, seed=0):
    """Add a Gaussian blob (sigma s HR px, peak amp) at a random pixel of the lensed-light aperture of each image."""
    rng = np.random.default_rng(seed)
    mask = aperture(HR)
    n = SR.shape[1]
    yy, xx = np.mgrid[:n, :n]
    out, blob_flux = SR.copy(), []
    for j in range(len(SR)):
        ys, xs = np.nonzero(mask[j])
        t = rng.integers(len(ys))
        blob = amp * np.exp(-((yy - ys[t]) ** 2 + (xx - xs[t]) ** 2) / (2 * s * s))
        out[j] += blob
        blob_flux.append(blob.sum())
    return out, np.array(blob_flux)


def run(which, methods, final, LR, LRm, HR, sp, op_sigmas, amps):
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    if SMOKE:
        tr, va, te = tr[:60], va[:40], te[:40]
    fit_idx = tr if len(tr) <= 600 else RNG.choice(tr, 600, replace=False)
    op, grid = fit_operator(LRm, HR, fit_idx, op_sigmas)
    noise = fit_noise(LRm, HR, fit_idx, op)
    log(f"VI.{which.upper()} operator: {op} | noise std {np.sqrt(noise['bins_var'][0]):.5f} (dark) .. "
        f"{np.sqrt(noise['bins_var'][-1]):.5f} (bright)")

    res = dict(operator=op, operator_grid=grid, noise=noise, test={}, n_test=len(te))
    preds = {}
    for name, fn in methods.items():
        SR = fn(te)
        preds[name] = SR
        chi, loc, _ = consistency(SR, LRm[te], op, noise)
        m = S.metrics(SR, HR[te])
        res["test"][name] = dict(psnr=float(m.psnr.mean()), ssim=float(m.ssim.mean()),
                                 chi2_mean=float(chi.mean()), chi2_median=float(np.median(chi)),
                                 chi2_local_max_median=float(np.median(loc)), **flux_report(SR, HR[te]))
        if name != "HR (oracle)":
            rho, p = spearmanr(chi, m.psnr)
            res["test"][name].update(spearman_chi2_vs_psnr=float(rho), spearman_p=float(p))
        log(f"  {name:28s} PSNR {m.psnr.mean():7.3f} | chi2 {chi.mean():6.3f} | "
            f"flux err {res['test'][name]['flux_rel_err_mean']:+.4f} | radius err {res['test'][name]['radius_rel_err_mean']:+.4f}")

    # injection test on the final model: threshold from clean validation outputs (5 % false alarms)
    SRv = methods[final](va)
    _, loc_v, _ = consistency(SRv, LRm[va], op, noise)
    thr = float(np.quantile(loc_v, 0.95))
    _, loc_clean, _ = consistency(preds[final], LRm[te], op, noise)
    arc_flux, _ = flux_and_radius(HR[te], aperture(HR[te]))
    inj = dict(threshold_local_chi2=thr, false_alarm_test=float((loc_clean > thr).mean()), rows=[])
    for a in amps:
        X, bf = inject(preds[final], HR[te], a)
        _, loc, _ = consistency(X, LRm[te], op, noise)
        inj["rows"].append(dict(amp=a, detect_rate=float((loc > thr).mean()),
                                blob_flux_over_arc_flux_median=float(np.median(bf / arc_flux))))
        log(f"  inject amp {a:.3f}: detected {inj['rows'][-1]['detect_rate']:.2%} "
            f"(blob = {inj['rows'][-1]['blob_flux_over_arc_flux_median']:.2%} of arc flux)")
    res["injection"] = inj
    np.savez_compressed(OUT / f"preds_{which}.npz", idx=te, **{k.replace(" ", "_"): v.astype(np.float16) for k, v in preds.items()})
    return res


def load_model(path):
    m = S.EDSR()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
    return m.eval()


if __name__ == "__main__":
    W = ROOT / "weights"
    sigmas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    amps = [0.005, 0.01, 0.02, 0.05, 0.1]
    results = {}

    LR_A, HR_A, _ = S.load_pairs("a")
    m_a = load_model(W / "edsr_superres_a_best.pt")
    methods_a = {
        "bicubic": lambda i: S.upsample_np(LR_A[i]),
        "EDSR": lambda i: S.predict_sr(m_a, LR_A, i, DEV),
        "EDSR + TTA (final)": lambda i: S.predict_sr(m_a, LR_A, i, DEV, tta=True),
        "HR (oracle)": lambda i: HR_A[i],
    }
    results["vi_a"] = run("a", methods_a, "EDSR + TTA (final)", LR_A, LR_A, HR_A, S.load_split("a"), sigmas, amps)
    del LR_A, HR_A

    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LR_Bm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)  # same brightness-matched input the networks were given
    mb = {k: load_model(W / f"edsr_superres_{f}.pt") for k, f in
          [("no fine-tuning", "a_best"), ("from scratch", "b_from_scratch"), ("fine-tuned", "b_finetuned")]}
    methods_b = {"bicubic + brightness fit": lambda i: fit["a"] * S.upsample_np(LR_B[i]) + fit["b"]}
    for k, m in mb.items():
        methods_b[f"EDSR, {k}"] = (lambda mm: (lambda i: S.predict_sr(mm, LR_Bm, i, DEV)))(m)
    methods_b["HR (oracle)"] = lambda i: HR_B[i]
    results["vi_b"] = run("b", methods_b, "EDSR, fine-tuned", LR_B, LR_Bm, HR_B, S.load_split("b"), sigmas, amps)

    (OUT / "physics_checks.json").write_text(json.dumps(results, indent=2))
    log("wrote", OUT / "physics_checks.json")
