"""Realistic (HSC-like) degradation of VI.A simulated HR images, with randomised parameters (domain randomisation).
Sky level, sky noise and PSF width are drawn from per-image values measured on the 243 VI.B train pairs
(runs/pilot/vib_train_params.npz, made by pilot_params.py). Nothing from VI.B valid/test is used.

Pipeline per sample:
  zoom out (optional) -> random 128 crop (= HR target) -> Gaussian PSF -> anti-aliased bicubic 2x shrink
  -> normalise peak to 1 -> raise sky to a real HSC sky level -> correlated, signal-dependent Gaussian noise
  -> renormalise peak to 1 (VI.B LR files are max-normalised) -> brightness fit a*x+b (what the networks see on VI.B).

cfg["off"] switches parts off for the ablation (ablate_degrade.py): any of "zoom", "lens", "psf", "sky", "noise".
cfg["psf_scale"] multiplies the PSF sigma (the PSF width sweep in ablate_degrade.py).
The random numbers are drawn the same way whatever is switched off, so the variants see the same crops and parameters.
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
EMP = {k: v for k, v in np.load(ROOT / "runs/pilot/vib_train_params.npz").items()}

CFG = dict(
    p_zoom=0.8, zoom=(0.2, 1.0),            # log-uniform; VI.B arcs are ~3x smaller in pixels (radius 9 vs 28 HR px)
    crop=128,                               # HR crop = VI.B HR size
    p_lens=0.9,                             # add lens-galaxy light (VI.A sims are bare rings; real lenses are not)
    lens_peak=(2.0, 60.0),                  # lens-light peak / arc peak, log-uniform
    lens_re=(3.0, 15.0),                    # Sersic effective radius, HR px, log-uniform (real HST cores ~10 px across)
    lens_n=(0.7, 2.0),                      # Sersic index (n=4 is a 1-pixel spike at this scale)
    lens_q=(0.6, 1.0),                      # axis ratio
    psf_jitter=0.125,                       # +- around a sampled real per-image PSF sigma (HR px)
    psf_scale=1.0,                          # multiplies the PSF sigma (PSF width sweep only)
    s0_jitter=(0.9, 1.1),                   # x a sampled real per-image sky-noise std (input scale)
    gain_k=(5e-4, 3e-2),                    # var = s0^2 + k * signal (input scale), log-uniform
    noise_corr_sigma=(0.45, 0.65),          # Gaussian smoothing of the noise (HSC coadd noise is correlated)
    off=(),                                 # parts switched off (ablation only)
)


def _u(gen, lo, hi, n):
    return lo + (hi - lo) * torch.rand(n, generator=gen)


def _gauss_kernels(sigmas, radius):
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k1 = torch.exp(-x[None] ** 2 / (2 * sigmas[:, None] ** 2))
    k1 = k1 / k1.sum(1, keepdim=True)
    return k1[:, :, None] * k1[:, None, :]  # (N, 2r+1, 2r+1)


def _blur(x, sigmas):
    """Per-sample Gaussian blur of (N,1,H,W) with reflect padding (grouped conv)."""
    r = int(math.ceil(3.5 * float(sigmas.max())))
    k = _gauss_kernels(sigmas, r)[:, None]
    n = x.shape[0]
    xp = F.pad(x.reshape(1, n, *x.shape[2:]), (r, r, r, r), mode="reflect")
    return F.conv2d(xp, k, groups=n).reshape_as(x)


def _zoom_out(hr, z):
    """Shrink a (1,H,W) image by z, pad back to H x W with its border median, renormalise peak to 1."""
    h = hr.shape[-1]
    m = max(8, int(round(h * z)))
    small = F.interpolate(hr[None], size=(m, m), mode="bicubic", antialias=True, align_corners=False)[0]
    b = torch.cat([hr[..., 0, :], hr[..., -1, :], hr[..., :, 0], hr[..., :, -1]], -1).median()
    out = torch.full_like(hr, float(b))
    o = (h - m) // 2
    out[..., o:o + m, o:o + m] = small
    return out / out.max().clamp_min(1e-6)


def _sersic(c, cy, cx, re, n, q, theta):
    """Peak-normalised elliptical Sersic profile on a c x c grid, centred at (cy, cx)."""
    yy, xx = torch.meshgrid(torch.arange(c, dtype=torch.float32), torch.arange(c, dtype=torch.float32), indexing="ij")
    dy, dx = yy - cy, xx - cx
    ct, st = math.cos(theta), math.sin(theta)
    u, v = ct * dx + st * dy, -st * dx + ct * dy
    r = torch.sqrt(u ** 2 * q + v ** 2 / q + 0.25)           # +0.25 px^2 softening at the centre
    bn = 2 * n - 1 / 3
    return torch.exp(-bn * (r / re) ** (1 / n))


def degrade(hr, gen, cfg=CFG, return_params=False):
    """hr: (N,1,H,W) clean simulated HR in [0,1]. Returns (lr_input (N,1,c/2,c/2), hr_target (N,1,c,c)[, params])."""
    n, c = hr.shape[0], cfg["crop"]
    off = set(cfg.get("off", ()))
    a, b = float(EMP["a"]), float(EMP["b"])
    zl = torch.exp(_u(gen, math.log(cfg["zoom"][0]), math.log(cfg["zoom"][1]), n))
    zoom = torch.where(torch.rand(n, generator=gen) < cfg["p_zoom"], zl, torch.ones(n))
    tgt = []
    for i in range(n):
        x = _zoom_out(hr[i], float(zoom[i])) if zoom[i] < 1 and "zoom" not in off else hr[i]
        H = x.shape[-1]
        oy = 2 * int(torch.randint(0, (H - c) // 2 + 1, (1,), generator=gen))
        ox = 2 * int(torch.randint(0, (H - c) // 2 + 1, (1,), generator=gen))
        y = x[..., oy:oy + c, ox:ox + c]
        if float(torch.rand(1, generator=gen)) < cfg["p_lens"]:
            ll = math.exp(float(_u(gen, math.log(cfg["lens_peak"][0]), math.log(cfg["lens_peak"][1]), 1)))
            gal = _sersic(c, (H - 1) / 2 - oy, (H - 1) / 2 - ox, math.exp(float(_u(gen, math.log(cfg["lens_re"][0]), math.log(cfg["lens_re"][1]), 1))),
                          float(_u(gen, *cfg["lens_n"], 1)), float(_u(gen, *cfg["lens_q"], 1)),
                          float(_u(gen, 0, math.pi, 1)))
            if "lens" not in off:
                y = y + ll * gal[None]
                y = y / y.max()
        tgt.append(y)
    tgt = torch.stack(tgt)

    j = torch.randint(0, len(EMP["psf"]), (n,), generator=gen).numpy()      # one real image's sky / noise / PSF
    psf = torch.from_numpy(EMP["psf"][j]).float().clamp_min(0.5) + _u(gen, -cfg["psf_jitter"], cfg["psf_jitter"], n)
    psf = psf * cfg.get("psf_scale", 1.0)
    lr = F.interpolate(tgt if "psf" in off else _blur(tgt, psf), scale_factor=0.5, mode="bicubic", antialias=True, align_corners=False)
    lr = lr / lr.flatten(1).max(1).values.clamp_min(1e-6)[:, None, None, None]

    def bmed(x):
        return torch.cat([x[..., :6, :].flatten(1), x[..., -6:, :].flatten(1)], 1).median(1).values

    sky = torch.from_numpy(EMP["sky_raw"][j]).float()
    if "sky" in off:
        base = bmed(lr)
    else:
        lr = lr + (sky - bmed(lr)).clamp_min(0)[:, None, None, None]
        base = sky

    s0 = torch.from_numpy(EMP["s0"][j]).float() * _u(gen, *cfg["s0_jitter"], n) / a   # input scale -> raw scale
    lo, hi = math.log(cfg["gain_k"][0]), math.log(cfg["gain_k"][1])
    k = torch.exp(_u(gen, lo, hi, n)) / a                                          # var scales as 1/a^2 * a
    cs = _u(gen, *cfg["noise_corr_sigma"], n)
    w = _blur(torch.randn(lr.shape, generator=gen), cs)
    w = w / w.flatten(1).std(1)[:, None, None, None]
    signal = (lr - base[:, None, None, None]).clamp_min(0)
    if "noise" not in off:
        lr = lr + torch.sqrt(s0[:, None, None, None] ** 2 + k[:, None, None, None] * signal) * w
    lr = lr / lr.flatten(1).max(1).values[:, None, None, None]
    lr = a * lr + b
    if return_params:
        return lr, tgt, dict(zoom=zoom, psf=psf, sky=sky, s0=s0 * a, k=k * a, corr_sigma=cs, real_idx=torch.from_numpy(j))
    return lr, tgt
