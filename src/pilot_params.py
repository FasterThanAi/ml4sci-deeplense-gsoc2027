"""Per-image degradation parameters measured on the 243 VI.B train pairs, sampled by pilot_degrade.degrade.
sky_raw: border median of the raw (max-normalised) HSC LR image.
s0: sky noise std in the network input scale (dark pixels, neighbour differences, corrected for noise correlation).
rho: lag-1 noise correlation of dark pixels. psf: per-image fitted Gaussian PSF sigma (HR px)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import measure_vib as M  # noqa: E402


def dark_noise(L, w=6):
    """Per image: std and lag-1 correlation of the noise from pixels in the darkest 50 % (smoothed intensity)."""
    s0, rho = [], []
    for x in L:
        sm = gaussian_filter(x, 1.5)
        dark = sm < np.median(sm)
        hp = x - gaussian_filter(x, 3.0)          # remove sky and smooth structure
        a, b = hp[:, :-1][dark[:, :-1] & dark[:, 1:]], hp[:, 1:][dark[:, :-1] & dark[:, 1:]]
        r = float(np.corrcoef(a, b)[0, 1])
        d = (a - b) / np.sqrt(2)
        sd = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(max(1 - r, 0.05))
        s0.append(sd); rho.append(r)
    return np.array(s0), np.array(rho)


if __name__ == "__main__":
    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LR_Bm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
    tr = S.load_split("b")["train"]
    tr = tr[~np.isin(tr, [11])]           # HR_12.npy is corrupt (horizontal stripes, no source)
    m = M.frame(64, 6)
    sky_raw = np.median(LR_B[tr][:, m], axis=1)
    s0, rho = dark_noise(LR_Bm[tr])
    psf = M.per_image_psf(LR_Bm, HR_B, tr, np.arange(0, 6.01, 0.25))
    np.savez(ROOT / "runs/pilot/vib_train_params.npz", sky_raw=sky_raw, s0=s0, rho=rho, psf=psf,
             a=fit["a"], b=fit["b"], raw_peak=LR_B[tr].max((1, 2)))
    q = lambda x: np.round(np.quantile(x, [.1, .5, .9]), 4).tolist()
    print("sky_raw", q(sky_raw), "s0", q(s0), "rho", q(rho), "psf", q(psf), "raw peak", q(LR_B[tr].max((1, 2))))
