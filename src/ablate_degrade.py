"""Which part of the HSC-like degradation matters? Leave-one-out ablation of pilot_degrade (CPU).

Each variant repeats stage 1 of pilot_train.py (start from the VI.A EDSR, 15 epochs on VI.A HR images degraded on the
fly, epoch chosen on the 27 VI.B validation pairs) with one part of the degradation switched off:
  no_zoom   arcs keep their VI.A size (no zoom-out)       no_lens   no lens-galaxy light
  no_psf    no seeing blur (only the bicubic 2x shrink)   no_sky    no raised HSC sky level
  no_noise  no added noise
and full_seed43 is the full degradation with another seed, to show how much two identical set-ups differ.
PSF width sweep: psf_x<s> is the full degradation with every PSF sigma multiplied by s (the fitted per-image VI.B
sigmas are kept as the shape of the distribution), to test whether a wider or narrower PSF changes the arc deficit.
The full degradation with seed 42 is the existing runs/pilot/edsr_realistic_pretrained.pt (its augmentation seed was
not fixed, so even an exact rerun would differ a little). Switching a part off does not
change the random draws (see pilot_degrade.py), so the variants see the same images, crops and parameters.

Each pre-trained variant is then scored on VI.B test (no fine-tuning) and adapted with the upsampler + output conv
("tail") on 10 real pairs, 3 subsets, as in adapt_fewshot.py. Results go to runs/ablate/<variant>/; finished parts are
skipped and stage 1 resumes from its last epoch. VARIANTS=a,b picks the variants (default all); split them over
workers with WORKER / NWORKERS.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import adapt_fewshot as A  # noqa: E402
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402
import pilot_degrade as D  # noqa: E402
import pilot_train as PT  # noqa: E402
from sweep_realpairs import affine_psnr  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / ("runs/ablate_smoke" if SMOKE else "runs/ablate")
VARIANTS = {  # name: (changes to pilot_degrade.CFG, seed); ordered so that each worker starts with the most informative run
    "no_psf": (dict(off=("psf",)), 42),
    "full_seed43": (dict(), 43),
    "no_lens": (dict(off=("lens",)), 42),
    "no_noise": (dict(off=("noise",)), 42),
    "no_sky": (dict(off=("sky",)), 42),
    "no_zoom": (dict(off=("zoom",)), 42),
    "psf_x0.7": (dict(psf_scale=0.7), 42),
    "psf_x1.3": (dict(psf_scale=1.3), 42),
    "psf_x1.6": (dict(psf_scale=1.6), 42),
    "psf_x2.0": (dict(psf_scale=2.0), 42),
}
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def scores(pred, HR):
    m = S.metrics(pred, HR)
    return dict(psnr=m.psnr.tolist(), ssim=m.ssim.tolist(), psnr_affine=affine_psnr(pred, HR).tolist(),
                flux=P.flux_report(pred, HR))


if __name__ == "__main__":
    LR_A, HR_A, _ = S.load_pairs("a")
    del LR_A
    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LRm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
    sp_a, sp = S.load_split("a"), S.load_split("b")
    tr_a, tr, va, te = sp_a["train"], sp["train"], sp["valid"], sp["test"]
    tr_clean = tr[tr != 11]  # HR_12.npy is corrupt
    cfg1 = dict(epochs=15, batch_size=32, lr=1e-4, warmup_epochs=1, seed=42)  # as pilot_train.py stage 1
    if SMOKE:
        tr_a = tr_a[:64]
        cfg1.update(epochs=2)
    w, nw = int(os.environ.get("WORKER", "0")), int(os.environ.get("NWORKERS", "1"))
    todo = os.environ.get("VARIANTS", "no_psf" if SMOKE else ",".join(VARIANTS)).split(",")
    names = todo if SMOKE else todo[w::nw]
    for name in names:
        change, seed = VARIANTS[name]
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        dcfg = dict(D.CFG, **change)
        pre = out / "edsr_realistic_pretrained.pt"
        if pre.exists():
            ck = torch.load(pre, map_location="cpu", weights_only=False)
            state, best_epoch, best_valid = ck["state_dict"], ck["epoch"], ck["valid_psnr"]
            log(name, "stage 1 already done")
        else:
            torch.manual_seed(seed)  # dihedral augmentation; the original pilot_train.py run left this seed unset
            log(name, f"stage 1: changes {change or 'none'}, seed {seed}")
            best = PT.pretrain(HR_A, tr_a, LRm, HR_B, va, dict(cfg1, seed=seed), out=out, seed=seed, dcfg=dcfg)
            state, best_epoch, best_valid = best["state"], best["epoch"], best["psnr"]
        res_path = out / "no_finetuning.json"
        if not res_path.exists():
            pred = S.predict_sr(PT.load_model(state), LRm, te, torch.device("cpu"))
            np.save(out / "no_finetuning_pred.npy", pred.astype(np.float16))
            res = dict(variant=name, change=change, seed=seed, best_epoch=best_epoch, valid_psnr=best_valid,
                       test_idx=te.tolist(), **scores(pred, HR_B[te]))
            res_path.write_text(json.dumps(res, default=float))
            log(f"{name} no fine-tuning: test PSNR {np.mean(res['psnr']):.3f} | oracle {np.mean(res['psnr_affine']):.3f} | "
                f"flux {res['flux']['flux_rel_err_mean']:+.3f} | radius {res['flux']['radius_rel_err_mean']:+.3f} | "
                f"valid {best_valid:.3f} @ epoch {best_epoch}")
        A.load_base = lambda: PT.load_model(state)  # adapt from this variant instead of runs/pilot
        for s in range(1 if SMOKE else A.SUBSETS):
            path = out / f"n010_s{s}_tail.json"
            if path.exists():
                continue
            idx = np.random.default_rng(1000 + s).permutation(tr_clean)[:10]  # same subsets as adapt_fewshot.py
            t0 = time.time()
            model, best, hist, n_train = A.run("tail", idx, LRm, HR_B, va, 42 + s)
            pred = S.predict_sr(model, LRm, te, torch.device("cpu"))
            np.save(out / f"n010_s{s}_tail_pred.npy", pred.astype(np.float16))
            res = dict(variant=name, n=10, subset=s, method="tail", best_step=best["step"], valid_psnr=best["psnr"],
                       valid_history=hist, minutes=(time.time() - t0) / 60, test_idx=te.tolist(), **scores(pred, HR_B[te]))
            path.write_text(json.dumps(res, default=float))
            log(f"{name} tail, 10 pairs, subset {s}: test PSNR {np.mean(res['psnr']):.3f} | "
                f"flux {res['flux']['flux_rel_err_mean']:+.3f} | valid {best['psnr']:.3f} @ step {best['step']}")
    log("worker done")
