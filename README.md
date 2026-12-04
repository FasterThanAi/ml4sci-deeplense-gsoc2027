# ML4SCI DeepLense — GSoC evaluation tests

Solutions to the [ML4SCI DeepLense](https://ml4sci.org/) GSoC evaluation tests: **Common Test I** (multi-class
classification of strong-lensing images) and **Specific Test VI** (super-resolution of strong-lensing images).

Every notebook is fully executed, so results, figures and notes can be read on GitHub without running anything.

## Results

### Common Test I — classify lenses as no substructure / subhalo (CDM) / vortex

Data: 30,000 training images (10,000 per class) and 7,500 provided validation images, 150×150, one channel.
The provided training set is split **90:10** (27,000 train / 3,000 validation, stratified, seed 42). The validation split is
used for every choice (epoch, test-time augmentation, final model). The provided 7,500-image set is kept as a held-out
**test set** and used once at the end.

| Model (held-out test, n = 7,500) | Macro ROC AUC (OvR) | Subhalo vs rest | Vortex vs rest | No sub. vs rest | Accuracy |
|---|---|---|---|---|---|
| ResNet-18, standard stem (notebook 02) | 0.9958 | 0.9928 | 0.9985 | 0.9962 | 96.80 % |
| **ResNet-18, high-resolution stem (notebook 03, final)** | **0.9967** | **0.9945** | **0.9991** | **0.9964** | **97.32 %** |

* The standard ResNet stem shrinks the 150×150 image to 38×38 before the first residual block. The final model uses a 3×3
  stride-1 first convolution, so the first block works at 75×75 and keeps the faint subhalo signal. Errors fall from 240 to 201,
  and subhalos mistaken for "no substructure" fall from 124 to 103.
* The gain is statistically significant on the test set: McNemar exact test p = 0.0005, and the paired-bootstrap 95 % CI of the
  AUC difference is [+0.0003, +0.0013] (`src/compare_significance.py`, `report/significance_03.json`).
* Training: ImageNet-initialised ResNet-18 (RGB filters summed into one channel), random flips and 90° rotations, AdamW,
  warm-up + cosine schedule, 30 epochs, 8-view test-time augmentation.

### Specific Test VI — super-resolution (2× upscaling)

Data: VI.A has 10,000 simulated pairs, 75×75 → 150×150, split 8,100 / 900 / 1,000 (train / valid / test). VI.B has 300 real
pairs (ground-based HSC → Hubble), 64×64 → 128×128, split 243 / 27 / 30. Every choice (epoch, test-time augmentation, final
VI.B variant) is made on the validation set; the test sets are used once.

| Held-out test | Method | MSE | PSNR (dB) | SSIM |
|---|---|---|---|---|
| VI.A (n = 1,000) | bicubic | 6.94e-5 | 41.62 | 0.9747 |
| VI.A | **EDSR + 8-view TTA (final)** | **5.81e-5** | **42.39** | **0.9778** |
| VI.B (n = 30) | bicubic | 1.79e-2 | 20.25 | 0.3058 |
| VI.B | bicubic + brightness fit | 2.47e-3 | 29.11 | 0.6704 |
| VI.B | EDSR from VI.A, no fine-tuning | 2.41e-3 | 29.24 | 0.6915 |
| VI.B | EDSR trained from scratch on VI.B | 2.00e-3 | 32.35 | 0.7975 |
| VI.B | **EDSR fine-tuned from VI.A (final)** | 2.13e-3 | **32.41** | **0.7998** |

* **Model:** EDSR-style network (16 residual blocks, 64 channels, 1.37 M parameters, sub-pixel upsampler). It predicts a
  correction to bicubic upsampling, and starts out exactly equal to bicubic. L1 loss, Adam, warm-up + cosine schedule,
  random flips and 90° rotations applied to each pair.
* **VI.A:** +0.77 dB over bicubic (paired bootstrap 95 % CI [+0.76, +0.78]); better on all 1,000 test images. Notebook 04
  found signal-dependent noise in the LR images, which limits how much any model can recover.
* **VI.B:** the VI.A model alone hardly transfers (+0.14 dB over the brightness-fit baseline), because real HSC images
  differ from simulated ones in blur, noise and background. Fine-tuning on the 243 real pairs gives **+3.30 dB** over that
  baseline (95 % CI [+2.17, +4.42]).
* **VI.A pre-training made VI.B training faster but not better:** after 10 epochs the fine-tuned model is at 33.0 dB on
  validation vs 31.4 dB from scratch, but the final test difference is +0.06 dB (95 % CI [−0.06, +0.17]), within noise.
  More realistic simulated degradation is the most promising way to make transfer from simulation pay off.

Notebook 04 checks the data, finds how the VI.A LR images were made, fixes the split and scores baselines. Notebook 05
trains and evaluates the models. All Test VI training ran on the CPU because the shared GPU was busy.

## After the tests: physics checks and a sim-to-real pilot

These experiments came after the test submission. Scripts are in `src/`, results in `report/` and `runs/`. Everything ran
on the CPU, and the VI.B test set was scored once per experiment.

**Physics checks** (`src/physics_checks.py`, `report/results_06_physics_checks.json`). PSNR does not show whether the arcs
are right, so the outputs are also checked for arc flux, ring size and consistency with the input.

* On VI.B the fine-tuned EDSR loses 14 % of the arc flux and makes rings 12 % too small, although it gains 3.3 dB PSNR.
* On VI.A the arc flux is right (−0.2 %). Degrading the output again and comparing it with the input gives a reduced χ² of
  0.92 (0.995 for the true HR image), and an injected blob of peak 0.05 is found in 93 % of cases at 3.3 % false alarms.
  On VI.B the same test is blind, because a Gaussian-blur forward model does not fit HSC data.

**HSC-like degradation** (`src/measure_vib.py`, `src/pilot_params.py`, `src/pilot_degrade.py`, `src/pilot_closure.py`).
Measured on the 243 VI.B train pairs only: PSF σ about 2.75 HR px (2.0–4.0), correlated and signal-dependent noise, each
file scaled to peak 1, a bright lens galaxy, and arcs about 3× smaller than in VI.A. VI.A HR images are degraded on the fly
with parameters drawn from these per-image values, and the degraded images match the measured statistics
(`report/results_07_pilot_closure.json`, `report/figures/07_pilot_degradation_preview.png`).

**Pre-training, then fine-tuning on N real pairs** (`src/pilot_train.py`, `src/sweep_realpairs.py`,
`src/sweep_summary.py`). The VI.A model is trained for 15 epochs on degraded VI.A images (epoch chosen on VI.B validation),
then fine-tuned on N real VI.B pairs. VI.B test PSNR (n = 30) with paired-bootstrap 95 % CI:

| Real pairs | VI.A start (dB) | Realistic start (dB) | Realistic − VI.A (dB) |
|---|---|---|---|
| 0 | 29.24 | 30.74 | +1.49 [+0.05, +2.82] |
| 10 | 30.83 | 31.43 | +0.60 [+0.21, +0.97] |
| 30 | 31.90 | 32.20 | +0.29 [+0.02, +0.58] |
| 100 | 32.24 | 32.20 | −0.04 [−0.16, +0.07] |
| 242 | 32.15 | 32.05 | −0.10 [−0.37, +0.15] |

* 0 = no fine-tuning; 10 to 100 = mean over 3 random nested subsets; every fine-tuning run had 1,600 steps; 242 = all train
  pairs except the corrupt `HR_12.npy`.
* Rows 10 and 30 come from `src/adapt_fewshot.py` (validation at step 0 and every 40 steps, `report/results_09_adapt.json`).
  Rows 100 and 242 come from the first sweep, `src/sweep_realpairs.py` (validation every ~80 steps,
  `report/results_08_sweep_summary.json`, `report/figures/08_sweep_psnr_vs_n.png`). The first sweep also gave
  +0.30 at 10 pairs and +0.07 at 30 pairs: with few pairs, full fine-tuning can collapse between two validation checks,
  so the coarse schedule missed the best weights in some runs.
* Without real pairs, the realistic model gains +1.63 dB over the brightness-fit baseline (95 % CI [+0.21, +2.94]; the old
  VI.A model gains +0.14), and the arc-flux error falls from −37 % to −4.5 %. Without fine-tuning it is level with the VI.A
  model fine-tuned on 10 real pairs (30.74 vs 30.83 dB). Fine-tuned, it stays ahead at 10 and 30 pairs and reaches its best
  validation PSNR 3 to 10× sooner; at 100 and 242 pairs the difference is within noise. After fine-tuning on all real
  pairs the −14 % flux error comes back.
* Refitting brightness per image against the HST image (an oracle diagnostic, not a method) puts the no-fine-tuning model
  3.0 dB above bicubic, better on 29 of 30 images. Each VI.B file is scaled to peak 1 on its own, so VI.B PSNR partly
  scores brightness calibration.
* The realistic model looks better on validation than on test, partly because its pre-training epoch was chosen on the
  same 27 validation pairs.
* Two VI.B files are corrupt (horizontal stripes, no source): `HR_12.npy` (train) and `LR_192.npy` (test). Results on the
  29 clean test pairs agree (`report/results_07_pilot.json` has both).

**Which parameters to adapt with few real pairs** (`src/adapt_fewshot.py`, `src/adapt_summary.py`,
`report/results_09_adapt.json`, `report/figures/09_adapt_methods.png`). From the realistic start, five parameter sets
were adapted on the same subsets, 1,600 steps each. VI.B test PSNR (n = 30), mean over 3 subsets; the difference is to
full fine-tuning with paired-bootstrap 95 % CI:

| Trained (parameters) | 10 pairs | − full | 30 pairs | − full |
|---|---|---|---|---|
| nothing (0) | 30.74 | | 30.74 | |
| output scale + offset (2) | 31.26 | −0.17 [−0.87, +0.52] | 31.36 | −0.84 [−1.26, −0.37] |
| conv biases (2.4 k) | 31.61 | +0.18 [−0.09, +0.47] | 31.84 | −0.36 [−0.63, −0.10] |
| 1×1 adapters (17.5 k) | 31.39 | −0.04 [−0.50, +0.42] | 31.91 | −0.28 [−0.47, −0.11] |
| **upsampler + output conv (148 k)** | **31.78** | **+0.35 [+0.06, +0.65]** | 31.98 | −0.22 [−0.44, −0.01] |
| everything (1.37 M) | 31.43 | | **32.20** | |

* With 10 pairs, training only the upsampler and output conv beats full fine-tuning and is the steadiest across subsets
  (31.6 to 31.9 dB vs 30.9 to 31.9 dB). With 30 pairs, full fine-tuning is best. Learning rates were set once per method
  (1e-4 for the two largest sets, 1e-3 for the others), not tuned.
* Adapting brings back part of the flux bias of the real pairs: arc-flux error −4.5 % without adaptation, −4 to −12 %
  after it at 10 pairs.

**A flux term in the fine-tuning loss** (`src/adapt_flux.py`, `src/flux_summary.py`, `report/results_10_flux.json`,
`report/figures/10_flux_lambda.png`). Same start, subsets, steps and validation schedule as above, for upsampler + output
conv ("tail") and full fine-tuning, with λ · mean |F(SR) / F(HR) − 1| added to the L1 loss, where F is the arc flux in the
10 % aperture of the physics checks. λ = 0 is the run above (rerunning one of them gave 31.8176 vs 31.8171 dB). VI.B test
(n = 30), mean over 3 subsets, difference to λ = 0 with paired-bootstrap 95 % CI:

| Setting | λ | PSNR (dB) | PSNR − λ = 0 | Mean arc-flux error | Mean \|arc-flux error\| |
|---|---|---|---|---|---|
| no adaptation | | 30.74 | | −4.5 % | 21.8 % |
| tail, 10 pairs | 0 | 31.78 | | −12.4 % | 21.0 % |
| tail, 10 pairs | 0.1 | 31.13 | −0.65 [−0.97, −0.30] | −3.9 % | 20.2 % |
| full, 10 pairs | 0 | 31.43 | | −6.1 % | 21.9 % |
| full, 10 pairs | 0.1 | 30.75 | −0.68 [−1.31, −0.03] | −2.3 % | 21.3 % |
| tail, 30 pairs | 0 | 31.98 | | −11.6 % | 21.1 % |
| tail, 30 pairs | 0.1 | 31.21 | −0.77 [−1.07, −0.41] | −4.7 % | 20.1 % |
| full, 30 pairs | 0 | 32.20 | | −12.0 % | 22.8 % |
| full, 30 pairs | 0.03 | 31.17 | −1.03 [−1.62, −0.42] | −3.8 % | 21.0 % |

* The flux term removes the mean bias (back to −2 to −5 %, as without adaptation) but costs 0.4 to 1.5 dB PSNR; the drop is
  significant in 11 of 12 settings (λ = 0.03, 0.1, 0.3). The checkpoint chosen on validation PSNR is then mostly step 0 or 40.
* The per-image |arc-flux error| stays at 20 to 23 %: no setting changes it significantly. With the term the ring radius stays 10 to 13 %
  too small. Flux in 5 % and 25 % apertures and over the whole image, which the loss does not see, moves the same way.
* Refitting each output's brightness to its HST image (an oracle diagnostic) explains this. Per-image flux errors correlate
  0.92 to 1.00 with those of the model without adaptation, and after the refit every model, with or without the term, misses
  12 to 14 % of the arc flux, on 28 to 30 of 30 images (bicubic: 27 %). The error is per-image brightness scatter, which
  peak-normalised VI.B files do not let a model recover, plus a common structural deficit. The flux term only shifts the mean,
  so flux is kept as an evaluation check, not a training loss.

**Which part of the degradation matters** (`src/ablate_degrade.py`, `src/ablate_summary.py`,
`report/results_11_ablation.json`, `report/figures/11_ablation.png`). Stage 1 of the pilot rerun once per variant, each with
one of the five parts of `pilot_degrade.py` switched off (`CFG["off"]`). Random draws are the same whatever is off, so that
part is the only difference. `full_seed43` is the full degradation with another seed. Each model is scored without
fine-tuning and after tail adaptation on 10 real pairs (3 subsets, as above). VI.B test (n = 30), difference to the full
degradation (runs/pilot, runs/adapt) with paired-bootstrap 95 % CI; "refit flux" is the arc-flux error after the brightness
refit above:

| Switched off | PSNR − full, no adaptation | PSNR − full, tail 10 pairs | Refit flux − full, tail 10 pairs (points of %) |
|---|---|---|---|
| nothing (seed 43) | −0.24 [−0.31, −0.15] | +0.01 [−0.04, +0.05] | −0.3 [−0.7, +0.1] |
| PSF | −1.49 [−2.82, −0.05] | −1.50 [−1.92, −1.05] | −0.3 [−1.5, +0.8] |
| sky level | −1.83 [−3.61, +0.08] | −0.77 [−1.14, −0.40] | −3.5 [−4.9, −2.1] |
| noise | +0.62 [+0.19, +1.05] | −0.10 [−0.24, +0.04] | −0.2 [−0.9, +0.6] |
| lens light | +0.23 [−0.40, +0.83] | −0.05 [−0.25, +0.16] | −1.9 [−3.5, −0.5] |
| zoom-out | −0.30 [−0.67, +0.05] | −0.07 [−0.20, +0.06] | 0.0 [−0.5, +0.5] |

* The second seed moves the score without adaptation by 0.24 dB (both picked epoch 4), so differences of that size there
  are training noise; after tail adaptation the two seeds agree to 0.01 dB.
* Without the PSF, validation PSNR never got above the VI.A model it starts from (best 29.1 against 30.5 dB), so the epoch
  rule kept the VI.A model, and after 10 real pairs it is still 1.5 dB behind. The sky level is second (−0.8 dB after
  adaptation). Noise, lens light and zoom-out make no measurable difference after 10 real pairs.
* Without noise, PSNR before adaptation is higher, but oracle PSNR is lower (34.4 vs 35.3 dB) and the refit arc flux is
  −18 % instead of −13 %, which suggests the noise amplitude is somewhat too high.
* No part explains the common −13 % arc deficit: switching any of them off leaves it the same or makes it worse (−24 % for
  the VI.A model). One seed per variant; leave-one-out misses interactions such as sky × noise.

**PSF width sweep** (same scripts and outputs). The full degradation with every PSF sigma multiplied by s
(`CFG["psf_scale"]`; the fitted per-image VI.B sigmas still set the spread), to see whether a wider or narrower PSF changes
the arc deficit. Same draws, training and comparison as the ablation:

| PSF scale | PSNR − full, no adaptation | PSNR − full, tail 10 pairs | Refit arc flux, no adaptation / tail | Ring radius, tail |
|---|---|---|---|---|
| 0.7 | −0.70 [−1.21, −0.20] | −0.17 [−0.36, +0.00] | −12.0 % / −12.4 % | −12.5 % |
| 1.0 (full) | | | −13.4 % / −13.2 % | −12.0 % |
| 1.3 | +0.08 [−0.29, +0.47] | +0.04 [−0.07, +0.16] | −15.0 % / −13.8 % | −12.2 % |
| 1.6 | +0.01 [−0.46, +0.50] | −0.01 [−0.27, +0.23] | −18.3 % / −15.1 % | −15.7 % |
| 2.0 | −0.67 [−1.26, −0.06] | −0.13 [−0.43, +0.18] | −22.1 % / −15.8 % | −17.0 % |

* The fitted width is about right: 1.0 to 1.6 tie, 0.7 and 2.0 lose 0.7 dB before adaptation, and after 10 real pairs all
  are within 0.2 dB.
* A wider PSF makes the arc deficit and the ring radius worse; a narrower one recovers about 1 point of flux at a PSNR cost.
  So PSF width does not explain the −13 % deficit either. One seed per scale; only a Gaussian PSF.

**Where the arc deficit comes from** (`src/sim_deficit.py`, `report/results_12_sim_deficit.json`, a few minutes on CPU).
The refit arc-flux diagnostic on the 1000 held-out VI.A test simulations, clean and degraded with the pilot pipeline
(true HR known), and on VI.B with each output shifted onto its HST image (sub-pixel phase correlation). The shift and the
smoothed aperture use the test HR, so they are diagnostics:

| Setting | Pilot model | Bicubic |
|---|---|---|
| clean VI.A simulations (VI.A EDSR) | −0.2 % | −0.6 % |
| HSC-like simulations | −3.7 % | −8.8 % |
| + VI.B-level noise in the HR target | −9.1 % | −13.6 % |
| + aperture from the HR smoothed by 1 px | −3.0 % | −6.3 % |
| VI.B | −13.4 % | −27.0 % |
| VI.B, output aligned to HST | −10.8 % | −25.3 % |
| VI.B, aligned + smoothed aperture | −8.5 % | −22.8 % |

* The VI.B HSC and HST images are offset by a median of 1.0 HR px (> 0.5 px on 27 of 30 test pairs; registration failed
  on 1, left unshifted). Aligning raises PSNR by 0.81 dB for the pilot model and 0.85 dB after tail adaptation (VI.A
  model +0.21, bicubic +0.18).
* So of the −13 %: about 3–4 points come from the model (also on simulations), about 2.5 from the offset, about 2.5 from HST
  noise that the 10 %-of-peak aperture picks up, and about 5.5 only on real pairs, for bicubic too (−22.8 % vs −6.3 %).
  The last part is in the data: real arcs lose more than the degradation model makes them lose.

**Training on registered pairs** (`src/register_pairs.py`, `report/results_13_register.json`, about 1.7 h on 3 CPU
workers). Every VI.B pair is registered once from the pair alone: sub-pixel phase correlation between the bicubic-upsampled
HSC image and the HST image, with the shift applied to the HST image (input unchanged; shifts above 4 HR px count as failed,
8 of 300). The median offset is 1.1 HR px, mostly shared (mean about 0.75 px). The 12 few-shot runs above were then
repeated on registered pairs (same subsets, seeds and schedule) and compared with the raw-pair runs on the registered test
pairs (paired bootstrap, mean of 3 subsets; arc flux with the smoothed aperture):

| Setting | PSNR, raw pairs | PSNR, registered pairs | Difference [95 % CI] | Refit arc flux, raw → registered |
|---|---|---|---|---|
| full, 10 pairs | 32.30 | 32.33 | +0.03 [−0.08, +0.14] | −8.5 → −10.1 % |
| tail, 10 pairs | 32.60 | 32.36 | −0.24 [−0.62, +0.12] | −8.6 → −9.5 % |
| full, 30 pairs | 33.05 | 32.89 | −0.16 [−0.52, +0.21] | −10.1 → −10.8 % |
| tail, 30 pairs | 32.90 | 32.93 | +0.03 [−0.09, +0.15] | −9.0 → −9.2 % |

* Training on registered pairs does not help at 10 or 30 pairs, and the arc flux is slightly worse.
* Registering the test pairs is what matters: every model scores about 0.8 dB higher on registered test pairs (pilot model
  30.74 → 31.52 dB, bicubic 29.11 → 29.30), whatever it was trained on. Unregistered test pairs understate the models.
* Not run with all 243 training pairs. Registration is a rigid shift only.

To rerun (needs the notebook 05 weights in `weights/`, including `edsr_superres_b_from_scratch.pt`):

```bash
python src/physics_checks.py
python src/measure_vib.py && python src/pilot_params.py && python src/pilot_closure.py
python src/pilot_train.py                                  # about 5.5 h on 12 CPU threads
WORKER=0 NWORKERS=2 python src/sweep_realpairs.py & WORKER=1 NWORKERS=2 python src/sweep_realpairs.py; wait
python src/sweep_summary.py
WORKER=0 NWORKERS=2 python src/adapt_fewshot.py & WORKER=1 NWORKERS=2 python src/adapt_fewshot.py; wait   # about 4 h
START=old METHODS=full python src/adapt_fewshot.py      # VI.A start with the same validation schedule, about 2.5 h
python src/adapt_summary.py
for w in 0 1 2; do WORKER=$w NWORKERS=3 python src/adapt_flux.py & done; wait   # 36 runs, about 4.3 h
python src/flux_summary.py
V=no_psf,full_seed43,no_lens,no_noise,no_sky,no_zoom
for w in 0 1 2; do VARIANTS=$V WORKER=$w NWORKERS=3 python src/ablate_degrade.py & done; wait   # about 8.5 h
V=psf_x0.7,psf_x1.3,psf_x1.6,psf_x2.0
for w in 0 1 2 3; do VARIANTS=$V WORKER=$w NWORKERS=4 THREADS=9 python src/ablate_degrade.py & done; wait   # about 5 h
python src/ablate_summary.py
python src/sim_deficit.py
for w in 0 1 2; do WORKER=$w NWORKERS=3 python src/register_pairs.py & done; wait   # about 1.7 h
SUMMARY=1 python src/register_pairs.py
```

## Notebooks

| Notebook | Content |
|---|---|
| [`01_common_test_data`](notebooks/01_common_test_data.ipynb) | Data checks, class statistics, duplicate / leakage check, shortcut check, fixed 90:10 split |
| [`02_baseline_resnet18`](notebooks/02_baseline_resnet18.ipynb) | ResNet-18 baseline, ROC curves, confusion matrix |
| [`03_hires_resnet18`](notebooks/03_hires_resnet18.ipynb) | High-resolution stem, model choice on validation, comparison on test |
| [`04_superres_data_baselines`](notebooks/04_superres_data_baselines.ipynb) | Test VI data checks, how LR images were made, split, baselines |
| [`05_superres_edsr`](notebooks/05_superres_edsr.ipynb) | EDSR on VI.A, transfer to VI.B (no fine-tuning / fine-tuned / from scratch), significance tests |

Shared code is in `src/` (`deeplense_utils.py` for Test I, `deeplense_sr.py` for Test VI). Figures and JSON results are in `report/`.

## Reproduce

```bash
bash src/download_data.sh          # Common Test I (1.0 GB), VI.A (509 MB) and VI.B (21 MB) from the public test document
# unzip each archive inside its own folder under data/raw/, then run the notebooks in order
```

Tested with Python 3, PyTorch 2.14 (CUDA), torchvision 0.29, scikit-learn 1.9, scikit-image 0.26, on one NVIDIA RTX 2000 Ada
(16 GB). Trained weights of the final Test I model: `weights/resnet18_hires_best.pt`
(load with `src/deeplense_utils.make_resnet18("hires")`). Test VI weights: `weights/edsr_superres_a_best.pt` and
`weights/edsr_superres_b_finetuned.pt` (load with `src/deeplense_sr.EDSR()`).

## AI assistance

The code and notebooks were written with substantial help from an AI coding assistant (Claude, by Anthropic). I chose the tests
and the direction, ran all experiments, reviewed the code and results, and can explain every step.

## Author

Priyanshu Kumar — B.Tech CSE, IIITDM Kurnool — GitHub [@FasterThanAi](https://github.com/FasterThanAi)
