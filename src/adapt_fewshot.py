"""Few-parameter adaptation with few real pairs (CPU).
Question: with 10 or 30 real VI.B pairs, does adapting only a few parameters of the realistic pre-trained EDSR keep its
structure (which full fine-tuning damaged in the sweep) while still fixing what the real pairs can fix?

Start point: runs/pilot/edsr_realistic_pretrained.pt. Methods (trainable parameters):
  affine   output scale and offset, y = a * f(x) + b            (2)
  bias     every conv bias, BitFit-style                          (~2.4 k)
  adapter  zero-initialised 1x1 bottleneck (64 -> 8 -> 64) after each residual block (~17.5 k)
  tail     upsampler + output conv                                (~148 k)
  full     everything                                             (1.37 M)
Same pairs as runs/sweep (3 random nested subsets per N), same budget: 1,600 Adam steps, batch 16, warm-up 80 steps then
cosine. Learning rate 1e-4 for full and tail (as in the sweep), 1e-3 for the small parameter sets. Validation PSNR on the
27 VI.B validation pairs every 40 steps AND at step 0, so "do not adapt" can win. Each run writes runs/adapt/<run>.json;
finished runs are skipped. Split work with WORKER / NWORKERS.
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("~/gsoc/eval-tests/ml4sci-deeplense").expanduser()
sys.path.insert(0, str(ROOT / "src"))
import deeplense_sr as S  # noqa: E402
import physics_checks as P  # noqa: E402
from sweep_realpairs import affine_psnr  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / ("runs/adapt_smoke" if SMOKE else "runs/adapt")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
STEPS = 40 if SMOKE else 1600
EVAL = 20 if SMOKE else 40
WARM = 10 if SMOKE else 80
NS = [10, 30]
SUBSETS = 3
METHODS = ["affine", "bias", "adapter", "tail", "full"]
LR = {"affine": 1e-3, "bias": 1e-3, "adapter": 1e-3, "tail": 1e-4, "full": 1e-4}
STARTS = {"realistic": ROOT / "runs/pilot/edsr_realistic_pretrained.pt", "old": ROOT / "weights/edsr_superres_a_best.pt"}
START = os.environ.get("START", "realistic")  # START=old METHODS=full: the VI.A start with the same checkpoints
INIT = STARTS[START]
METHODS = os.environ.get("METHODS", ",".join(METHODS)).split(",")
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


class Adapter(nn.Module):
    """Residual block followed by a zero-initialised 1x1 bottleneck, so it starts as the identity."""

    def __init__(self, block, c=64, r=8):
        super().__init__()
        self.block = block
        self.down, self.upc = nn.Conv2d(c, r, 1), nn.Conv2d(r, c, 1)
        nn.init.zeros_(self.upc.weight)
        nn.init.zeros_(self.upc.bias)

    def forward(self, x):
        x = self.block(x)
        return x + self.upc(F.relu(self.down(x)))


class Adapted(nn.Module):
    def __init__(self, base, method):
        super().__init__()
        self.m, self.method = base, method
        self.a = nn.Parameter(torch.ones(1))
        self.b = nn.Parameter(torch.zeros(1))
        if method == "adapter":
            blocks = list(base.body.children())
            base.body = nn.Sequential(*[Adapter(b) for b in blocks[:-1]], blocks[-1])
        for p in self.parameters():
            p.requires_grad = False
        train = {"affine": [self.a, self.b],
                 "bias": [p for n, p in base.named_parameters() if n.endswith("bias")],
                 "adapter": [p for n, p in base.named_parameters() if ".down." in n or ".upc." in n],
                 "tail": list(base.up.parameters()) + list(base.out.parameters()),
                 "full": list(base.parameters())}[method]
        for p in train:
            p.requires_grad = True
        self.trainable = train

    def forward(self, x):
        m = self.m
        if self.method in ("affine", "tail"):   # frozen front part: no graph needed
            with torch.no_grad():
                f = m.head(x)
                f = f + m.body(f)
                if self.method == "affine":
                    y = S.upsample(x) + m.out(m.up(f))
            if self.method == "tail":
                y = S.upsample(x) + m.out(m.up(f))
        else:
            y = m(x)
        return self.a * y + self.b


def load_base():
    m = S.EDSR()
    m.load_state_dict(torch.load(INIT, map_location="cpu", weights_only=False)["state_dict"])
    return m


def vpsnr(model, LRm, HR, idx):
    return float(S.metrics(S.predict_sr(model, LRm, idx, torch.device("cpu")), HR[idx]).psnr.mean())


def run(method, idx, LRm, HR, va, seed):
    torch.manual_seed(seed)
    model = Adapted(load_base(), method)
    n_train = sum(p.numel() for p in model.trainable)
    opt = torch.optim.Adam(model.trainable, lr=LR[method], betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / WARM if s < WARM else 0.5 * (1 + np.cos(np.pi * min(1.0, (s - WARM) / (STEPS - WARM)))))
    gen = torch.Generator().manual_seed(seed)
    bs = min(16, len(idx))
    hist = [(0, vpsnr(model, LRm, HR, va))]
    best = {"psnr": hist[0][1], "step": 0, "state": copy.deepcopy(model.state_dict())}
    order, pos = idx[torch.randperm(len(idx), generator=gen).numpy()], 0
    for step in range(1, STEPS + 1):
        model.train()
        if pos + bs > len(order):
            order, pos = idx[torch.randperm(len(idx), generator=gen).numpy()], 0
        b = order[pos:pos + bs]
        pos += bs
        lr_b, hr_b = S.augment_pair(torch.from_numpy(LRm[b])[:, None], torch.from_numpy(HR[b])[:, None])
        loss = F.l1_loss(model(lr_b), hr_b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % EVAL == 0:
            v = vpsnr(model, LRm, HR, va)
            hist.append((step, v))
            if v > best["psnr"]:
                best = {"psnr": v, "step": step, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    return model, best, hist, n_train


def jobs():
    return [(n, s, m) for n in NS for s in range(SUBSETS) for m in METHODS]


if __name__ == "__main__":
    LR_B, HR_B, _ = S.load_pairs("b")
    fit = json.loads((ROOT / "report/results_04_baselines.json").read_text())["vib_brightness_fit"]
    LRm = (fit["a"] * LR_B + fit["b"]).astype(np.float32)
    sp = S.load_split("b")
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    tr_clean = tr[tr != 11]  # HR_12.npy is corrupt
    w, nw = int(os.environ.get("WORKER", "0")), int(os.environ.get("NWORKERS", "1"))
    todo = jobs()[w::nw] if not SMOKE else [(10, 0, m) for m in METHODS]
    for n, s, method in todo:
        name = f"n{n:03d}_s{s}_{method}" + ("" if START == "realistic" else f"_{START}start")
        if (OUT / f"{name}.json").exists():
            log("skip", name)
            continue
        idx = np.random.default_rng(1000 + s).permutation(tr_clean)[:n]  # same subsets as sweep_realpairs.py
        t0 = time.time()
        model, best, hist, n_train = run(method, idx, LRm, HR_B, va, 42 + s)
        pred = S.predict_sr(model, LRm, te, torch.device("cpu"))
        m = S.metrics(pred, HR_B[te])
        res = dict(n=n, subset=s, method=method, start=START, lr=LR[method], trainable_params=n_train, best_step=best["step"],
                   valid_psnr=best["psnr"], valid_history=hist, minutes=(time.time() - t0) / 60,
                   affine_ab=[model.a.item(), model.b.item()], test_idx=te.tolist(), psnr=m.psnr.tolist(),
                   ssim=m.ssim.tolist(), psnr_affine=affine_psnr(pred, HR_B[te]).tolist(),
                   flux=P.flux_report(pred, HR_B[te]))
        np.save(OUT / f"{name}_pred.npy", pred.astype(np.float16))
        (OUT / f"{name}.json").write_text(json.dumps(res, default=float))
        log(f"{name}: {n_train} params | test PSNR {m.psnr.mean():.3f} | oracle {np.mean(res['psnr_affine']):.3f} | "
            f"valid {best['psnr']:.3f} @ step {best['step']} | {res['minutes']:.1f} min")
    log("worker done")
