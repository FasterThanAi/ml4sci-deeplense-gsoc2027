"""Summarise runs/sweep: realistic vs old start point as a function of the number of real VI.B train pairs.
N = 0 comes from the pilot's no-fine-tuning predictions (runs/pilot/test_preds_b.npz).
Per N, per-image PSNR is averaged over the random subsets, then realistic - old is bootstrapped over the test images."""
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
import sweep_realpairs as W  # noqa: E402

R = [json.loads(p.read_text()) for p in sorted((ROOT / "runs/sweep").glob("n*_s*_*.json"))]
te = np.array(R[0]["test_idx"])
clean = te != 191
_, HR, _ = S.load_pairs("b")

# N = 0 (no fine-tuning)
d = np.load(ROOT / "runs/pilot/test_preds_b.npz")
zero = {}
for init, key in [("old", "old_VI.A_no_fine-tuning"), ("realistic", "realistic_no_fine-tuning")]:
    p = d[key].astype(np.float32)
    zero[init] = dict(psnr=S.metrics(p, HR[te]).psnr.values, psnr_affine=W.affine_psnr(p, HR[te]),
                      flux=P.flux_report(p, HR[te])["flux_rel_err_mean"])

table, out = [], {}
for n in [0] + W.NS:
    row = {}
    for metric in ("psnr", "psnr_affine"):
        per = {}
        for init in W.INITS:
            if n == 0:
                per[init] = zero[init][metric]
            else:
                per[init] = np.mean([r[metric] for r in R if r["n"] == n and r["init"] == init], axis=0)
        for sub, sel in [("all_30", np.ones(len(te), bool)), ("clean_29", clean)]:
            diff = S.bootstrap_diff(per["realistic"][sel], per["old"][sel])
            row[f"{metric}_{sub}"] = dict(old=float(per["old"][sel].mean()), realistic=float(per["realistic"][sel].mean()),
                                          diff=float(diff[0]), ci=[float(diff[1]), float(diff[2])])
    for init in W.INITS:
        if n == 0:
            row[f"flux_{init}"] = float(zero[init]["flux"])
        else:
            rr = [r for r in R if r["n"] == n and r["init"] == init]
            row[f"flux_{init}"] = float(np.mean([r["flux"]["flux_rel_err_mean"] for r in rr]))
            row[f"runs_{init}"] = len(rr)
    if n > 0:  # realistic - old for each subset separately (all 30)
        by = {(r["subset"], r["init"]): np.mean(r["psnr"]) for r in R if r["n"] == n}
        row["subset_diffs"] = [round(float(by[(s, "realistic")] - by[(s, "old")]), 3)
                               for s in sorted({s for s, _ in by}) if (s, "old") in by and (s, "realistic") in by]
    out[n] = row
    a = row["psnr_all_30"]
    f = row["psnr_affine_all_30"]
    print(f"N={n:3d} | old {a['old']:.3f} realistic {a['realistic']:.3f} diff {a['diff']:+.3f} [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}]"
          f" | affine diff {f['diff']:+.3f} [{f['ci'][0]:+.3f}, {f['ci'][1]:+.3f}] | flux old {row['flux_old']:+.3f} "
          f"realistic {row['flux_realistic']:+.3f} | per-subset {row.get('subset_diffs')}")
    c = row["psnr_clean_29"]
    print(f"        clean_29: old {c['old']:.3f} realistic {c['realistic']:.3f} diff {c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]")

(ROOT / "runs/sweep/sweep_summary.json").write_text(json.dumps(out, indent=1))

ns = [0] + W.NS
x = np.array([5] + W.NS)  # N = 0 drawn at x = 5 on the log axis
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (metric, title) in enumerate([("psnr_all_30", "VI.B test PSNR"), ("psnr_affine_all_30", "PSNR, per-image brightness oracle")]):
    for init, c in [("old", "tab:gray"), ("realistic", "tab:blue")]:
        ax[k].plot(x, [out[n][metric][init] for n in ns], "o-", color=c, label=f"{init} start point")
    ax[k].set_xscale("log")
    ax[k].set_xticks(x)
    ax[k].set_xticklabels(["0"] + [str(n) for n in W.NS])
    ax[k].set_xlabel("real VI.B train pairs used for fine-tuning")
    ax[k].set_ylabel("PSNR (dB)")
    ax[k].set_title(title)
    ax[k].grid(alpha=0.3)
    ax[k].legend()
fig.tight_layout()
fig.savefig(ROOT / "runs/sweep/sweep_psnr_vs_n.png", dpi=120)
print("figure written")
