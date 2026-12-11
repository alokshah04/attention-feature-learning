import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Softmax vs no softmax: follow-up runs (SGD sparse parity, k-ladder, μP)

Everything run after `softmax_mechanism`, in one place. This notebook only **loads cached results** from
`softmax_diagnostics/results/` next to it; it trains nothing.

| section | experiment | optimizer |
|---|---|---|
| 1 | **k-ladder**: sparse parity, k = 2…6, n = 8…64, Transformer with / without softmax, same protocol as the LA / GDN plateau runs | SGD, plain and momentum 0.9 |
| 2 | Sparse parity, K of 32 tokens, every seed at every learning rate | AdamW, SGD plain, SGD momentum 0.9 |
| 3 | Full parity at 4× width under μP and under the inherited standard parametrization | AdamW |

Conventions: "softmax" is the standard Transformer, "no softmax" uses the raw scores $QK^\top/\sqrt{d_h}$ as attention weights.
Model: dim 128, depth 4, 4 heads, MLP 256, batch 256, fresh samples every step, budget 20,000 steps, MSE loss.
""")
code(r"""
import json, os, glob, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

RES = os.environ.get("GDN_RESULTS", os.path.join(os.path.dirname(os.path.abspath("__file__")), "softmax_diagnostics", "results"))
if not os.path.isdir(RES):
    RES = "/orcd/home/002/alokshah/gdn-staircase/executed/softmax_diagnostics/results"
BUDGET = 20000
COL = {"Transformer": "#257de0", "Transformer · no softmax": "#f47230", "Linear attention": "#00b894",
       "Gated DeltaNet": "#6a4ce2", "Gated DeltaNet [−1,1]": "#f2a600"}
NAME = {"Transformer": "Transformer (softmax)", "Transformer · no softmax": "Transformer, no softmax"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9.5, "legend.frameon": False})

def cell(v):
    # "learned/total · median steps over learned" for a list of per-seed results (float = learn step)
    ok = [x for x in v if isinstance(x, (int, float)) and np.isfinite(x)]
    return f"{len(ok)}/{len(v)}" + (f" · {np.median(ok):,.0f}" if ok else "")
print("results from", RES, "|", len(os.listdir(RES)), "files")
""")

md(r"""
## 1. k-ladder: how far in k does each model get under SGD?

Protocol, taken from `plateau_exponents.ipynb` (its own code is executed, only the list of architectures changes):

- **Learning rate:** one per model, chosen by the notebook's adaptive sweep at the reference size n = 16, k = 2 (2 seeds), then held fixed.
- **Grid:** k evenly spaced relevant bits among n tokens; n = 8, 16, 32, 64; **5 seeds** for the Transformers (the LA / GDN runs have 3).
- **Learned** = parity coefficient $E[f\,\hat f] \ge 0.5$ within 20,000 steps.
- **Skipping:** after a seed fails at some n, larger n are not run for that seed and count as not learned. Once nothing learns at some k, larger k are not run.

Cells read `learned/total · median steps over the seeds that learned`.
""")
code(r"""
NS, KS = [8, 16, 32, 64], [2, 3, 4, 5, 6]
LAD = {m: json.load(open(os.path.join(RES, f"sparse_k_ladder_sgdm{m}.json"))) for m in ("0", "0.9")}
LAG = json.load(open(os.path.join(RES, "la_gdn_sparse_sgd.json")))
OPTNAME = {"0": "plain SGD (momentum 0)", "0.9": "SGD + momentum 0.9"}

def ladder(m, lab, k, n):
    if lab in LAD[m]["lr"]:
        return LAD[m]["T"].get(f"{lab}|k{k}|n{n}")
    return LAG.get(f"{m}|{lab}|k{k}|n{n}")

for m in ("0.9", "0"):
    lrs = {**{NAME[a]: f"{v:g}" for a, v in LAD[m]["lr"].items()}, **LAG[f"{m}|lr"]}
    print(f"\n{OPTNAME[m]}   learning rates: {lrs}")
    rows = {}
    for lab in COL:
        for k in KS:
            vals = [ladder(m, lab, k, n) for n in NS]
            if vals[0] is None: continue
            rows[(NAME.get(lab, lab), f"k={k}")] = [cell(v) if v else "not run" for v in vals]
    display(pd.DataFrame(rows, index=[f"n={n}" for n in NS]).T)
""")
md(r"""
### Steps to learn against k

One panel per sequence length and optimizer. A filled marker means every seed learned; a hollow marker means only some did
(median over those). A model's line ends at the last k where at least one seed learned. LA and GDN were only run at k = 2 and 3.
""")
code(r"""
fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharey=True, sharex=True)
for r, m in enumerate(("0.9", "0")):
    for c, n in enumerate([8, 16, 32]):
        a = axes[r, c]
        for lab, col in COL.items():
            xs, ys, full = [], [], []
            for k in KS:
                v = ladder(m, lab, k, n)
                ok = [x for x in (v or []) if isinstance(x, (int, float))]
                if not ok: continue
                xs.append(k); ys.append(np.median(ok)); full.append(len(ok) == len(v))
            if not xs: continue
            a.plot(xs, ys, "-", color=col, lw=2, label=NAME.get(lab, lab), zorder=2)
            for x, y, f in zip(xs, ys, full):
                a.plot(x, y, "o", ms=7, color=col, mfc=col if f else "white", mew=1.8, zorder=3)
        a.axhline(BUDGET, color="#999999", ls="--", lw=0.8); a.set_yscale("log"); a.set_xticks(KS)
        a.set_title(f"n = {n} tokens · {OPTNAME[m]}", fontsize=9.5)
        if r == 1: a.set_xlabel("k (relevant bits)")
        if c == 0: a.set_ylabel("steps to learn (median)")
axes[0, 2].text(6.05, BUDGET * 1.08, "budget", ha="right", va="bottom", fontsize=8, color="#777777")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.suptitle("Sparse parity under SGD: steps to learn against k", x=0.02, ha="left", fontsize=11.5, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.96)); plt.show()
""")
md(r"""
**Reading.**

- **Largest k learned at n = 8:** softmax reaches k = 3 with plain SGD and k = 4 (2 of 5 seeds) with momentum. No softmax reaches k = 6 under both, which is the top of the grid and not a failure point.
- **The gap grows with k at small n.** At n = 8 with plain SGD softmax needs about 9× more steps at k = 2 and about 37× at k = 3, then fails at k = 4.
- **Sequence length limits the Transformers more than LA / GDN.** No Transformer learns k ≥ 3 at n = 32 in either setting, while LA and GDN still learn k = 3 there on most seeds. At n = 64, LA and GDN learn k = 2 on every seed; softmax never does, and no softmax only with plain SGD (4 of 5).
- **At n = 8 and 16, no softmax tracks LA / GDN** at k = 2 and 3 (same order of magnitude in steps), while softmax is 5–40× slower.
- **Caveat.** The learning rate is tuned once at k = 2, n = 16 and held fixed, as for LA / GDN. Failures at large n or k may partly be a learning rate that does not transfer.
""")

md(r"""
## 2. Sparse parity, K of 32 tokens: every seed at every learning rate

The `softmax_mechanism` protocol: K = 3 or 4 evenly spaced relevant bits among 32 tokens, 6 seeds at each learning rate,
learned = test accuracy ≥ 0.9. No learning-rate selection, so the tables show the whole usable range of each model.
Cells read `learned/6 · median steps over learned`; **div** marks a learning rate where every seed diverged.
""")
code(r"""
def sparse_table(suffix, lrs):
    rows = {}
    for K in (3, 4):
        for kind, lab in (("softmax", "softmax"), ("identity", "no softmax")):
            r = []
            for lr in lrs:
                T, div = [], 0
                for s in range(6):
                    fn = os.path.join(RES, f"sparse_{kind}_K{K}_D32_lr{lr:.3g}_max20000_seed{s}{suffix}.json")
                    H = json.load(open(fn)); T.append(H["learn"])
                    div += (not np.isfinite(H["learn"])) and (not H["step"] or H["step"][-1] < BUDGET)
                r.append("div" if div == 6 else cell(T) + (f" ({div} div)" if div else ""))
            rows[(f"K={K}", lab)] = r
    return pd.DataFrame(rows, index=[f"lr {lr:g}" for lr in lrs]).T

for title, suffix, lrs in [("AdamW", "", [1e-4, 3e-4, 1e-3, 3e-3]),
                           ("SGD + momentum 0.9", "_sgd_m0.9", [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]),
                           ("plain SGD (momentum 0)", "_sgd_m0", [3e-3, 1e-2, 3e-2, 1e-1, 3e-1])]:
    print("\n" + title); display(sparse_table(suffix, lrs))
""")
md(r"""
**Reading.**

- **AdamW:** best against best there is no gap at K = 3 (softmax about 500 steps at lr 3e-3, no softmax about 450 at lr 1e-4). At a matched learning rate of 1e-4 softmax is about 30× slower. Softmax makes up the difference with a 30× larger learning rate.
- **SGD + momentum:** softmax never learns (0 of 60 runs) although it trains stably at chance from 3e-4 to 1e-2; no softmax learns K = 3 in 5 of 6 seeds and K = 4 in 2 of 6. Both diverge at the same learning rate, so softmax cannot compensate with a larger step.
- **Plain SGD:** uninformative on this grid: 1 success in 120 runs. Section 1 shows plain SGD does learn at smaller n with a tuned learning rate.
- **Caveat.** The best no-softmax learning rate is the lowest tried under both AdamW and SGD + momentum, so its optimum may be lower.
""")

md(r"""
## 3. μP: does the full-parity gap survive a different parametrization?

The original runs use PyTorch defaults (standard parametrization, one AdamW learning rate). μP only fixes how constants scale
with width, so at the base width it is the same model. The test: widen the model 4× (dim 512, head dim 128, MLP 1024) under
μP and under the standard parametrization, and repeat the 10-seed full-parity comparison.

μP here, scaled from the base model: attention scores $\propto 1/d_h$ instead of $1/\sqrt{d_h}$; readout init std $\propto 1/\text{fan-in}$;
AdamW learning rate divided by the width factor for hidden matrices and the readout, unchanged for embeddings, biases and LayerNorm.

Cells read `learned/10 · median steps over learned`, learned = accuracy ≥ 0.9 on the whole cube.
""")
code(r"""
def full_table(ptag):
    rows = {}
    for kind, lab in (("softmax", "softmax"), ("identity", "no softmax")):
        for lr in (3e-4, 1e-3, 3e-3):
            r = []
            for n in (8, 10):
                T = [json.load(open(os.path.join(RES, f"run_{kind}_mlp1_n{n}_lr{lr:.3g}_max20000_seed{s}{ptag}.json")))["learn"] for s in range(10)]
                r.append(cell(T))
            rows[(lab, f"lr {lr:g}")] = r
    return pd.DataFrame(rows, index=["n=8", "n=10"]).T

for title, ptag in [("base width (dim 128), standard parametrization", ""), ("4× width, standard parametrization", "_w4sp"), ("4× width, μP", "_w4mup")]:
    print("\n" + title); display(full_table(ptag))
""")
md(r"""
**Reading.**

- **n = 10:** softmax learns in 0 of 30 runs in all three settings. No softmax at its best learning rate learns in 7/10 (base), 7/10 (4× standard) and 8/10 (4× μP).
- **n = 8:** under μP softmax stays slow and unreliable (at most 4/10, about 16k steps) against 10/10 in about 1,600 steps without softmax. Under the standard parametrization, 4× width helps softmax a lot (10/10, median 2,525 steps, against 6/10 and 12–17k at base width).
- **Caveat.** Softmax's best learning rate is the lowest tried in both 4×-width settings.

## Summary

| question | answer from these runs |
|---|---|
| Does the full-parity gap depend on the parametrization? | No: softmax is 0/30 at n = 10 under standard and μP at 4× width. |
| Is softmax worse on sparse parity? | With AdamW only at matched learning rate; with SGD yes, and more so as k grows. |
| How far in k under SGD (n = 8)? | Softmax k = 3–4; no softmax at least k = 6. |
| What limits the Transformers? | Sequence length: nothing beyond k = 2 at n = 32 at the fixed learning rate, where LA / GDN still learn k = 3. |
""")
nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "softmax_followups.ipynb")
