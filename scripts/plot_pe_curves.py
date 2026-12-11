"""Plot loss curves (test MSE and parity coefficient vs step) from cached plateau_exponents runs.
Safe to run while the job is going: it only reads the finished .npz files."""
import glob, os, re, sys
from collections import defaultdict
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = os.environ.get("GDN_SAVE_ROOT", "/orcd/pool/007/alokshah/gdn-staircase/runs")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/orcd/pool/007/alokshah/gdn-staircase/plots"
pat = re.compile(r"pe_([a-z_]+?)(?:_beta([\d.]+))?_(full|k\d+)_n(\d+)_.*seed(\d+)\.npz")
groups = defaultdict(list)                 # (arch, beta, task) -> [(n, seed, H)]
for f in glob.glob(os.path.join(R, "plateau_exponents", "pe_*.npz")):
    m = pat.search(os.path.basename(f))
    if not m: continue
    arch, beta, task, n, seed = m.groups()
    z = np.load(f); groups[(arch, beta, task)].append((int(n), int(seed), {k: z[k] for k in z.files}))

for (arch, beta, task), runs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
    ns = sorted({n for n, _, _ in runs}); cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for n, seed, H in sorted(runs, key=lambda r: (r[0], r[1])):
        c = cmap(ns.index(n) / max(1, len(ns) - 1)); st = np.maximum(H["step"], 1)
        lab = f"n={n}" if seed == min(s for nn, s, _ in runs if nn == n) else None
        axes[0].plot(st, H["test_mse"], color=c, lw=1, alpha=0.85, label=lab)
        axes[1].plot(st, H["coef"], color=c, lw=1, alpha=0.85)
    axes[0].set(xscale="log", yscale="log", xlabel="step", ylabel="test MSE")
    axes[1].set(xscale="log", xlabel="step", ylabel="parity coefficient E[p·f]"); axes[1].axhline(0.5, color="0.5", ls=":")
    axes[0].legend(fontsize=8)
    title = f"{arch}{'' if beta is None else f' β̄={beta}'} · {task} parity  ({len(runs)} runs, seeds overlaid)"
    fig.suptitle(title); fig.tight_layout()
    fn = os.path.join(OUT, f"curves_{arch}{'' if beta is None else '_beta' + beta}_{task}.png")
    fig.savefig(fn, dpi=130); plt.close(fig); print(fn)
