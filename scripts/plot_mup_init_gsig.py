import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open(sys.argv[1])); out = sys.argv[2]
NS = [4, 6, 8, 10, 12]; WS = [1, 2, 4]
C = {"softmax": "#d1495b", "identity": "#00798c"}; A = {1: 0.35, 2: 0.65, 4: 1.0}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
panels = [("gsig_par", r"gradient signal toward parity  $\|\nabla_\theta\,\mathbb{E}[y f]\|^2$"),
          ("snr", "signal / minibatch noise (batch 256)"),
          ("ratio", "softmax / identity  (gradient signal)")]
def get(p, w, k, n, key):
    L = R.get(f"{p}|w{w}|{k}|{n}")
    if L is None: return None
    v = [a["gsig_par"] / a["gnoise"] if key == "snr" else a[key] for a in L]
    return np.median(v), np.percentile(v, 25), np.percentile(v, 75)
for w in WS:
    for k in C:
        for i, key in enumerate(["gsig_par", "snr"]):
            pts = [(n, get("mup", w, k, n, key)) for n in NS]; pts = [(n, s) for n, s in pts if s]
            if not pts: continue
            x = [n for n, _ in pts]; m, lo, hi = map(np.array, zip(*[s for _, s in pts]))
            ax[i].plot(x, m, "o-", color=C[k], alpha=A[w], label=f"{k}, width x{w}")
            ax[i].fill_between(x, lo, hi, color=C[k], alpha=0.12 * A[w], lw=0)
    for p, ls in [("mup", "o-"), ("sp", "s--")]:
        if p == "sp" and w == 1: continue
        pts = [(n, get(p, w, "softmax", n, "gsig_par"), get(p, w, "identity", n, "gsig_par")) for n in NS]
        pts = [(n, a[0] / b[0]) for n, a, b in pts if a and b]
        if pts: ax[2].plot(*zip(*pts), ls, color="k", alpha=A[w], label=f"{p}, width x{w}")
for i, (_, t) in enumerate(panels):
    ax[i].set_yscale("log"); ax[i].set_xlabel("n (input bits)"); ax[i].set_title(t, fontsize=10); ax[i].set_xticks(NS)
    ax[i].legend(fontsize=7.5, frameon=False); ax[i].grid(alpha=0.25, which="both", lw=0.5)
fig.suptitle("Full parity at init under muP: softmax vs no softmax (identity), with MLPs; median and IQR over 5 seeds", fontsize=11)
fig.tight_layout(); fig.savefig(out, dpi=150); print("saved", out)
