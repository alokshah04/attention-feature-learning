import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = json.load(open("sparse_adam_vs_sgd.json")); B = 20000 * 256
C = {"softmax": "#d1495b", "identity": "#00798c"}; NAME = {"softmax": "softmax transformer", "identity": "softmax-less transformer"}
OPTS = ["AdamW", "SGD + momentum 0.9"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
rng = np.random.default_rng(0)
for ax, opt in zip(axs, OPTS):
    for i, K in enumerate((3, 4)):
        for j, kind in enumerate(("softmax", "identity")):
            r = [r for r in rows if r["opt"] == opt and r["K"] == K and r["model"] == kind][0]
            x = i + (j - 0.5) * 0.36
            s = np.array([v * 256 if v else np.nan for v in r["steps"]])
            ok = np.isfinite(s); jit = rng.uniform(-0.07, 0.07, len(s))
            ax.scatter(x + jit[ok], s[ok], s=22, color=C[kind], alpha=0.55, lw=0)
            ax.scatter(x + jit[~ok], np.full((~ok).sum(), B * 1.35), s=22, facecolors="none", edgecolors=C[kind], alpha=0.8)
            if ok.any(): ax.plot([x - 0.12, x + 0.12], [np.median(s[ok])] * 2, color=C[kind], lw=2.5)
            ax.text(x, 2.6e4, f"{r['learned']}/{r['seeds']}\n" + (f"lr {r['best_lr']:.0e}" if r['learned'] else "no lr"), ha="center", va="top", fontsize=7.5, color=C[kind])
    ax.axhline(B, color="0.5", ls="--", lw=0.8); ax.text(1.55, B * 0.82, "budget", fontsize=7.5, color="0.4", ha="right")
    ax.set_yscale("log"); ax.set_ylim(1.2e4, 1.1e7); ax.set_xticks([0, 1]); ax.set_xticklabels(["k = 3", "k = 4"])
    ax.set_xlim(-0.6, 1.6); ax.set_title(opt, fontsize=11); ax.grid(axis="y", alpha=0.25, which="both", lw=0.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axs[0].set_ylabel("samples until learned")
h = [plt.Line2D([], [], marker="o", ls="", color=C[k], label=NAME[k]) for k in C] + \
    [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="0.4", label="did not learn (drawn above budget)")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("sparse_adam_vs_sgd.png", dpi=170); fig.savefig("sparse_adam_vs_sgd.pdf")
