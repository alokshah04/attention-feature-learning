"""Sparse parity, K of 32 tokens: softmax vs softmax-less transformer under AdamW, SGD+momentum 0.9, plain SGD.
Same code, task, seeds (0-5), criterion (accuracy >= 0.9 on 8192 held-out inputs), 20k steps x 256.
Best LR per cell = most seeds learned, ties broken by lower median steps over learned seeds."""
import json, os, glob, re, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "/orcd/pool/007/alokshah/gdn-staircase/runs/softmax_mechanism"
OPTS = {"AdamW": "", "SGD + momentum 0.9": "_sgd_m0.9", "plain SGD": "_sgd_m0"}
R = {}
for f in glob.glob(os.path.join(D, "sparse_*_D32_*.json")):
    m = re.match(r"sparse_(\w+?)_K(\d)_D32_lr([\d.e-]+)_max20000_seed(\d)(.*)\.json", os.path.basename(f))
    kind, K, lr, seed, tag = m[1], int(m[2]), float(m[3]), int(m[4]), m[5]
    opt = [o for o, t in OPTS.items() if t == tag][0]
    R.setdefault((opt, kind, K, lr), {})[seed] = json.load(open(f))["learn"]
rows = []
for opt in OPTS:
    for K in (3, 4):
        for kind in ("softmax", "identity"):
            cells = {lr: np.array([v[s] for s in sorted(v)], float) for (o, k_, K_, lr), v in R.items() if (o, k_, K_) == (opt, kind, K)}
            def score(lr):
                t = cells[lr]; ok = np.isfinite(t)
                return (-ok.sum(), np.median(t[ok]) if ok.any() else np.inf, lr)
            best = min(cells, key=score); t = cells[best]; ok = np.isfinite(t)
            per_lr = {lr: int(np.isfinite(cells[lr]).sum()) for lr in sorted(cells)}
            rows.append(dict(opt=opt, K=K, model=kind, best_lr=best, learned=int(ok.sum()), seeds=len(t),
                             median_steps=float(np.median(t[ok])) if ok.any() else None,
                             steps=[None if not np.isfinite(x) else float(x) for x in t], learned_per_lr=per_lr))
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sparse_adam_vs_sgd.json"), "w"), indent=1)
name = {"softmax": "softmax", "identity": "softmax-less"}
print(f"{'optimizer':20s} {'K':>2s} {'model':13s} {'best lr':>8s} {'learned':>8s} {'median samples':>15s}   learned per lr")
for r in rows:
    ms = f"{r['median_steps'] * 256 / 1e3:,.0f}k" if r["median_steps"] else "—"
    print(f"{r['opt']:20s} {r['K']:2d} {name[r['model']]:13s} {r['best_lr']:8.0e} {r['learned']:>3d} of {r['seeds']} {ms:>14s}   "
          + " ".join(f"{lr:.0e}:{n}" for lr, n in r["learned_per_lr"].items()))
