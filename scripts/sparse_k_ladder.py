"""Sparse parity vs k for the Transformer with and without softmax, mirroring plateau_exponents.ipynb's LA / GDN protocol.

The notebook's own cells (models, build, pe_run, pe_sweep) are executed unchanged apart from the list of architectures:
  1. LR: the notebook's adaptive sweep at the reference size (n=16, k=2), 2 seeds, one LR per architecture.
  2. Grid: k = 2, 3, ... ; n = 8, 16, 32, 64 ; SEEDS seeds at that LR, 20k steps, learned = parity coefficient >= 0.5,
     larger n skipped for a seed after a failure (as in the notebook).
  3. Once nothing learns at some k, larger k are not run for that architecture.
Optimizer from GDN_OPT / GDN_MOMENTUM (as in the notebook). Runs are cached as .npz next to the LA / GDN runs.
"""
import json, os, sys
NB = "/orcd/home/002/alokshah/gdn-staircase/plateau_exponents.ipynb"
cells = json.load(open(NB))["cells"]
src = {i: "".join(cells[i]["source"]) for i in (2, 4, 6, 8, 10, 12, 14)}
src[2] = src[2].replace("!pip -q install einops", "pass")
old_archs = 'PE_ARCHS = {"Linear attention": "linattn", "Gated DeltaNet": "gdn", "Gated DeltaNet [−1,1]": "gdn_neg"}'
old_ref = 'PE_SWEEP_REF = {"full": (8, None), "sparse": (16, 2)}'
assert old_archs in src[14] and old_ref in src[14]
src[14] = (src[14].replace(old_archs, 'PE_ARCHS = {"Transformer": "transformer", "Transformer · no softmax": "tf_nosm"}')
                  .replace(old_ref, 'PE_SWEEP_REF = {"sparse": (16, 2)}'))
G = {"__name__": "__main__"}
for i in sorted(src):
    exec(compile(src[i], f"cell{i}", "exec"), G)          # cell 14 ends by running the LR sweep
np, pe_run, pe_T, PE_ARCHS, PE_LR, PE_MAX = (G[a] for a in ("np", "pe_run", "pe_T", "PE_ARCHS", "PE_LR", "PE_MAX"))

KS = [int(x) for x in os.environ.get("LADDER_KS", "2+3+4+5+6").split("+")]
NS = [8, 16, 32, 64]
SEEDS = list(range(int(os.environ.get("LADDER_SEEDS", "5"))))
out = {"opt": G["OPT"], "momentum": G["MOMENTUM"], "lr": {lab: PE_LR[(lab, "sparse")] for lab in PE_ARCHS}, "T": {}}
for lab in PE_ARCHS:
    for k in KS:
        any_learned = False
        for s in SEEDS:
            failed = False
            for n in NS:
                if failed:
                    out["T"].setdefault(f"{lab}|k{k}|n{n}", []).append("skipped"); continue
                H, note = pe_run(lab, n, k, s)
                t = pe_T(H); failed = not np.isfinite(t); any_learned |= not failed
                state = "diverged" if not np.isfinite(H["test_mse"][-1]) else ""
                out["T"].setdefault(f"{lab}|k{k}|n{n}", []).append(float(t) if np.isfinite(t) else (state or "failed"))
                print(f"seed {s} {lab:>26s} k={k} n={n:2d}: learned at {t:>7}  final MSE {H['test_mse'][-1]:.4f} {state} ({note})", flush=True)
        if not any_learned:
            print(f"--- {lab}: nothing learned at k={k}; larger k not run", flush=True); break

print(f"\noptimizer {out['opt']} momentum {out['momentum']} | LR {out['lr']} | seeds learned / median step over learned (budget {PE_MAX})")
print(f"{'':>26s}  k | " + " | ".join(f"n={n:<10d}" for n in NS))
for lab in PE_ARCHS:
    for k in KS:
        if f"{lab}|k{k}|n{NS[0]}" not in out["T"]: break
        cells_ = []
        for n in NS:
            v = out["T"][f"{lab}|k{k}|n{n}"]; ok = [x for x in v if isinstance(x, float)]
            cells_.append(f"{len(ok)}/{len(v)} {np.median(ok) if ok else float('nan'):7.0f}")
        print(f"{lab:>26s}  {k} | " + " | ".join(f"{c:12s}" for c in cells_))
fn = os.path.join(G["PE_DIR"], f"sparse_k_ladder{G['OPT_TAG']}.json")
json.dump(out, open(fn, "w"), indent=1); print("saved", fn)
