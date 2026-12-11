"""Gradient signal toward parity at init, softmax vs identity, under muP (and SP for reference) at widths 1,2,4.
Reuses build/analyze from softmax_mechanism.py (definitions only, lines before the P5 section)."""
import os, json, sys
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "softmax_mechanism.py")
src = open(SRC).read().split("# ===================================================== P5")[0]
OUTF = "/orcd/pool/007/alokshah/gdn-staircase/runs/mup_init/gsig_init.json"
R = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
KEEP = ["gsig_par", "gsig_deg1", "gsig_deg2", "gsig_half", "gnoise", "gloss_pop", "coef_par", "f_var"]
for param in ["mup", "sp"]:
    for w in [1, 2, 4]:
        if param == "sp" and w == 1: pass
        os.environ["WIDTH_MULT"], os.environ["PARAM"] = str(w), param
        g = {"__name__": "smm"}; exec(compile(src, SRC, "exec"), g)
        for kind in ["softmax", "identity"]:
            for n in [4, 6, 8, 10, 12]:
                key = f"{param}|w{w}|{kind}|{n}"
                if key in R: continue
                R[key] = [{k: g["analyze"](g["build"](kind, True, n, s), n, seed=s)[k] for k in KEEP} if False else
                          {k: v for k, v in g["analyze"](g["build"](kind, True, n, s), n, seed=s).items() if k in KEEP}
                          for s in range(5)]
                print(key, "gsig_par", [f"{a['gsig_par']:.2e}" for a in R[key]], flush=True)
                json.dump(R, open(OUTF + ".tmp", "w")); os.replace(OUTF + ".tmp", OUTF)
print("done")
