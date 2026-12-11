import json, glob, re, os, numpy as np
P = "/orcd/pool/007/alokshah/gdn-staircase"
out = {}
for mom, nb in [("0", "plateau_exponents_sgd_plain_executed.ipynb"), ("0.9", "plateau_exponents_sgd_m0.9_resweep_executed.ipynb")]:
    txt = open(f"{P}/executed/{nb}").read()
    m = re.search(r"LR: \{[^\n\"]*?\}", txt.replace("\\n", "\n"))
    line = m.group(0).encode().decode("unicode_escape").encode("latin1").decode("utf8") if "\\u" in m.group(0) else m.group(0)
    lrs = dict(re.findall(r"'([^']+) · sparse': '([0-9.e-]+)'", line))
    opt = re.search(r"optimizer: sgd \(momentum ([0-9.]+)\)", txt).group(1)
    print(nb, "momentum", opt, lrs)
    assert opt == mom
    for lab, kind in [("Linear attention", "linattn"), ("Gated DeltaNet", "gdn"), ("Gated DeltaNet [−1,1]", "gdn_neg")]:
        lr = float(lrs[lab])
        for k in (2, 3):
            for n in (8, 16, 32, 64):
                T = []
                for s in range(3):
                    f = glob.glob(f"{P}/runs_sgd/plateau_exponents/pe_{kind}_k{k}_n{n}_lr{lr:.3g}_b256_*_sgdm{mom}_seed{s}.npz")
                    if not f: T.append("skipped"); continue
                    z = np.load(f[0]); hit = np.flatnonzero(z["coef"] >= 0.5)
                    T.append(float(z["step"][hit[0]]) if len(hit) else "failed")
                out[f"{mom}|{lab}|k{k}|n{n}"] = T
        out[f"{mom}|lr"] = lrs
D = "/orcd/home/002/alokshah/gdn-staircase/executed/softmax_diagnostics/results"
json.dump(out, open(f"{D}/la_gdn_sparse_sgd.json", "w"), indent=1)
for k, v in out.items():
    if "k3" in k or "lr" in k: print(k, v)
