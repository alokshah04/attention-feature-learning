"""Why does softmax attention make full parity hard?  Three diagnostics on the softmax_hypotheses.ipynb model.

P2  init analysis   exact Fourier spectrum of the output / representations over the whole cube, and the gradient
                    signal toward parity  ||grad_theta E[y f]||^2  vs minibatch gradient noise, for n = 4..12.
P1  plateau probes  the same analysis at checkpoints during training at n = 8 (stuck softmax runs, identity run).
P3  ablations       train attention-weight variants that each keep / drop one property of softmax.

Everything is cached under $GDN_SAVE_ROOT/softmax_mechanism/.  SMOKE=1 runs a tiny version.
"""
import os, sys, math, time, json, copy
import numpy as np
import torch
from torch import nn, optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOKE = os.environ.get("SMOKE") == "1"
OUT = os.path.join(os.environ.get("GDN_SAVE_ROOT", "runs"), "softmax_mechanism" + ("_smoke" if SMOKE else ""))
os.makedirs(OUT, exist_ok=True)
print("device", device, "| out", OUT, flush=True)

WIDTH_MULT = int(os.environ.get("WIDTH_MULT", "1"))     # widen dim, dim_head and mlp_dim by this factor (heads, depth fixed)
PARAM = os.environ.get("PARAM", "sp")                    # sp: PyTorch defaults, one LR.  mup: muP (Adam) scaled from the base model
PTAG = "" if (WIDTH_MULT == 1 and PARAM == "sp") else f"_w{WIDTH_MULT}{PARAM}"
MODEL = dict(dim=128 * WIDTH_MULT, depth=4, heads=4, dim_head=32 * WIDTH_MULT, mlp_dim=256 * WIDTH_MULT)
print("width x", WIDTH_MULT, "| parametrization", PARAM, MODEL, flush=True)


def jsave(obj, fn):
    json.dump(obj, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)


def jload(fn):
    """cached result, or None if missing / truncated by a cancelled job"""
    try:
        return json.load(open(fn))
    except (OSError, ValueError):
        return None

BATCH, EVAL_EVERY, ACC_LEARN, STOP_ACC = 256, 50, 0.9, 0.995
MAX_STEPS = 150 if SMOKE else 20000

# attention-weight functions.  s = scores (.., T, T), rows = queries.
KINDS = {
    "softmax":          "softmax(s): positive, rows sum to 1, shift-invariant, saturating",
    "identity":         "s: signed, unnormalised, linear",
    "centered":         "s - mean(s): signed, rows sum to 0, shift-invariant, linear",
    "l1norm":           "s / sum|s|: signed, normalised (rows compete), no exp",
    "lin_softmax":      "(1 + s - mean(s)) / T: softmax to first order; rows sum to 1, can go negative, no saturation",
    "softmax_centered": "softmax(s) - 1/T: softmax with the uniform average removed; rows sum to 0",
    "sigmoid_mean":     "2 sigmoid(s) / T: positive, saturating, uniform at init, but tokens do not compete",
    "exp_mean":         "exp(s) / T: softmax without the normalisation; positive, tokens do not compete",
    "softmax_xT":          "T softmax(s): softmax rescaled so the score-dependent part is O(1); uniform part becomes a sum",
    "softmax_centered_xT": "T softmax(s) - 1: uniform part removed AND score-dependent part O(1); still saturating, rows sum to 0",
    "softmax_tempT":       "softmax(T s): ordinary softmax (rows sum to 1) at inverse temperature T, so deviations from uniform are O(1/T * T)",
}
if os.environ.get("ONLY_KINDS"):
    KINDS = {k: KINDS[k] for k in os.environ["ONLY_KINDS"].split(",")}


class Attend(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind, self.record, self.last = kind, False, None

    def forward(self, s):
        T, k = s.shape[-1], self.kind
        if k == "softmax": a = torch.softmax(s, -1)
        elif k == "identity": a = s
        elif k == "centered": a = s - s.mean(-1, keepdim=True)
        elif k == "l1norm": a = s / s.abs().sum(-1, keepdim=True).clamp_min(1e-6)
        elif k == "lin_softmax": a = (1 + s - s.mean(-1, keepdim=True)) / T
        elif k == "softmax_centered": a = torch.softmax(s, -1) - 1 / T
        elif k == "sigmoid_mean": a = 2 * torch.sigmoid(s) / T
        elif k == "exp_mean": a = torch.exp(s) / T
        elif k == "softmax_xT": a = T * torch.softmax(s, -1)
        elif k == "softmax_centered_xT": a = T * torch.softmax(s, -1) - 1
        elif k == "softmax_tempT": a = torch.softmax(T * s, -1)
        else: raise ValueError(k)
        if self.record: self.last = a[:, :, 0].detach()
        return a


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, kind):
        super().__init__()
        self.heads, self.scale = heads, dim_head ** -0.5
        self.attend = Attend(kind)
        self.to_qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.to_out = nn.Linear(heads * dim_head, dim)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (z.view(b, t, self.heads, -1).transpose(1, 2) for z in self.to_qkv(x).chunk(3, dim=-1))
        a = self.attend(q @ k.transpose(-1, -2) * self.scale)
        return self.to_out((a @ v).transpose(1, 2).reshape(b, t, -1))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__(); self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
    def forward(self, x): return self.net(x)


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__(); self.norm, self.fn = nn.LayerNorm(dim), fn
    def forward(self, x): return self.fn(self.norm(x))


class Zero(nn.Module):
    def forward(self, x): return torch.zeros_like(x)


class ParityTransformer(nn.Module):          # same parameters, in the same order, as softmax_hypotheses.ipynb
    def __init__(self, n, attend="softmax", mlp=True, dim=128, depth=4, heads=4, dim_head=32, mlp_dim=256):
        super().__init__()
        self.token_embedding = nn.Embedding(2, dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, n + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.layers = nn.ModuleList([nn.ModuleList([
            PreNorm(dim, Attention(dim, heads, dim_head, attend)),
            PreNorm(dim, FeedForward(dim, mlp_dim)) if mlp else Zero()]) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x, taps=None):         # taps collects the full residual stream (N, T, dim) after every sub-layer
        ids = ((x + 1) / 2).long()
        h = torch.cat([self.cls_token.expand(len(x), -1, -1), self.token_embedding(ids)], 1) + self.pos_embedding
        if taps is not None: taps.append(h)
        for attn, ff in self.layers:
            h = h + attn(h)
            if taps is not None: taps.append(h)
            h = h + ff(h)
            if taps is not None: taps.append(h)
        if taps is not None: taps.append(self.head[0](h[:, :1]))     # readout features (CLS after the final LayerNorm)
        return self.head(h[:, 0])


TAP_NAMES = ["emb"] + [f"{c}{l}" for l in range(1, MODEL["depth"] + 1) for c in "AM"] + ["readout"]


def build(kind, mlp, n, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = ParityTransformer(n, attend=kind, mlp=mlp, **MODEL).to(device)
    if PARAM == "mup":      # relative to the base (WIDTH_MULT=1) model, which is left unchanged
        with torch.no_grad():
            for attn, _ in model.layers:
                attn.fn.scale = attn.fn.scale / math.sqrt(WIDTH_MULT)      # scores ~ q.k / d_head instead of / sqrt(d_head)
            model.head[1].weight.mul_(WIDTH_MULT ** -0.5)                  # readout init std ~ 1 / fan_in
    return model


def is_matrix_like(name):
    """weights whose fan_in grows with width (hidden matrices and the readout): Adam LR ~ 1 / width under muP"""
    return name.endswith("weight") and ("to_qkv" in name or "to_out" in name or ".net." in name or name == "head.1.weight")


def make_opt(model, lr):
    if PARAM != "mup":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    named = list(model.named_parameters())
    if not getattr(make_opt, "shown", False):
        make_opt.shown = True
        print("muP check | attn scale", model.layers[0][0].fn.scale, "| readout std", model.head[1].weight.std().item(),
              "| lr/width for:", [k for k, _ in named if is_matrix_like(k)][:5], "... | full lr for:",
              [k for k, _ in named if not is_matrix_like(k)][:8], flush=True)
    return optim.AdamW([dict(params=[p for k, p in named if is_matrix_like(k)], lr=lr / WIDTH_MULT),
                        dict(params=[p for k, p in named if not is_matrix_like(k)], lr=lr)], weight_decay=0.0)


def cube(n, dtype=torch.float32):
    idx = np.arange(2 ** n)[:, None] >> np.arange(n)[None, :] & 1
    return torch.tensor(1 - 2 * idx, dtype=dtype, device=device)


def wht(a):
    """Walsh-Hadamard transform along dim 0 (length 2^n, cube in `cube` order): coefficient S = E[a(x) chi_S(x)]"""
    N, rest, h = a.shape[0], a.shape[1:], 1
    while h < N:
        a = a.reshape(N // (2 * h), 2, h, *rest)
        a = torch.stack((a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]), 1).reshape(N, *rest)
        h *= 2
    return a / N


def by_degree(e, n):
    """sum the per-subset energies e (2^n, ...) within each degree -> (n + 1,) list"""
    deg = torch.tensor([bin(i).count("1") for i in range(2 ** n)], device=e.device)
    e = e.reshape(e.shape[0], -1).sum(1)
    return torch.zeros(n + 1, dtype=e.dtype, device=e.device).index_add_(0, deg, e).tolist()


def flat(gs):
    return torch.cat([g.reshape(-1) for g in gs if g is not None])


def analyze(model, n, noise_batches=8, seed=0):
    """Exact (float64, whole cube) analysis of a model at one point in training."""
    m = copy.deepcopy(model).double().eval()
    X = cube(n, torch.float64); N = len(X)
    y = X.prod(1, keepdim=True)
    params = [p for p in m.parameters() if p.requires_grad]
    taps = []
    f = m(X, taps)
    out = {}
    fh = wht(f.detach()[:, 0])
    out["f_energy_deg"] = by_degree(fh ** 2, n)                       # output energy by degree (deg 0 = mean^2)
    out["coef_par"] = fh[N - 1].item()                                # E[y f]
    out["f_var"] = (fh[1:] ** 2).sum().item()
    cls_e, tok_e = [], []
    for t in taps:
        t = t.detach()
        cls_e.append(by_degree(wht(t[:, 0]) ** 2, n))                 # energy of the CLS residual by degree
        tok_e.append(by_degree(wht(t[:, 1:]) ** 2, n) if t.shape[1] > 1 else [0.0] * (n + 1))
    out["cls_energy_deg"], out["tok_energy_deg"] = cls_e, tok_e
    # gradient signal toward a target g: || grad_theta E[g f] ||^2 = rate at which gradient flow on -E[g f] grows it
    def gsig(target):
        return (flat(torch.autograd.grad((target * f).mean(), params, retain_graph=True, allow_unused=True)) ** 2).sum().item()
    out["gsig_par"] = gsig(y)
    out["gsig_deg1"] = gsig(X[:, :1])
    out["gsig_deg2"] = gsig(X[:, :1] * X[:, 1:2])
    out["gsig_half"] = gsig(X[:, : n // 2].prod(1, keepdim=True))
    GL = flat(torch.autograd.grad(((f - y) ** 2).mean(), params, allow_unused=True))
    out["gloss_pop"] = (GL ** 2).sum().item()
    gen = torch.Generator(device="cpu").manual_seed(4242 + seed)
    noise = 0.0
    for _ in range(noise_batches):                                    # minibatch gradient noise at batch 256
        i = torch.randint(0, N, (BATCH,), generator=gen).to(device)
        gb = flat(torch.autograd.grad(((m(X[i]) - y[i]) ** 2).mean(), params, allow_unused=True))
        noise += ((gb - GL) ** 2).sum().item() / noise_batches
    out["gnoise"] = noise
    if model.layers[0][0].fn.attend.kind in ("softmax", "softmax_tempT"):
        with torch.no_grad():
            atts = [l[0].fn.attend for l in m.layers]
            for a in atts: a.record = True
            m(X)
            out["ent"] = [(-(a.last * torch.log(a.last.clamp_min(1e-300))).sum(-1)).mean().item() / math.log(n + 1) for a in atts]
    return out


def learn_step(H):
    hit = np.flatnonzero(np.array(H["acc"]) >= ACC_LEARN)
    return float(H["step"][hit[0]]) if len(hit) else float("nan")


def train(kind, mlp, n, lr, seed, max_steps=MAX_STEPS, ckpts=None):
    """softmax_hypotheses.ipynb's training loop (AdamW, MSE, batch 256, fresh samples). ckpts: steps to analyze at."""
    tag = f"{kind}_mlp{int(mlp)}_n{n}_lr{lr:.3g}_max{max_steps}_seed{seed}{PTAG}" + ("_ck" if ckpts else "")
    fn = os.path.join(OUT, f"run_{tag}.json")
    if jload(fn) is not None:
        return jload(fn)
    model = build(kind, mlp, n, seed)
    opt = make_opt(model, lr)
    gen = torch.Generator(device="cpu").manual_seed(1_000 * seed + n + 100 * n)
    Xte = cube(n); yte = Xte.prod(1, keepdim=True)
    H = {a: [] for a in ("step", "acc", "test_loss", "coef", "pnorm")}
    H["ckpt"] = {}
    t0 = time.time()

    @torch.no_grad()
    def evaluate(step):
        p = model(Xte)
        H["step"].append(step)
        H["acc"].append((torch.sign(p) == yte).float().mean().item())
        H["test_loss"].append(((p - yte) ** 2).mean().item())
        H["coef"].append((p * yte).mean().item())
        H["pnorm"].append(math.sqrt(sum((q.detach() ** 2).sum().item() for q in model.parameters())))

    evaluate(0)
    if ckpts and 0 in ckpts: H["ckpt"]["0"] = analyze(model, n)
    for step in range(1, max_steps + 1):
        X = (1 - 2 * torch.randint(0, 2, (BATCH, n), generator=gen)).float().to(device)
        loss = ((model(X) - X.prod(1, keepdim=True)) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % EVAL_EVERY == 0:
            evaluate(step)
        if not math.isfinite(loss.item()):
            H["diverged"] = step; break
        if ckpts and step in ckpts: H["ckpt"][str(step)] = analyze(model, n)
        if step % EVAL_EVERY == 0 and H["acc"][-1] >= STOP_ACC:
            if ckpts: H["ckpt"][str(step)] = analyze(model, n)
            break
    H.update(kind=kind, mlp=mlp, n=n, lr=lr, seed=seed, wall=time.time() - t0, learn=learn_step(H))
    jsave(H, fn)
    return H


def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


# ===================================================== P5: sparse-parity seed study ==========================================
# MODE=seeds_sparse: K spread bits among 32 tokens (softmax_hypotheses.ipynb's sparse task), every seed at every LR.
SPARSE_OPT = os.environ.get("SPARSE_OPT", "adam")       # adam (AdamW, as before) or sgd
SGD_MOM = float(os.environ.get("SGD_MOM", "0"))
SP_OTAG = "" if SPARSE_OPT == "adam" else f"_sgd_m{SGD_MOM:g}"


def train_sparse(kind, K, lr, seed, D=32, max_steps=MAX_STEPS):
    fn = os.path.join(OUT, f"sparse_{kind}_K{K}_D{D}_lr{lr:.3g}_max{max_steps}_seed{seed}{SP_OTAG}.json")
    if jload(fn) is not None:
        return jload(fn)
    step_ = D // K
    sup = torch.tensor([step_ * i + step_ // 2 - 1 for i in range(K)], device=device)
    model = build(kind, True, D, seed)
    opt = (optim.SGD(model.parameters(), lr=lr, momentum=SGD_MOM) if SPARSE_OPT == "sgd"
           else optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0))
    gen = torch.Generator(device="cpu").manual_seed(1_000 * seed + D + 100 * K)
    Xte = torch.tensor((1 - 2 * np.random.default_rng(10_000 + D + 100 * K).integers(0, 2, size=(8192, D))).astype(np.float32), device=device)
    yte = Xte[:, sup].prod(1, keepdim=True)
    H = {"step": [], "acc": []}; t0 = time.time()
    for step in range(1, max_steps + 1):
        X = (1 - 2 * torch.randint(0, 2, (BATCH, D), generator=gen)).float().to(device)
        loss = ((model(X) - X[:, sup].prod(1, keepdim=True)) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if not math.isfinite(loss.item()): break
        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                p = torch.cat([model(Xte[i:i + 4096]) for i in range(0, len(Xte), 4096)])
            H["step"].append(step); H["acc"].append((torch.sign(p) == yte).float().mean().item())
            if H["acc"][-1] >= STOP_ACC: break
    H.update(learn=learn_step(H), wall=time.time() - t0)
    jsave(H, fn)
    return H

if os.environ.get("MODE") == "seeds_sparse":
    S_KS, S_LRS, S_KINDS, S_SEEDS = [3, 4], [1e-4, 3e-4, 1e-3, 3e-3], ["softmax", "identity"], list(range(6))
    if SPARSE_OPT == "sgd":
        S_LRS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2] if SGD_MOM > 0 else [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    if os.environ.get("SPARSE_LRS"): S_LRS = [float(x) for x in os.environ["SPARSE_LRS"].split("+")]
    print("sparse parity | optimizer", SPARSE_OPT, "momentum", SGD_MOM if SPARSE_OPT == "sgd" else "-", "| LRs", S_LRS, flush=True)
    R = {}
    for K in S_KS:
        for kind in S_KINDS:
            for lr in S_LRS:
                T = np.array([train_sparse(kind, K, lr, s)["learn"] for s in S_SEEDS]); ok = np.isfinite(T); R[(kind, K, lr)] = T
                print(f"K={K} {kind:>9s} lr {lr:.0e}: learned {ok.sum()}/{len(T)}  median over learned "
                      f"{np.median(T[ok]) if ok.any() else float('nan'):7.0f}   steps: "
                      + " ".join(f"{t:6.0f}" if np.isfinite(t) else "     —" for t in T), flush=True)
    print(f"\nsparse parity, K bits among 32 tokens: seeds learned / median step counting failures as {MAX_STEPS}")
    print(f"{'':>9s} {'lr':>6s} | " + " | ".join(f"K={K:<14d}" for K in S_KS))
    for kind in S_KINDS:
        for lr in S_LRS:
            print(f"{kind:>9s} {lr:6.0e} | " + " | ".join(
                f"{np.isfinite(R[(kind, K, lr)]).sum()}/{len(S_SEEDS)}  {np.median(np.where(np.isfinite(R[(kind, K, lr)]), R[(kind, K, lr)], MAX_STEPS)):7.0f}   " for K in S_KS))
    sys.exit()

# ===================================================== P4: seed study =========================================================
# MODE=seeds: is the softmax / identity gap real?  10 seeds at every LR (no best-of-LR selection), then exit.
if os.environ.get("MODE") == "seeds":
    S_NS, S_LRS, S_KINDS = [6, 8, 10], [3e-4, 1e-3, 3e-3], ["softmax", "identity"]
    if os.environ.get("SEED_KINDS"): S_KINDS = os.environ["SEED_KINDS"].split("+")       # e.g. softmax+identity
    if os.environ.get("SEED_NS"): S_NS = [int(x) for x in os.environ["SEED_NS"].split("+")]
    S_SEEDS = [2, 3, 4, 5, 6, 7, 8, 9, 0, 1]
    R = {}
    for n in S_NS:
        for kind in S_KINDS:
            for lr in S_LRS:
                R[(kind, n, lr)] = [train(kind, True, n, lr, s)["learn"] for s in S_SEEDS]
                T = np.array(R[(kind, n, lr)]); ok = np.isfinite(T)
                print(f"n={n:2d} {kind:>19s} lr {lr:.0e}: learned {ok.sum():2d}/{len(T)}  median over learned "
                      f"{np.median(T[ok]) if ok.any() else float('nan'):7.0f}   steps (seeds {S_SEEDS}): "
                      + " ".join(f"{t:6.0f}" if np.isfinite(t) else "     —" for t in T), flush=True)
    print(f"\nseeds learned out of {len(S_SEEDS)} within {MAX_STEPS} steps / median step counting failures as {MAX_STEPS}")
    print(f"{'':>9s} {'lr':>6s} | " + " | ".join(f"n={n:<14d}" for n in S_NS))
    for kind in S_KINDS:
        for lr in S_LRS:
            cells = []
            for n in S_NS:
                T = np.array(R[(kind, n, lr)]); ok = np.isfinite(T)
                cells.append(f"{ok.sum():2d}/{len(T)}  {np.median(np.where(ok, T, MAX_STEPS)):7.0f}")
            print(f"{kind:>19s} {lr:6.0e} | " + " | ".join(f"{c:16s}" for c in cells))
    sys.exit()

# ===================================================== P2: init analysis =====================================================
NS = [4, 6] if SMOKE else [4, 6, 8, 10, 12]
INIT_SEEDS = range(2 if SMOKE else 5)
CONFIGS = [(k, True) for k in KINDS] + ([] if os.environ.get("ONLY_KINDS") else [("softmax", False), ("identity", False)])


def lab(kind, mlp):
    return kind + ("" if mlp else " attn-only")


fn_init = os.path.join(OUT, "init_analysis.json")
INIT = jload(fn_init) or {}
for kind, mlp in CONFIGS:
    if all(f"{lab(kind, mlp)}|{n}" in INIT for n in NS):
        continue
    for n in NS:
        INIT[f"{lab(kind, mlp)}|{n}"] = [analyze(build(kind, mlp, n, s), n, seed=s) for s in INIT_SEEDS]
    print("init analysis done:", lab(kind, mlp), flush=True)
    jsave(INIT, fn_init)

print("\n=== P2. At init, median over seeds ===")
for title, key in [("gradient signal toward parity  ||grad E[y f]||^2", "gsig_par"),
                   ("  for reference: toward a degree-1 target x_1", "gsig_deg1"),
                   ("  for reference: toward a degree-2 target x_1 x_2", "gsig_deg2"),
                   ("minibatch gradient noise  E||g_B - g||^2  (batch 256)", "gnoise")]:
    print(f"\n{title}\n{'':>22s} | " + " | ".join(f"n={n:<7d}" for n in NS))
    for kind, mlp in CONFIGS:
        print(f"{lab(kind, mlp):>22s} | " + " | ".join(f"{med([a[key] for a in INIT[f'{lab(kind, mlp)}|{n}']]):9.2e}" for n in NS))
print(f"\nsignal-to-noise for parity: gsig_par / gnoise\n{'':>22s} | " + " | ".join(f"n={n:<7d}" for n in NS))
for kind, mlp in CONFIGS:
    print(f"{lab(kind, mlp):>22s} | " + " | ".join(
        f"{med([a['gsig_par'] / a['gnoise'] for a in INIT[f'{lab(kind, mlp)}|{n}']]):9.2e}" for n in NS))
print(f"\nfraction of the output's variance on the top degree (parity) at init\n{'':>22s} | " + " | ".join(f"n={n:<7d}" for n in NS))
for kind, mlp in CONFIGS:
    print(f"{lab(kind, mlp):>22s} | " + " | ".join(
        f"{med([a['f_energy_deg'][-1] / a['f_var'] for a in INIT[f'{lab(kind, mlp)}|{n}']]):9.2e}" for n in NS))
n0 = NS[-1] if SMOKE else 8
print(f"\noutput variance by degree at init, n={n0} (fractions; median over seeds)\n{'':>22s} | " + " | ".join(f"d={d:<7d}" for d in range(1, n0 + 1)))
for kind, mlp in CONFIGS:
    A = INIT[f"{lab(kind, mlp)}|{n0}"]
    print(f"{lab(kind, mlp):>22s} | " + " | ".join(f"{med([a['f_energy_deg'][d] / a['f_var'] for a in A]):9.2e}" for d in range(1, n0 + 1)))
print(f"\nreadout-feature variance by degree at init, n={n0} (CLS after the final LayerNorm)\n{'':>22s} | " + " | ".join(f"d={d:<7d}" for d in range(1, n0 + 1)))
for kind, mlp in CONFIGS:
    A = INIT[f"{lab(kind, mlp)}|{n0}"]
    print(f"{lab(kind, mlp):>22s} | " + " | ".join(
        f"{med([a['cls_energy_deg'][-1][d] / max(sum(a['cls_energy_deg'][-1][1:]), 1e-300) for a in A]):9.2e}" for d in range(1, n0 + 1)))
sys.stdout.flush()

# ===================================================== P1: plateau probes ====================================================
NP = 6 if SMOKE else 8
CK = [0, 50, 100, 150] if SMOKE else [0, 100, 200, 400, 800, 2000, 5000, 10000, 20000]
P1_RUNS = [("softmax", True, 3e-4), ("softmax", True, 1e-3), ("softmax", False, 1e-3), ("softmax", False, 3e-4),
           ("identity", True, 1e-3), ("identity", False, 1e-3)]
P1_RUNS += [(k, True, 1e-3) for k in ("softmax_xT", "softmax_centered_xT", "softmax_tempT")]
if os.environ.get("ONLY_KINDS"):
    P1_RUNS = [(k, True, 1e-3) for k in KINDS]
print(f"\n=== P1. Along training at n={NP} (seed 0): what do the representations contain? ===")
for kind, mlp, lr in P1_RUNS:
    H = train(kind, mlp, NP, lr, 0, ckpts=CK)
    print(f"\n--- {lab(kind, mlp)}, lr {lr:.0e}: learned at {H['learn']}  (final acc {H['acc'][-1]:.3f}, {H['wall']:.0f}s)")
    print(f"{'step':>6s} {'E[yf]':>9s} {'gsig_par':>9s} {'S/N':>9s} {'entropy L1..L4':>24s} | CLS readout variance by degree d=1..{NP}"
          f" | token residual (last layer) by degree d=1..{NP}")
    for s, a in sorted(H["ckpt"].items(), key=lambda kv: int(kv[0])):
        ce = a["cls_energy_deg"][-1]; te = a["tok_energy_deg"][-2]
        cf = [ce[d] / max(sum(ce[1:]), 1e-300) for d in range(1, NP + 1)]
        tf = [te[d] / max(sum(te[1:]), 1e-300) for d in range(1, NP + 1)]
        ent = " ".join(f"{e:.2f}" for e in a["ent"]) if "ent" in a else "-"
        print(f"{s:>6s} {a['coef_par']:9.2e} {a['gsig_par']:9.2e} {a['gsig_par'] / a['gnoise']:9.2e} {ent:>24s} | "
              + " ".join(f"{x:7.1e}" for x in cf) + " | " + " ".join(f"{x:7.1e}" for x in tf))
    sys.stdout.flush()

# ===================================================== P3: ablations =========================================================
AB_NS = [4, 6] if SMOKE else [8, 10]
AB_LRS = [1e-3] if SMOKE else [3e-4, 1e-3, 3e-3]
AB_SEEDS = [0] if SMOKE else [0, 1]
print("\n=== P3. Which property of softmax matters? Full parity, MSE, AdamW; step at accuracy >= 0.9 ===")
for k, d in KINDS.items():
    print(f"  {k:>17s}: {d}")
AB = {}
for n in AB_NS:
    for kind in KINDS:
        for seed in AB_SEEDS:
            for lr in AB_LRS:
                H = train(kind, True, n, lr, seed)
                AB[(kind, n, seed, lr)] = H["learn"]
            print(f"n={n:2d} {kind:>17s} seed {seed}: " + "  ".join(f"{lr:.0e}->{AB[(kind, n, seed, lr)]:>7}" for lr in AB_LRS), flush=True)
print(f"\nbest step over LRs {AB_LRS}, per seed (nan = no LR learned in {MAX_STEPS} steps)")
print(f"{'':>17s} | " + " | ".join(f"n={n:<18d}" for n in AB_NS))
for kind in KINDS:
    cells = []
    for n in AB_NS:
        best = [np.nanmin([AB[(kind, n, s, lr)] for lr in AB_LRS]) if np.isfinite([AB[(kind, n, s, lr)] for lr in AB_LRS]).any()
                else float("nan") for s in AB_SEEDS]
        cells.append(", ".join(f"{b:7.0f}" if np.isfinite(b) else "      —" for b in best))
    print(f"{kind:>17s} | " + " | ".join(f"{c:20s}" for c in cells))
print("\ndone", flush=True)
