# Code and results for "Analyzing the Training Dynamics of Softmax and Linear Attention for Parity"

Writeup at [alokshah04.github.io/attention-feature-learning](https://alokshah.org/attention-feature-learning/)

This folder collects the notebooks, scripts and cached results the report relies on. It is meant to become a
standalone repository. The originals in the parent repo are unchanged: these are copies, made 2026-12-10.

## Layout

```
notebooks/   executed notebooks, outputs included (each one defines its own models; no shared module)
scripts/     standalone experiment and plotting scripts; slurm/ has the batch files used on the cluster
results/     cached JSON results that the softmax notebooks and scripts load (no training needed to replot)
```

## Notebooks

| # | Notebook | What it contains | Report |
|---|---|---|---|
| 01 | `01_full_parity.ipynb` | Transformer, softmax-less transformer, LA, GDN and GDN [−1,1] on full parity, n=4–16: LR sweep, learning time vs n (§5–6). §7: when lower-degree Fourier pieces emerge relative to f (no implicit staircase). §8: count-or-multiply causal tests. §9: is the softmax barrier numerical? (encoding, ×T and ÷T scale, float64) | LA/GDN scaling; appendix |
| 02 | `02_softmax_hypotheses.ipynb` | A: is folding the count hard (GELU MLP vs cubic, mean vs sum input). B: softmax vs softmax-less × MSE/CE × with/without MLPs, full and sparse parity (k of 32 tokens). C: weight norm, sharpness, attention entropy. D: degree probes by sub-layer | appendix (CE vs MSE, attention-only, ruled-out hypotheses) |
| 03 | `03_softmax_mechanism.ipynb` | §1: full parity, 10 seeds at every LR. §2: sparse parity, AdamW. §3: exact gradient signal G_S at init, n=4–12, for 11 attention-weight variants. §4: G_S on the plateau. §5: the variants trained (T·softmax−1 etc.) | Figs 1, 2, 4; appendix |
| 04 | `04_softmax_followups.ipynb` | §1: SGD k-ladder (k=2–6, n=8–64, plain and momentum). §2: sparse k of 32 tokens, AdamW and SGD at every LR. §3: muP at 4× width | Fig 5 and its table; muP caveat |
| 05a–c | `05*_plateau_exponents_*.ipynb` | One notebook run under three optimizers (AdamW, plain SGD, SGD + momentum 0.9). Starting overlap ρ0² at init, plateau length vs n (full and sparse parity), GDN β shift, escape-shape fits | plateau section |
| 06 | `06_linear_attention_ladder.ipynb` | The component ladder (LA, GLA, DeltaNet, GDN) on staircases. Part C: implicit staircase when trained on the top term. Part D: short conv on/off. Part E: products through depth. Part F: contiguous vs spread support, k=2–6 | appendix (contiguous vs spread, components) |

## Scripts

| Script | What it does |
|---|---|
| `softmax_mechanism.py` | Backend of notebook 03: training, the exact whole-cube analysis, attention variants. Env vars select the mode (`MODE=seeds`, `seeds_sparse`, `WIDTH_MULT`, `PARAM=mup`, ...). |
| `sparse_k_ladder.py` | SGD k-ladder for the two transformers, using plateau_exponents' runner (notebook 04 §1). |
| `mup_init_gsig.py`, `plot_mup_init_gsig.py` | G_S at init under muP and SP, widths ×1/×2/×4 (writes `mup_init_gsig.png`). |
| `sparse_adam_vs_sgd.py`, `plot_sparse_adam_vs_sgd.py` | Best-LR table and figure, AdamW vs SGD on sparse parity (k=3, 4 of 32) (writes `sparse_adam_vs_sgd.{png,pdf}` and an HTML table). |
| `prep_lagdn.py` | Collects the LA/GDN SGD sparse results into `results/softmax_mechanism/la_gdn_sparse_sgd.json`. |
| `make_followup_nb.py` | Generates notebook 04. |
| `plot_pe_curves.py` | Loss curves from cached plateau_exponents runs. |

## Report figure → source

| Report item | Source |
|---|---|
| Fig 1, full parity: softmax vs softmax-less, 10 seeds | 03 §1 (`results/softmax_mechanism/run_*`) |
| Fig 2, G_S at init | 03 §3 (`init_analysis.json`); muP and widths: `mup_init_gsig.py`, `results/softmax_mechanism/mup_init_gsig.json` |
| Fig 3, ε̂² vs n (8–128) | **not found in this repo. Add the script that made it.** |
| Fig 4, ablation at n=10 (N·softmax − 1) | 03 §5b |
| Fig 5 and table, SGD sparse k-ladder | 04 §1 (`sparse_k_ladder.py`) |
| AdamW vs SGD on sparse parity, best LR | `sparse_adam_vs_sgd.py`, `plot_sparse_adam_vs_sgd.py`, `results/sparse_adam_vs_sgd.json` |
| Fourier modes emerging in LA/GDN | 01 §7a–b (short conv **off** in those runs); 06 §9a, §9c |

## Running

- **Environment:** PyTorch 2.x, numpy, matplotlib, einops, tqdm.
- **Colab/Drive cell:** notebooks 01, 02, 05 and 06 start with a Colab/Drive mount cell that sets
  `SAVE_ROOT=/content/drive/MyDrive/gdn-staircase`. Outside Colab, set `GDN_SAVE_ROOT` (the cluster runs did
  this through `scripts/slurm/run_notebook.sbatch`).
- **Caching:** every training run is cached by its full configuration, so a notebook with its cache present only
  loads and plots.
- **What is in `results/`:** only the softmax-mechanism and follow-up results (JSON, about 21 MB). The
  `.npz` training histories behind notebooks 01, 02, 05 and 06 (plateau_exponents, softmax_hypotheses,
  full_parity, ladder) are on the cluster under `/orcd/pool/007/alokshah/gdn-staircase/runs{,_sgd}/`. They are
  not copied. Decide whether to ship them (size), or have readers retrain.

## Cleanup before making this public

- **Hard-coded paths:** `/orcd/...` and `/content/drive/...` in the scripts, the slurm files and the notebook
  setup cells.
- **Notebook 04's paths:** it loads from `softmax_diagnostics/results/`. Here that folder is `results/softmax_mechanism/`.
- **mup_init cache:** `mup_init_gsig.py` writes its cache to the cluster path. Point it at `results/`.
- **Notebook 05a's source:** it was executed from an earlier version of the plateau_exponents source than
  05b/05c (3 cells differ). Re-run it with the current source if the AdamW numbers go in the report.
- **Momentum run:** 05c is the momentum run with the re-done LR sweep (`_resweep`). It supersedes an earlier
  momentum run that is not copied here.
- **Not included (not used in the report):** `staircase_transformer`, `staircase_variants_and_leaps`,
  `parity_transformer_vs_gdn(_drive)`, the GOTU code, and the older non-executed copies.
