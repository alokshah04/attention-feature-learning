#!/bin/bash
# One job for all softmax diagnostics. Stages run back to back; every run is cached, so a requeue resumes.
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --job-name=softmax_diagnostics
#SBATCH --output=/orcd/pool/007/alokshah/gdn-staircase/logs/softmax_diagnostics_%j.out
P=/orcd/pool/007/alokshah/gdn-staircase
export GDN_SAVE_ROOT=$P/runs
unset ONLY_KINDS
for MODE in seeds seeds_sparse all; do          # seed studies first: they decide whether there is a gap to explain
    echo "################ stage: $MODE  $(date)"
    MODE=$MODE $P/../envs/gdn/bin/python $P/code/softmax_mechanism.py || echo "stage $MODE exited with $?"
done
echo "all stages done $(date)"
