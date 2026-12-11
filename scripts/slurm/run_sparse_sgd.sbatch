#!/bin/bash
# One job: sparse parity (K of 32) with SGD, softmax vs no softmax. Plain SGD and momentum 0.9. Cached; a requeue resumes.
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --job-name=sparse_sgd
#SBATCH --output=/orcd/pool/007/alokshah/gdn-staircase/logs/sparse_sgd_%j.out
P=/orcd/pool/007/alokshah/gdn-staircase
export GDN_SAVE_ROOT=$P/runs
unset ONLY_KINDS SMOKE WIDTH_MULT PARAM SPARSE_LRS
for MOM in 0 0.9; do
    echo "################ stage: sparse parity, SGD momentum $MOM  $(date)"
    MODE=seeds_sparse SPARSE_OPT=sgd SGD_MOM=$MOM $P/../envs/gdn/bin/python $P/code/softmax_mechanism.py || echo "stage $MOM exited with $?"
done
echo "all stages done $(date)"
