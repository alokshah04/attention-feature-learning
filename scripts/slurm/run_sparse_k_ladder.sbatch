#!/bin/bash
# One job: sparse parity vs k, Transformer with / without softmax, same protocol as the LA / GDN plateau runs.
# SGD with momentum 0.9, then plain SGD. Every run is cached, so a requeue resumes.
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#SBATCH --requeue
#SBATCH --job-name=sparse_k_ladder
#SBATCH --output=/orcd/pool/007/alokshah/gdn-staircase/logs/sparse_k_ladder_%j.out
P=/orcd/pool/007/alokshah/gdn-staircase
export GDN_SAVE_ROOT=$P/runs_sgd GDN_OPT=sgd MPLBACKEND=Agg
cd $P
for MOM in 0.9 0; do
    echo "################ stage: SGD momentum $MOM  $(date)"
    GDN_MOMENTUM=$MOM $P/../envs/gdn/bin/python $P/code/sparse_k_ladder.py || echo "stage $MOM exited with $?"
done
echo "all stages done $(date)"
