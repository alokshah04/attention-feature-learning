#!/bin/bash
# One job: does the softmax / no-softmax gap survive muP?  Width 4x the base model (dim 512), SP and muP side by side.
# Every run is cached, so a requeue resumes.
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --job-name=softmax_mup
#SBATCH --output=/orcd/pool/007/alokshah/gdn-staircase/logs/softmax_mup_%j.out
P=/orcd/pool/007/alokshah/gdn-staircase
export GDN_SAVE_ROOT=$P/runs
unset ONLY_KINDS SMOKE
for PARAM in mup sp; do
    echo "################ stage: width x4, $PARAM  $(date)"
    MODE=seeds SEED_NS=8+10 SEED_KINDS=softmax+identity WIDTH_MULT=4 PARAM=$PARAM \
        $P/../envs/gdn/bin/python $P/code/softmax_mechanism.py || echo "stage $PARAM exited with $?"
done
echo "all stages done $(date)"
