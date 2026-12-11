#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --job-name=mup_init
#SBATCH --output=/orcd/pool/007/alokshah/gdn-staircase/logs/mup_init_%j.out
P=/orcd/pool/007/alokshah/gdn-staircase
export GDN_SAVE_ROOT=$P/runs
$P/../envs/gdn/bin/python $P/code/mup_init_gsig.py
