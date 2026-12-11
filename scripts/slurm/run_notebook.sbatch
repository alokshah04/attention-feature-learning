#!/bin/bash
# Usage: sbatch --job-name=<nb> run_notebook.sbatch <notebook_basename>
# Executes the notebook headless; outputs (plots, prints) are written into an executed copy.
# Every training run caches to an .npz, so if the 6h wall limit is hit the job resubmits itself
# and picks up where it left off (up to MAX_RESUBMITS times).
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/orcd/pool/007/alokshah/gdn-staircase/logs/%x_%j.out

set -uo pipefail
NB=${1:?notebook basename}
SRC=/orcd/home/002/alokshah/gdn-staircase
ROOT=/orcd/pool/007/alokshah/gdn-staircase
ENV=/orcd/pool/007/alokshah/envs/gdn
MAX_RESUBMITS=${MAX_RESUBMITS:-4}
ATTEMPT=${ATTEMPT:-0}

OPT_SFX=${GDN_OPT:+_$GDN_OPT}; [ "$OPT_SFX" = "_adam" ] && OPT_SFX=""   # adam -> runs/, sgd -> runs_sgd/
export GDN_SAVE_ROOT=$ROOT/runs$OPT_SFX
OUT_SFX=${GDN_RUN_TAG:+_$GDN_RUN_TAG}; OUT_SFX=${OUT_SFX:-$OPT_SFX}   # name of the executed notebook; GDN_RUN_TAG overrides
export PATH=$ENV/bin:$PATH
mkdir -p "$GDN_SAVE_ROOT" "$ROOT/executed" "$ROOT/logs"
cd "$ROOT"
echo "host $(hostname)  attempt $ATTEMPT  $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv

# stop ~10 min before the wall limit so we can resubmit cleanly
timeout 345m jupyter nbconvert --to notebook --execute "$SRC/$NB.ipynb" \
    --ExecutePreprocessor.timeout=-1 --output-dir "$ROOT/executed" --output "${NB}${OUT_SFX}_executed.ipynb"
rc=$?
echo "nbconvert exit $rc  $(date)"

if [ $rc -eq 124 ] && [ "$ATTEMPT" -lt "$MAX_RESUBMITS" ]; then
    echo "hit time limit; resubmitting (cached runs will be loaded)"
    ATTEMPT=$((ATTEMPT + 1)) MAX_RESUBMITS=$MAX_RESUBMITS \
        sbatch --export=ALL,ATTEMPT=$((ATTEMPT + 1)) --job-name="$SLURM_JOB_NAME" "$SRC/run_notebook.sbatch" "$NB"
elif [ $rc -eq 0 ]; then
    jupyter nbconvert --to html "$ROOT/executed/${NB}${OUT_SFX}_executed.ipynb" --output-dir "$ROOT/executed" || true
fi
exit $rc
