#!/bin/bash
#SBATCH -A deep_learning
#SBATCH -p jobs
#SBATCH --time=01:00:00
#SBATCH --output=job-%j.out

set -euo pipefail
source "$HOME/mak_dl_env/bin/activate"

# Use node-local /tmp (40 GB available for GPU jobs)
CACHE_BASE="/tmp/$USER"
mkdir -p "$CACHE_BASE"

export HF_HOME="$CACHE_BASE/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export DIFFUSERS_CACHE="$HF_HOME/diffusers"
export XDG_CACHE_HOME="$CACHE_BASE/.cache"
export TORCH_EXTENSIONS_DIR="$CACHE_BASE/torch_extensions"

mkdir -p \
  "$HF_HUB_CACHE" \
  "$DIFFUSERS_CACHE" \
  "$XDG_CACHE_HOME" \
  "$TORCH_EXTENSIONS_DIR"

echo "CACHE_BASE=$CACHE_BASE"
df -h /tmp || true

python "$HOME/project-mak/for_gpu_3.py"
