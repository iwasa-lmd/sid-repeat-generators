#!/bin/bash
set -e
cd "$(dirname "$0")/.."
MODEL=${1:?usage: run_seeds.sh MODEL DATASET [SEED ...]}
DATASET=${2:?usage: run_seeds.sh MODEL DATASET [SEED ...]}
shift 2
SEEDS=${@:-42 43 44}
for SEED in $SEEDS; do
  python scripts/train.py --model "$MODEL" --dataset "$DATASET" --seed "$SEED"
done
