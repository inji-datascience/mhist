#!/usr/bin/env bash
# Train all 3 label strategies x 3 seeds, then evaluate.
# Extra args are passed to train.py, e.g.:  ./run_all.sh --arch resnet18 --epochs 15
set -euo pipefail

for strategy in hard soft weighted; do
  for seed in 0 1 2; do
    python train.py --strategy "$strategy" --seed "$seed" "$@"
  done
done

python evaluate.py
