#!/usr/bin/env bash
# Train and compare Standard ICM, VW-ICM, Standard RND, and Adaptive RND.
set -e

PYTHON=${PYTHON:-python}

echo "=== Training Standard ICM ==="
$PYTHON train.py --config configs/minigrid_standard_icm.yaml

echo ""
echo "=== Training VW-ICM ==="
$PYTHON train.py --config configs/minigrid_vw_icm.yaml

echo ""
echo "=== Training Standard RND ==="
$PYTHON train.py --config configs/minigrid_standard_rnd.yaml

echo ""
echo "=== Training Adaptive RND ==="
$PYTHON train.py --config configs/minigrid_adaptive_rnd.yaml

echo ""
echo "=== Comparing all methods ==="
$PYTHON evaluate.py \
  --checkpoints \
    runs/standard_icm/final.pt \
    runs/vw_icm/final.pt \
    runs/standard_rnd/final.pt \
    runs/adaptive_rnd/final.pt \
  --configs \
    configs/minigrid_standard_icm.yaml \
    configs/minigrid_vw_icm.yaml \
    configs/minigrid_standard_rnd.yaml \
    configs/minigrid_adaptive_rnd.yaml \
  --labels \
    "Standard ICM" \
    "VW-ICM" \
    "Standard RND" \
    "Adaptive RND" \
  --n_episodes 20 \
  --output comparison_all.png
