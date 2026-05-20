# RL Exploration Framework

This project compares intrinsic-reward exploration methods on MiniGrid with PPO.
The exploration code is separated by method family so ICM and RND do not share
the same module directory.

## Project Structure

```text
RL_final/
├── algorithms/
│   ├── base.py
│   └── ppo.py
├── configs/
│   ├── minigrid_standard_icm.yaml
│   ├── minigrid_vw_icm.yaml
│   ├── minigrid_standard_rnd.yaml
│   └── minigrid_adaptive_rnd.yaml
├── envs/
│   └── wrappers.py
├── exploration/
│   ├── encoder.py              # Shared CNN / MLP feature encoders
│   ├── running_stats.py        # Shared normalization / EMA utilities
│   ├── icm/
│   │   ├── standard.py         # Standard ICM baseline
│   │   └── vw.py               # Variance-Weighted ICM
│   └── rnd/
│       ├── standard.py         # Standard RND baseline
│       └── adaptive.py         # Adaptive RND with periodic reset
├── scripts/
│   ├── compare_icm.sh
│   └── compare_all.sh
├── train.py
└── evaluate.py
```

## Setup

```bash
conda create -n icm python=3.10 -y
conda activate icm
pip install -r requirements.txt
```

## Training

```bash
python train.py --config configs/minigrid_standard_icm.yaml
python train.py --config configs/minigrid_vw_icm.yaml
python train.py --config configs/minigrid_standard_rnd.yaml
python train.py --config configs/minigrid_adaptive_rnd.yaml
```

You can override common values from the CLI:

```bash
python train.py --config configs/minigrid_adaptive_rnd.yaml --seed 0 --total_steps 1000000
```

## Evaluation

Evaluate one checkpoint:

```bash
python evaluate.py --checkpoint runs/adaptive_rnd/final.pt --config configs/minigrid_adaptive_rnd.yaml
```

Compare Standard ICM and VW-ICM:

```bash
bash scripts/compare_icm.sh
```

Compare all four methods:

```bash
bash scripts/compare_all.sh
```

## Config Notes

The current configs keep the historical `icm:` section name for compatibility
with existing scripts, but `type` may select either ICM or RND:

```yaml
icm:
  type: standard      # standard | vw | rnd_standard | rnd_adaptive
  lr: 1e-4
  intrinsic_coeff: 0.01
```

RND-specific options:

```yaml
icm:
  type: rnd_adaptive
  reset_interval: 50000
  reset_ratio: 0.5
```
