# RL Exploration Framework

This project compares intrinsic-reward exploration methods on MiniGrid with PPO.
The main experiment is Standard RND vs Adaptive RND on
`MiniGrid-MultiRoom-N2-S4-v0`.

## Motivation

Standard RND can suffer from novelty collapse: the predictor network learns to
match the fixed target network on visited states, prediction error decreases, and
the intrinsic reward signal becomes weak. In sparse-reward tasks, this can reduce
exploration before the agent reliably discovers useful states.

We propose Adaptive RND, which periodically reinitializes the last linear
layer(s) of the RND predictor head. This partial reset restores prediction error
for previously familiar states while preserving lower-level representations
learned by the shared encoder and early predictor layers.

In the default setting used here, `reset_ratio=0.5` resets the final linear layer
of the three-layer predictor head. The target network remains frozen, and the
predictor encoder is not reset.

## Project Structure

```text
RL_final/
+-- algorithms/
|   +-- base.py
|   +-- ppo.py
+-- configs/
|   +-- minigrid_standard_icm.yaml
|   +-- minigrid_vw_icm.yaml
|   +-- minigrid_standard_rnd.yaml
|   +-- minigrid_adaptive_rnd.yaml
+-- envs/
|   +-- wrappers.py
+-- exploration/
|   +-- encoder.py
|   +-- running_stats.py
|   +-- icm/
|   |   +-- standard.py
|   |   +-- vw.py
|   +-- rnd/
|       +-- standard.py
|       +-- adaptive.py
+-- scripts/
|   +-- compare_icm.sh
|   +-- compare_all.sh
|   +-- plot_rnd_results.py
|   +-- plot_multiseed_rnd_results.py
+-- train.py
+-- evaluate.py
```

## Main Result: Multi-Seed Comparison

The main result is a 3-seed comparison between Standard RND and a tuned Adaptive
RND configuration. Both methods use observation normalization, the same PPO
settings, the same environment, and 300k training steps.

| Method | Seeds | Intrinsic coeff | Reset interval | Reset ratio | Final success rate | First success step |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard RND + obs norm | 0, 1, 2 | `0.01` | - | - | `100.0 +/- 0.0%` | `8533.3 +/- 9570.4` |
| Adaptive RND + obs norm | 0, 1, 2 | `0.001` | `25000` | `0.5` | `100.0 +/- 0.0%` | `1536.0 +/- 1221.0` |

Interpretation: Adaptive RND improves early exploration efficiency in this
small-scale MiniGrid setting, as measured by first-success step, while achieving
the same final success rate as Standard RND.

This should be interpreted as a comparison between tuned configurations, not an
identical-hyperparameter baseline. Adaptive RND changes the scale and persistence
of intrinsic rewards, so it required a smaller intrinsic coefficient in this
experiment.

## Multi-Seed Figures

### First Success Step

![Multi-seed first success step mean and std](obsnorm_multiseed_first_success_mean_std.png)

This is the key comparison. Lower is better. Bar height is the mean across three
seeds, and the error bar is one standard deviation. Adaptive RND reaches first
success earlier on average in this setting.

### Intrinsic Reward Mean +/- Std

![Multi-seed intrinsic reward mean and std](obsnorm_multiseed_intrinsic_reward_mean_std.png)

This plot shows raw intrinsic reward scale over training. It helps diagnose
whether the exploration signal collapses, stays large, or is refreshed by
Adaptive RND resets.

### Success Rate Mean +/- Std

![Multi-seed success rate mean and std](obsnorm_multiseed_success_rate_mean_std.png)

Both methods reach 100% final success rate across all three seeds. Since the
logged success-rate metric appears only after enough episodes are collected, this
time-series plot is less informative than first-success step for this task.

The raw summary values are saved in:

```text
obsnorm_multiseed_summary.csv
```

## Seed 42 Ablation

Before running the 3-seed comparison, seed 42 was used as an ablation to diagnose
the effect of intrinsic reward scale.

| Run | Method | Intrinsic coeff | Obs norm | Final success rate | First success |
| --- | --- | ---: | --- | ---: | ---: |
| `std_rnd_obsnorm_n2_seed42` | Standard RND | `0.01` | yes | `100.0%` | `196,736` |
| `adaptive_25k_obsnorm_n2_seed42` | Adaptive RND | `0.01` | yes | `0.0%` | never |
| `adaptive_25k_obsnorm_n2_seed42_coeff001` | Adaptive RND | `0.001` | yes | `100.0%` | `63,744` |

This suggests that the adaptive reset mechanism is sensitive to intrinsic reward
scale. With observation normalization enabled, `intrinsic_coeff=0.01` made the
adaptive-reset setting too exploration-heavy in this run. Reducing the
coefficient to `0.001` produced a more stable result.

### Seed 42 Success Rate

![Seed 42 success rate comparison](obsnorm_coeff_ablation_success_rate.png)

### Seed 42 Intrinsic Reward

![Seed 42 intrinsic reward comparison](obsnorm_coeff_ablation_intrinsic_reward.png)

### Seed 42 Intrinsic Reward, Log Scale

![Seed 42 intrinsic reward comparison on log scale](obsnorm_coeff_ablation_intrinsic_reward_log.png)

### Seed 42 Relative Intrinsic Reward

![Seed 42 relative intrinsic reward comparison](obsnorm_coeff_ablation_intrinsic_reward_relative.png)

## Method Details

RND gives intrinsic reward based on prediction error. A fixed random target
network maps observations to target features, and a predictor network learns to
match those target features. Novel observations produce higher prediction error,
so the agent receives a larger exploration bonus.

Adaptive RND modifies this by periodically reinitializing the late linear layer(s)
of the predictor projection head. The reset raises prediction error again without
discarding the target network, the predictor encoder, or the earlier predictor
head layers.

The intrinsic reward coefficient is important. If it is too high, the refreshed
novelty signal can dominate the task reward and destabilize learning. In this
project, the tuned Adaptive RND result uses `intrinsic_coeff=0.001`.

## Limitations

This experiment is intentionally small. It uses three seeds and one relatively
simple MiniGrid environment. The result supports a narrower claim: tuned Adaptive
RND improves early exploration efficiency here, but it does not demonstrate broad
superiority across harder environments, more seeds, or all hyperparameter choices.

The main comparison also uses different intrinsic coefficients:

- Standard RND: `intrinsic_coeff=0.01`
- Adaptive RND: `intrinsic_coeff=0.001`

Because Adaptive RND changes the scale and persistence of intrinsic rewards, it
requires separate tuning. A stronger fairness ablation would compare:

| Method | Intrinsic coeff |
| --- | ---: |
| Standard RND | `0.001` |
| Standard RND | `0.01` |
| Adaptive RND | `0.001` |
| Adaptive RND | `0.01` |

## Experiment Timeline

1. Implemented PPO as the policy optimizer.

2. Implemented Standard RND in `exploration/rnd/standard.py`.

3. Implemented Adaptive RND in `exploration/rnd/adaptive.py`, with periodic
   partial resets of the predictor projection head controlled by:

   ```yaml
   reset_interval: 25000
   reset_ratio: 0.5
   ```

   In this setting, `reset_ratio=0.5` resets the final linear layer of the
   three-layer predictor head.

4. Added observation normalization:

   ```yaml
   obs_norm: true
   obs_clip: 5.0
   ```

5. Ran a seed 42 ablation. Standard RND solved the task, Adaptive RND with
   `intrinsic_coeff=0.01` failed, and Adaptive RND with `intrinsic_coeff=0.001`
   solved the task.

6. Ran the 3-seed comparison with seeds 0, 1, and 2.

7. Aggregated final success rate and first-success step as mean +/- std.

## Reproducing The Multi-Seed Experiment

Run these commands from the project root.

### Standard RND, Seeds 0-2

```powershell
Start-Process powershell -ArgumentList '-NoProfile','-Command','cd d:\ntu_RL\RL_final; python train.py --config configs/minigrid_standard_rnd.yaml --env MiniGrid-MultiRoom-N2-S4-v0 --seed 0 --total_steps 300000 --obs_norm --log_dir runs/std_rnd_obsnorm_n2_seed0'
Start-Process powershell -ArgumentList '-NoProfile','-Command','cd d:\ntu_RL\RL_final; python train.py --config configs/minigrid_standard_rnd.yaml --env MiniGrid-MultiRoom-N2-S4-v0 --seed 1 --total_steps 300000 --obs_norm --log_dir runs/std_rnd_obsnorm_n2_seed1'
Start-Process powershell -ArgumentList '-NoProfile','-Command','cd d:\ntu_RL\RL_final; python train.py --config configs/minigrid_standard_rnd.yaml --env MiniGrid-MultiRoom-N2-S4-v0 --seed 2 --total_steps 300000 --obs_norm --log_dir runs/std_rnd_obsnorm_n2_seed2'
```

### Adaptive RND, Seeds 0-2

```powershell
Start-Process powershell -ArgumentList '-NoProfile','-Command','cd d:\ntu_RL\RL_final; python train.py --config configs/minigrid_adaptive_rnd.yaml --env MiniGrid-MultiRoom-N2-S4-v0 --seed 0 --total_steps 300000 --reset_interval 25000 --reset_ratio 0.5 --intrinsic_coeff 0.001 --obs_norm --log_dir runs/adaptive_25k_obsnorm_n2_seed0_coeff001'
Start-Process powershell -ArgumentList '-NoProfile','-Command','cd d:\ntu_RL\RL_final; python train.py --config configs/minigrid_adaptive_rnd.yaml --env MiniGrid-MultiRoom-N2-S4-v0 --seed 1 --total_steps 300000 --reset_interval 25000 --reset_ratio 0.5 --intrinsic_coeff 0.001 --obs_norm --log_dir runs/adaptive_25k_obsnorm_n2_seed1_coeff001'
Start-Process powershell -ArgumentList '-NoProfile','-Command','cd d:\ntu_RL\RL_final; python train.py --config configs/minigrid_adaptive_rnd.yaml --env MiniGrid-MultiRoom-N2-S4-v0 --seed 2 --total_steps 300000 --reset_interval 25000 --reset_ratio 0.5 --intrinsic_coeff 0.001 --obs_norm --log_dir runs/adaptive_25k_obsnorm_n2_seed2_coeff001'
```

### Plot Multi-Seed Results

```powershell
python scripts/plot_multiseed_rnd_results.py --groups "Std RND obsnorm=runs/std_rnd_obsnorm_n2_seed0,runs/std_rnd_obsnorm_n2_seed1,runs/std_rnd_obsnorm_n2_seed2" "Adaptive coeff 0.001=runs/adaptive_25k_obsnorm_n2_seed0_coeff001,runs/adaptive_25k_obsnorm_n2_seed1_coeff001,runs/adaptive_25k_obsnorm_n2_seed2_coeff001" --output-prefix obsnorm_multiseed
```

This generates:

- `obsnorm_multiseed_success_rate_mean_std.png`
- `obsnorm_multiseed_first_success_mean_std.png`
- `obsnorm_multiseed_intrinsic_reward_mean_std.png`
- `obsnorm_multiseed_summary.csv`

### Plot Seed 42 Ablation

```powershell
python scripts/plot_rnd_results.py --runs "Std RND obsnorm=runs/std_rnd_obsnorm_n2_seed42" "Adaptive coeff 0.01=runs/adaptive_25k_obsnorm_n2_seed42" "Adaptive coeff 0.001=runs/adaptive_25k_obsnorm_n2_seed42_coeff001" --performance-labels "Std RND obsnorm" "Adaptive coeff 0.01" "Adaptive coeff 0.001" --output-prefix obsnorm_coeff_ablation
```

## Conclusion

Adaptive RND improves early exploration efficiency in this small-scale MiniGrid
setting, as measured by first-success step, while achieving the same final
success rate as Standard RND. Across three seeds, tuned Adaptive RND reaches
first success at step `1536 +/- 1221`, compared with Standard RND at
`8533 +/- 9570`.

The result should be read as evidence for the usefulness of periodic late-head
predictor resets under a tuned intrinsic coefficient, not as a claim that
Adaptive RND is universally better than Standard RND.

## Setup

```bash
conda create -n icm python=3.10 -y
conda activate icm
pip install -r requirements.txt
```

## Other Evaluation Commands

Evaluate one checkpoint:

```bash
python evaluate.py --checkpoint runs/adaptive_25k_obsnorm_n2_seed2_coeff001/final.pt --config runs/adaptive_25k_obsnorm_n2_seed2_coeff001/config.yaml
```

Compare Standard ICM and VW-ICM:

```bash
bash scripts/compare_icm.sh
```

Compare all four original methods:

```bash
bash scripts/compare_all.sh
```
