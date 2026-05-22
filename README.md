# RL Exploration Framework

## Motivation

Standard RND suffers from **novelty collapse**: the predictor network converges to the target too quickly, intrinsic reward approaches zero, and the agent stops exploring prematurely. This is especially harmful in sparse-reward environments where extrinsic signal is rare early in training.

**Adaptive RND** addresses this by periodically resetting a fraction of the predictor network weights (`reset_ratio=0.5`). The reset forces prediction error to rise again, refreshing the exploration bonus without discarding all learned representations. The key design tension is the intrinsic coefficient: too large and the refreshed bonus overwhelms the policy; too small and exploration collapses anyway.

This project identifies the coefficient range where Adaptive RND outperforms Standard RND on `MiniGrid-MultiRoom-N2-S4-v0` with PPO.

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

The strongest result is the 3-seed comparison between Standard RND and the tuned
Adaptive RND setting. Both methods use observation normalization, the same PPO
settings, the same environment, and 300k training steps.

| Method | Seeds | Intrinsic coeff | Reset interval | Reset ratio | Final success rate | First success step |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard RND + obs norm | 0, 1, 2 | `0.01` | - | - | `100.0 +/- 0.0%` | `8533.3 +/- 9570.4` |
| Adaptive RND + obs norm | 0, 1, 2 | `0.001` | `25000` | `0.5` | `100.0 +/- 0.0%` | `1536.0 +/- 1221.0` |

Takeaway: both methods solve the task across seeds 0, 1, and 2, but the tuned
Adaptive RND setting reaches first success earlier on average.

## Multi-Seed Figures

### First Success Step (Main Result)

![Multi-seed first success step mean and std](obsnorm_multiseed_first_success_mean_std.png)

**This is the key comparison.** Lower = faster to first solve the task. Bar height is the mean across 3 seeds; error bar is ± 1 std; dots are individual seeds. Adaptive RND reaches first success ~5× faster on average (1536 vs 8533 steps) with much lower variance.

### Intrinsic Reward Mean +/- Std

![Multi-seed intrinsic reward mean and std](obsnorm_multiseed_intrinsic_reward_mean_std.png)

Raw intrinsic reward scale over training. Shows whether the exploration signal collapses, stays large, or is refreshed by adaptive resets. Vertical spikes in Adaptive RND correspond to predictor resets refreshing the novelty signal.

### Note on Success Rate Plot

Both methods reach 100% final success rate across all seeds. The `success_rate` metric is only logged after enough episodes are collected (~step 6k), at which point both methods have already converged — so the time-series plot is flat at 1.0 and uninformative. The **First Success Step** bar chart above is the right metric to compare exploration speed.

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

This suggests that Adaptive RND itself is not the problem. With observation
normalization enabled, `intrinsic_coeff=0.01` can make the adaptive-reset setting
too exploration-heavy. Reducing it to `0.001` produces a much more stable result.

### Seed 42 Success Rate

![Seed 42 success rate comparison](obsnorm_coeff_ablation_success_rate.png)

### Seed 42 Intrinsic Reward

![Seed 42 intrinsic reward comparison](obsnorm_coeff_ablation_intrinsic_reward.png)

### Seed 42 Intrinsic Reward, Log Scale

![Seed 42 intrinsic reward comparison on log scale](obsnorm_coeff_ablation_intrinsic_reward_log.png)

### Seed 42 Relative Intrinsic Reward

![Seed 42 relative intrinsic reward comparison](obsnorm_coeff_ablation_intrinsic_reward_relative.png)

## Method Motivation

RND gives intrinsic reward based on prediction error. A fixed random target
network maps observations to target features, and a predictor network learns to
match those target features. Novel observations produce high prediction error,
so the agent receives a larger exploration bonus.

However, the RND predictor can converge quickly. When the predictor becomes good
at the visited state distribution, prediction error decreases and the novelty
signal collapses. Once that happens, exploration pressure becomes weak and the
agent may stop discovering useful states.

Adaptive RND is motivated by this failure mode. It periodically resets part of
the predictor weights, which raises prediction error again and refreshes the
novelty signal. In this project, `reset_ratio=0.5` resets half of the predictor
while keeping the other half intact. This is a compromise: preserve some learned
structure, but inject enough fresh prediction error to keep exploration active.

The intrinsic reward coefficient still matters. If the coefficient is too high,
the refreshed novelty signal can dominate the extrinsic task reward. The tuned
setting uses `intrinsic_coeff=0.001`, which keeps the reset benefit while avoiding
overpowering PPO's task-learning signal.

## Experiment Timeline

1. Implemented PPO as the policy optimizer.

2. Implemented Standard RND in `exploration/rnd/standard.py`.

3. Implemented Adaptive RND in `exploration/rnd/adaptive.py`, with periodic
   partial predictor resets controlled by:

   ```yaml
   reset_interval: 25000
   reset_ratio: 0.5
   ```

4. Added observation normalization:

   ```yaml
   obs_norm: true
   obs_clip: 5.0
   ```

5. Ran a seed 42 ablation. Standard RND solved the task, Adaptive RND with
   `intrinsic_coeff=0.01` failed, and Adaptive RND with `intrinsic_coeff=0.001`
   solved the task.

6. Ran the high-value 3-seed comparison with seeds 0, 1, and 2.

7. Aggregated final success rate and first success step as mean +/- std.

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

Adaptive RND with `intrinsic_coeff=0.001` and `reset_ratio=0.5` outperforms Standard RND in exploration efficiency on `MiniGrid-MultiRoom-N2-S4-v0`. Across 3 seeds, it reaches first success at step **1536 ± 1221** vs Standard RND at **8533 ± 9570** — roughly 5× faster on average, with lower variance.

The key insight is that periodic predictor resets maintain novelty signal throughout training, preventing the exploration collapse that limits Standard RND. However, this only works when the intrinsic coefficient is tuned down: the refreshed bonus is strong enough to dominate policy learning at `coeff=0.01`, but remains beneficial at `coeff=0.001`.

Both methods achieve 100% final success rate, so the advantage of Adaptive RND is **sample efficiency**, not final performance.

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
