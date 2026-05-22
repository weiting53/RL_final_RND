"""Evaluation and comparison for ICM and RND exploration methods.

Usage:
    # Compare Standard ICM and VW-ICM checkpoints
    python evaluate.py \\
        --checkpoint_std runs/standard_icm/final.pt \\
        --checkpoint_vw  runs/vw_icm/final.pt \\
        --config_std configs/minigrid_standard_icm.yaml \\
        --config_vw  configs/minigrid_vw_icm.yaml \\
        --n_episodes 20

    # Compare any number of methods
    python evaluate.py \\
        --checkpoints runs/standard_icm/final.pt runs/vw_icm/final.pt \\
                     runs/standard_rnd/final.pt runs/adaptive_rnd/final.pt \\
        --configs configs/minigrid_standard_icm.yaml configs/minigrid_vw_icm.yaml \\
                  configs/minigrid_standard_rnd.yaml configs/minigrid_adaptive_rnd.yaml \\
        --labels "Standard ICM" "VW-ICM" "Standard RND" "Adaptive RND"

    # Evaluate a single checkpoint
    python evaluate.py --checkpoint runs/vw_icm/final.pt --config configs/minigrid_vw_icm.yaml
"""

import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from envs import make_env
from exploration import AdaptiveRND, StandardICM, StandardRND, VWICM, make_encoder
from algorithms.ppo import PPO, ActorCritic


def load_agent(checkpoint_path: str, config_path: str, device: str, eval_seed: int = 0):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Use a different seed from training to avoid testing only layouts seen early in training
    env, _ = make_env(cfg["env"], seed=eval_seed, max_steps=cfg.get("max_steps", None))
    obs_shape = env.observation_space.shape
    is_discrete = cfg.get("action_space", "discrete") == "discrete"
    action_dim = env.action_space.n if is_discrete else env.action_space.shape[0]

    enc_cfg = cfg["encoder"]
    encoder = make_encoder(obs_shape, enc_cfg["feature_dim"], enc_cfg.get("type", "auto"))

    icm_cfg = cfg["icm"]
    if icm_cfg["type"] in {"rnd_standard", "rnd_adaptive"}:
        rnd_kwargs = dict(
            encoder=encoder,
            feature_dim=icm_cfg.get("feature_dim", encoder.feature_dim),
            obs_norm=icm_cfg.get("obs_norm", True),
            obs_clip=float(icm_cfg.get("obs_clip", 5.0)),
        )
        if icm_cfg["type"] == "rnd_standard":
            icm = StandardRND(**rnd_kwargs)
        else:
            icm = AdaptiveRND(
                **rnd_kwargs,
                reset_interval=icm_cfg.get("reset_interval", 50_000),
                reset_ratio=icm_cfg.get("reset_ratio", 0.5),
            )
    else:
        icm_kwargs = dict(
            encoder=encoder,
            action_dim=action_dim,
            is_discrete=is_discrete,
            forward_loss_coeff=icm_cfg.get("forward_loss_coeff", 0.2),
            inverse_loss_coeff=icm_cfg.get("inverse_loss_coeff", 0.8),
        )
        if icm_cfg["type"] == "vw":
            icm = VWICM(**icm_kwargs,
                         ema_alpha=icm_cfg.get("ema_alpha", 0.01),
                         warmup_steps=icm_cfg.get("warmup_steps", 1000))
        elif icm_cfg["type"] == "standard":
            icm = StandardICM(**icm_kwargs)
        else:
            raise ValueError(f"Unknown ICM/RND type: {icm_cfg['type']}")

    ac = ActorCritic(encoder, action_dim, is_discrete)
    ppo_cfg = cfg["ppo"]
    agent = PPO(
        actor_critic=ac, icm=icm,
        lr=ppo_cfg.get("lr", 2.5e-4),
        n_steps=ppo_cfg.get("n_steps", 128),
        device=device,
    )
    agent.load(checkpoint_path)
    return agent, env, cfg


def run_episodes(agent, env, n_episodes: int, device: str, stochastic: bool = False):
    returns, lengths = [], []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_ret, ep_len = 0.0, 0
        done = False
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                dist, _ = agent.ac(obs_t)
                if stochastic:
                    action = dist.sample().squeeze(0)
                elif agent.ac.is_discrete:
                    # Greedy action selection gives a deterministic policy check.
                    action = dist.probs.argmax(-1).squeeze(0)
                else:
                    action = dist.mean.squeeze(0)
            act = int(action.item()) if agent.ac.is_discrete else action.cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(act)
            ep_ret += reward
            ep_len += 1
            done = terminated or truncated
        returns.append(ep_ret)
        lengths.append(ep_len)
    return np.array(returns), np.array(lengths)


def print_stats(name: str, returns: np.ndarray, lengths: np.ndarray):
    success = returns > 0
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Episodes   : {len(returns)}")
    print(f"  Return     : {returns.mean():.3f} ± {returns.std():.3f}")
    print(f"  Success    : {success.mean() * 100:.1f}%")
    print(f"  Ep. Length : {lengths.mean():.1f} ± {lengths.std():.1f}")
    if success.any():
        print(f"  Return (success only): {returns[success].mean():.3f} ± {returns[success].std():.3f}")


def plot_comparison(results, save_path="comparison.png"):
    """Plot mean returns and return distributions for one or more methods."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = [item["label"] for item in results]
    returns = [item["returns"] for item in results]
    colors = ["steelblue", "tomato", "seagreen", "orchid", "goldenrod", "slategray"]

    ax = axes[0]
    ax.bar(
        labels,
        [r.mean() for r in returns],
        yerr=[r.std() for r in returns],
        capsize=5,
        color=colors[: len(results)],
    )
    ax.set_title("Mean Episode Return")
    ax.set_ylabel("Return")
    ax.tick_params(axis="x", rotation=20)

    ax = axes[1]
    for idx, item in enumerate(results):
        ax.hist(
            item["returns"],
            alpha=0.45,
            label=item["label"],
            color=colors[idx % len(colors)],
            bins=15,
        )
    ax.set_title("Return Distribution")
    ax.set_xlabel("Return")
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nPlot saved to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    # Comparison mode
    parser.add_argument("--checkpoint_std", default=None)
    parser.add_argument("--checkpoint_vw", default=None)
    parser.add_argument("--config_std", default=None)
    parser.add_argument("--config_vw", default=None)
    # Generic multi-method comparison mode
    parser.add_argument("--checkpoints", nargs="+", default=None)
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--labels", nargs="+", default=None)
    # Single eval mode
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--config", default=None)

    parser.add_argument("--n_episodes", type=int, default=20)
    parser.add_argument("--eval_seed", type=int, default=100)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--output", default="comparison.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.checkpoints and args.configs:
        if len(args.checkpoints) != len(args.configs):
            raise ValueError("--checkpoints and --configs must have the same length")
        labels = args.labels or [f"Method {i + 1}" for i in range(len(args.checkpoints))]
        if len(labels) != len(args.checkpoints):
            raise ValueError("--labels must match the number of checkpoints")

        results = []
        envs = []
        for checkpoint, config, label in zip(args.checkpoints, args.configs, labels):
            agent, env, _ = load_agent(checkpoint, config, device, args.eval_seed)
            returns, lengths = run_episodes(
                agent, env, args.n_episodes, device, stochastic=args.stochastic
            )
            print_stats(label, returns, lengths)
            results.append({"label": label, "returns": returns, "lengths": lengths})
            envs.append(env)

        best = max(results, key=lambda item: item["returns"].mean())
        print(f"\n  Best mean return: {best['label']} ({best['returns'].mean():.3f})")
        plot_comparison(results, save_path=args.output)
        for env in envs:
            env.close()

    elif args.checkpoint_std and args.checkpoint_vw:
        agent_std, env_std, _ = load_agent(args.checkpoint_std, args.config_std, device, args.eval_seed)
        agent_vw, env_vw, _ = load_agent(args.checkpoint_vw, args.config_vw, device, args.eval_seed)

        returns_std, lengths_std = run_episodes(
            agent_std, env_std, args.n_episodes, device, stochastic=args.stochastic
        )
        returns_vw, lengths_vw = run_episodes(
            agent_vw, env_vw, args.n_episodes, device, stochastic=args.stochastic
        )

        print_stats("Standard ICM", returns_std, lengths_std)
        print_stats("VW-ICM", returns_vw, lengths_vw)

        delta = returns_vw.mean() - returns_std.mean()
        print(f"\n  VW-ICM improvement: {delta:+.3f} return")

        plot_comparison(
            [
                {"label": "Standard ICM", "returns": returns_std, "lengths": lengths_std},
                {"label": "VW-ICM", "returns": returns_vw, "lengths": lengths_vw},
            ],
            save_path=args.output,
        )
        env_std.close()
        env_vw.close()

    elif args.checkpoint and args.config:
        agent, env, cfg = load_agent(args.checkpoint, args.config, device, args.eval_seed)
        returns, lengths = run_episodes(
            agent, env, args.n_episodes, device, stochastic=args.stochastic
        )
        label = f"{cfg['icm']['type'].upper()} ({cfg['env']})"
        print_stats(label, returns, lengths)
        env.close()

    else:
        print("Provide --checkpoints/--configs, --checkpoint_std/--checkpoint_vw, or --checkpoint/--config")


if __name__ == "__main__":
    main()
