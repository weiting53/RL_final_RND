"""Training entry point.

Usage:
    python train.py --config configs/minigrid_vw_icm.yaml
    python train.py --config configs/minigrid_standard_rnd.yaml --seed 0
    python train.py --config configs/minigrid_adaptive_rnd.yaml --total_steps 1000000
"""

import argparse
import csv
import logging
import os
import time
import yaml
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from envs import make_env
from exploration import AdaptiveRND, StandardICM, StandardRND, VWICM, make_encoder
from algorithms.ppo import PPO, ActorCritic


def load_config(path: str, overrides: dict) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in overrides.items():
        keys = k.split(".")
        d = cfg
        for key in keys[:-1]:
            d = d.setdefault(key, {})
        d[keys[-1]] = v
    return cfg


def _as_float(value, default: float) -> float:
    """Read numeric YAML fields robustly, including values like '1e-4'."""
    return float(default if value is None else value)


def build_exploration_module(cfg: dict, encoder, action_dim: int, is_discrete: bool):
    icm_cfg = cfg["icm"]
    icm_type = icm_cfg["type"]
    rnd_types = {"rnd_standard", "rnd_adaptive"}
    if icm_type in rnd_types:
        rnd_kwargs = dict(
            encoder=encoder,
            feature_dim=icm_cfg.get("feature_dim", encoder.feature_dim),
            obs_norm=icm_cfg.get("obs_norm", True),
            obs_clip=_as_float(icm_cfg.get("obs_clip"), 5.0),
        )
        if icm_type == "rnd_standard":
            return StandardRND(**rnd_kwargs)
        return AdaptiveRND(
            **rnd_kwargs,
            reset_interval=icm_cfg.get("reset_interval", 50_000),
            reset_ratio=icm_cfg.get("reset_ratio", 0.5),
        )

    kwargs = dict(
        encoder=encoder,
        action_dim=action_dim,
        is_discrete=is_discrete,
        forward_loss_coeff=_as_float(icm_cfg.get("forward_loss_coeff"), 0.2),
        inverse_loss_coeff=_as_float(icm_cfg.get("inverse_loss_coeff"), 0.8),
    )
    if icm_type == "vw":
        return VWICM(
            **kwargs,
            ema_alpha=_as_float(icm_cfg.get("ema_alpha"), 0.01),
            warmup_steps=icm_cfg.get("warmup_steps", 1000),
        )
    if icm_type == "standard":
        return StandardICM(**kwargs)
    raise ValueError(f"Unknown exploration type: {icm_type}")


def setup_file_logger(log_dir: str) -> logging.Logger:
    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fh = logging.FileHandler(os.path.join(log_dir, "train.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(fh)
    return logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--env", type=str, default=None)
    parser.add_argument("--log_dir", type=str, default=None)
    parser.add_argument("--reset_interval", type=int, default=None)
    parser.add_argument("--reset_ratio", type=float, default=None)
    parser.add_argument("--intrinsic_coeff", type=float, default=None)
    parser.add_argument("--obs_norm", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()

    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.total_steps is not None:
        overrides["total_steps"] = args.total_steps
    if args.env is not None:
        overrides["env"] = args.env
    if args.log_dir is not None:
        overrides["logging.log_dir"] = args.log_dir
    if args.reset_interval is not None:
        overrides["icm.reset_interval"] = args.reset_interval
    if args.reset_ratio is not None:
        overrides["icm.reset_ratio"] = args.reset_ratio
    if args.intrinsic_coeff is not None:
        overrides["icm.intrinsic_coeff"] = args.intrinsic_coeff
    if args.obs_norm is not None:
        overrides["icm.obs_norm"] = args.obs_norm

    cfg = load_config(args.config, overrides)

    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    icm_type = cfg["icm"]["type"]
    print(f"Device: {device} | exploration: {icm_type} | Env: {cfg['env']}")

    env, obs_type = make_env(cfg["env"], seed=seed, max_steps=cfg.get("max_steps", None))
    obs_shape = env.observation_space.shape
    is_discrete = cfg.get("action_space", "discrete") == "discrete"
    action_dim = env.action_space.n if is_discrete else env.action_space.shape[0]

    enc_cfg = cfg["encoder"]
    encoder = make_encoder(obs_shape, enc_cfg["feature_dim"], enc_cfg.get("type", "auto"))
    icm = build_exploration_module(cfg, encoder, action_dim, is_discrete)
    ac = ActorCritic(encoder, action_dim, is_discrete)

    ppo_cfg = cfg["ppo"]
    agent = PPO(
        actor_critic=ac,
        icm=icm,
        lr=_as_float(ppo_cfg.get("lr"), 2.5e-4),
        icm_lr=_as_float(cfg["icm"].get("lr"), 1e-4),
        n_steps=ppo_cfg.get("n_steps", 128),
        n_epochs=ppo_cfg.get("n_epochs", 4),
        batch_size=ppo_cfg.get("batch_size", 256),
        gamma=_as_float(ppo_cfg.get("gamma"), 0.99),
        gae_lambda=_as_float(ppo_cfg.get("gae_lambda"), 0.95),
        clip_range=_as_float(ppo_cfg.get("clip_range"), 0.2),
        vf_coeff=_as_float(ppo_cfg.get("vf_coeff"), 0.5),
        ent_coeff=_as_float(ppo_cfg.get("ent_coeff"), 0.01),
        intrinsic_coeff=_as_float(cfg["icm"].get("intrinsic_coeff"), 0.01),
        normalize_intrinsic=cfg["icm"].get("normalize_intrinsic", True),
        device=device,
    )

    log_cfg = cfg.get("logging", {})
    log_dir = log_cfg.get("log_dir", "runs/default")
    os.makedirs(log_dir, exist_ok=True)

    logger = setup_file_logger(log_dir)
    writer = SummaryWriter(log_dir)

    with open(os.path.join(log_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    total_steps = cfg.get("total_steps", 2_000_000)
    n_steps = ppo_cfg.get("n_steps", 128)
    save_freq = log_cfg.get("save_freq", 100_000)
    log_freq = log_cfg.get("log_freq", 10)

    base_intrinsic_coeff = _as_float(cfg["icm"].get("intrinsic_coeff"), 0.01)
    decay_start_frac = cfg["icm"].get("intrinsic_decay_start", None)
    decay_start_frac = float(decay_start_frac) if decay_start_frac is not None else None
    decay_start_step = int(decay_start_frac * total_steps) if decay_start_frac is not None else None

    n_updates = total_steps // n_steps
    steps_done = 0
    ep_returns = []
    ep_lengths = []
    first_success_step = None
    metrics_path = os.path.join(log_dir, "metrics.csv")
    metrics_file = open(metrics_path, "w", newline="")
    metrics_writer = csv.DictWriter(
        metrics_file,
        fieldnames=[
            "update",
            "steps",
            "intrinsic_reward_mean",
            "intrinsic_reward_raw_mean",
            "success_rate",
            "episode_return_mean",
            "episode_length_mean",
            "pg_loss",
            "vf_loss",
            "icm_loss",
            "reset_count",
            "rnd_step",
        ],
    )
    metrics_writer.writeheader()

    # Log header once
    is_vw = icm_type == "vw"
    is_adaptive_rnd = icm_type == "rnd_adaptive"
    header = "steps     | success% | ep_ret  | pg_loss | icm_loss | intr_rew | coeff"
    if is_vw:
        header += " | anisotropy | vt_step | weight_max"
    if is_adaptive_rnd:
        header += " | rnd_step | resets"
    logger.info(f"=== Training start: {icm_type.upper()} | {cfg['env']} ===")
    logger.info(header)

    print(f"Training for {total_steps:,} steps ({n_updates} updates) → {log_dir}/train.log")
    t0 = time.time()

    for update in tqdm(range(n_updates), desc="Updates"):
        # Intrinsic coeff decay: linearly anneal to 0 after decay_start_step
        if decay_start_step is not None and steps_done >= decay_start_step:
            progress = (steps_done - decay_start_step) / max(total_steps - decay_start_step, 1)
            agent.intrinsic_coeff = base_intrinsic_coeff * max(0.0, 1.0 - progress)
        else:
            agent.intrinsic_coeff = base_intrinsic_coeff

        rollout = agent.collect_rollout(
            env, episode_returns=ep_returns, episode_lengths=ep_lengths
        )
        update_info = agent.update(rollout)
        steps_done += n_steps

        recent = ep_returns[-20:] if ep_returns else []
        recent_lengths = ep_lengths[-20:] if ep_lengths else []
        ep_ret_mean = sum(recent) / len(recent) if recent else float("nan")
        success_rate = sum(r > 0 for r in recent) / len(recent) if recent else float("nan")
        ep_len_mean = (
            sum(recent_lengths) / len(recent_lengths) if recent_lengths else float("nan")
        )
        reset_count = icm.reset_count if is_adaptive_rnd else 0
        rnd_step = icm.step_count if is_adaptive_rnd else 0

        writer.add_scalar("train/intrinsic_coeff", agent.intrinsic_coeff, steps_done)
        writer.add_scalar("train/pg_loss", update_info["pg_loss"], steps_done)
        writer.add_scalar("train/vf_loss", update_info["vf_loss"], steps_done)
        writer.add_scalar("train/icm_loss", update_info["icm_loss"], steps_done)
        writer.add_scalar("train/ent_loss", update_info["ent_loss"], steps_done)
        writer.add_scalar("train/intr_reward", update_info.get("intr_reward_mean", 0), steps_done)
        writer.add_scalar(
            "train/intr_reward_raw",
            update_info.get("intr_reward_raw_mean", 0),
            steps_done,
        )
        metrics_writer.writerow(
            {
                "update": update,
                "steps": steps_done,
                "intrinsic_reward_mean": update_info.get("intr_reward_mean", 0),
                "intrinsic_reward_raw_mean": update_info.get("intr_reward_raw_mean", 0),
                "success_rate": success_rate,
                "episode_return_mean": ep_ret_mean,
                "episode_length_mean": ep_len_mean,
                "pg_loss": update_info["pg_loss"],
                "vf_loss": update_info["vf_loss"],
                "icm_loss": update_info["icm_loss"],
                "reset_count": reset_count,
                "rnd_step": rnd_step,
            }
        )
        metrics_file.flush()

        if recent:
            writer.add_scalar("train/ep_return_mean", ep_ret_mean, steps_done)
            writer.add_scalar("train/ep_success_rate", success_rate, steps_done)
            writer.add_scalar("train/ep_length_mean", ep_len_mean, steps_done)
            if first_success_step is None and any(r > 0 for r in ep_returns):
                first_success_step = steps_done
                logger.info(f"*** FIRST SUCCESS at step {steps_done:,} ***")

        if update % log_freq == 0:
            # File log
            line = (
                f"{steps_done:>9,} | {success_rate*100:>7.1f}% | {ep_ret_mean:>7.3f} | "
                f"{update_info['pg_loss']:>7.4f} | {update_info['icm_loss']:>8.4f} | "
                f"{update_info.get('intr_reward_mean', 0):>8.5f} | {agent.intrinsic_coeff:.5f}"
            )

            if is_vw and hasattr(icm, "variance_tracker"):
                vt = icm.variance_tracker
                aniso = vt.anisotropy
                vt_step = vt.step.item()
                w_max = vt.weights.max().item()
                in_warmup = vt_step < vt.warmup_steps

                writer.add_scalar("vw_icm/anisotropy", aniso, steps_done)
                writer.add_scalar("vw_icm/weight_max", w_max, steps_done)
                writer.add_scalar("vw_icm/tracker_step", vt_step, steps_done)

                warmup_tag = " [WARMUP]" if in_warmup else ""
                line += f" | {aniso:>10.4f} | {vt_step:>7} | {w_max:>10.4f}{warmup_tag}"

            if is_adaptive_rnd:
                writer.add_scalar("adaptive_rnd/reset_count", icm.reset_count, steps_done)
                writer.add_scalar("adaptive_rnd/rnd_step", icm.step_count, steps_done)
                line += f" | {icm.step_count:>8} | {icm.reset_count:>6}"

            logger.info(line)

        if steps_done % save_freq < n_steps:
            agent.save(os.path.join(log_dir, f"ckpt_{steps_done}.pt"))

    agent.save(os.path.join(log_dir, "final.pt"))
    elapsed = time.time() - t0

    # Final summary to log
    recent = ep_returns[-50:] if ep_returns else []
    final_success = sum(r > 0 for r in recent) / len(recent) if recent else 0
    logger.info("=" * 80)
    first_str = f"step {first_success_step:,}" if first_success_step else "never"
    logger.info(f"Training done in {elapsed:.0f}s | final success rate (last 50 ep): {final_success*100:.1f}% | first success: {first_str}")
    if is_vw and hasattr(icm, "variance_tracker"):
        vt = icm.variance_tracker
        w = vt.weights
        top5 = w.topk(5).values.tolist()
        logger.info(f"VW-ICM final anisotropy={vt.anisotropy:.4f} | top-5 weights={[f'{v:.3f}' for v in top5]}")
        logger.info(f"Variance tracker steps={vt.step.item()} | warmup_steps={vt.warmup_steps}")
    if is_adaptive_rnd:
        logger.info(
            f"Adaptive RND resets={icm.reset_count} | rnd_steps={icm.step_count} | "
            f"reset_interval={icm.reset_interval} | reset_ratio={icm.reset_ratio}"
        )

    print(f"Done in {elapsed:.0f}s. Log: {log_dir}/train.log")
    metrics_file.close()
    writer.close()
    env.close()


if __name__ == "__main__":
    main()
