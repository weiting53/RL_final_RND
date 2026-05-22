"""Adaptive RND with periodic predictor resets.

This variant keeps the fixed target network from Standard RND and periodically
reinitializes only the last part of the predictor projection head. The reset is
intended to restore novelty sensitivity without discarding the lower-level
features learned by the predictor encoder and early head layers.
"""

import logging
import math
from typing import Optional

import torch
import torch.nn as nn

from .standard import StandardRND


class AdaptiveRND(StandardRND):
    """Random Network Distillation with Periodic Predictor Reset.

    Args:
        encoder: Encoder template created by ``make_encoder``.
        feature_dim: Output dimension of RND features.
        reset_interval: Number of intrinsic reward calls between resets.
        reset_ratio: Fraction of predictor head linear layers to reset. With
            the default 0.5 and a three-linear-layer head, this resets only the
            final layer. Larger ratios can reset the last two layers.
    """

    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: Optional[int] = None,
        reset_interval: int = 50_000,
        reset_ratio: float = 0.5,
        obs_norm: bool = True,
        obs_clip: float = 5.0,
    ):
        super().__init__(
            encoder=encoder,
            feature_dim=feature_dim,
            obs_norm=obs_norm,
            obs_clip=obs_clip,
        )
        self.reset_interval = int(reset_interval)
        self.reset_ratio = float(reset_ratio)
        self.step_count = 0
        self.reset_count = 0
        self.last_intrinsic_reward_mean = 0.0
        self.logger = logging.getLogger("train")

    def maybe_reset_predictor(self) -> None:
        """Increment the RND step counter and reset late predictor layers.

        Only the predictor projection head is considered for reset. The target
        network remains frozen forever, and the predictor encoder is preserved.
        """
        self.step_count += 1
        if self.reset_interval <= 0 or self.step_count % self.reset_interval != 0:
            return

        linear_layers = [
            layer for layer in self.predictor_network.head if isinstance(layer, nn.Linear)
        ]
        n_reset = math.floor(len(linear_layers) * self.reset_ratio)
        n_reset = max(1, min(2, n_reset, len(linear_layers)))

        for layer in linear_layers[-n_reset:]:
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

        self.reset_count += 1
        message = (
            "AdaptiveRND reset #%d at rnd_step=%d | reset_layers=%d | "
            "intrinsic_reward_mean=%.6f"
            % (
                self.reset_count,
                self.step_count,
                n_reset,
                self.last_intrinsic_reward_mean,
            )
        )
        self.logger.info(message)

    def compute_intrinsic_reward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return RND reward and periodically refresh predictor output layers."""
        reward = super().compute_intrinsic_reward(obs)
        self.last_intrinsic_reward_mean = reward.detach().mean().item()
        # PPO calls this method during rollout collection under no_grad() and
        # again during optimization with gradients enabled. Count rollout-time
        # novelty queries only, so reset_interval maps to environment steps.
        if not torch.is_grad_enabled():
            self.maybe_reset_predictor()
        return reward
