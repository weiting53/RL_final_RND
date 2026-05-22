"""Standard Random Network Distillation exploration module.

RND (Burda et al., 2018) gives an intrinsic reward by measuring how poorly a
trainable predictor network matches a fixed, randomly initialized target
network. Novel observations usually have larger prediction error, while
frequently visited observations become easier for the predictor and receive
smaller rewards.
"""

import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RNDNetwork(nn.Module):
    """Observation encoder followed by the RND projection head.

    The encoder follows the same implementation used by the PPO/ICM code path.
    The projection head is a three-layer MLP:
        encoder_feature -> 256 -> 256 -> feature_dim
    """

    def __init__(self, encoder: nn.Module, feature_dim: Optional[int] = None):
        super().__init__()
        self.encoder = encoder
        encoder_dim = encoder.feature_dim
        self.feature_dim = feature_dim or encoder_dim
        self.head = nn.Sequential(
            nn.Linear(encoder_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, self.feature_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(obs))


class StandardRND(nn.Module):
    """Standard Random Network Distillation baseline.

    Args:
        encoder: Encoder template created by ``make_encoder``. RND deep-copies
            it so the target and predictor are independent from the PPO encoder.
        feature_dim: Output dimension of the target/predictor features. If not
            provided, the encoder feature dimension is used.

    The target network is randomly initialized once, frozen, and kept in eval
    mode. Only the predictor network is trained.
    """

    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: Optional[int] = None,
        obs_norm: bool = True,
        obs_clip: float = 5.0,
        obs_norm_epsilon: float = 1e-8,
    ):
        super().__init__()
        self.feature_dim = feature_dim or encoder.feature_dim
        self.obs_norm = bool(obs_norm)
        self.obs_clip = float(obs_clip)
        self.obs_norm_epsilon = float(obs_norm_epsilon)

        self.target_network = RNDNetwork(copy.deepcopy(encoder), self.feature_dim)
        self.predictor_network = RNDNetwork(copy.deepcopy(encoder), self.feature_dim)

        self.register_buffer("obs_mean", torch.zeros(1))
        self.register_buffer("obs_var", torch.ones(1))
        self.register_buffer("obs_count", torch.tensor(1e-4))

        # The target provides a fixed random embedding and must never train.
        self.target_network.eval()
        for param in self.target_network.parameters():
            param.requires_grad = False

    def _update_obs_rms(self, obs: torch.Tensor) -> None:
        """Update running observation mean/variance with a minibatch."""
        if not self.obs_norm:
            return

        obs = obs.detach()
        batch_mean = obs.mean(dim=0, keepdim=True)
        batch_var = obs.var(dim=0, unbiased=False, keepdim=True)
        batch_count = torch.tensor(float(obs.shape[0]), device=obs.device)

        if self.obs_mean.shape != batch_mean.shape:
            self.obs_mean = batch_mean.clone()
            self.obs_var = batch_var.clamp(min=self.obs_norm_epsilon).clone()
            self.obs_count = batch_count.clone()
            return

        delta = batch_mean - self.obs_mean
        total_count = self.obs_count + batch_count
        new_mean = self.obs_mean + delta * batch_count / total_count

        m_a = self.obs_var * self.obs_count
        m_b = batch_var * batch_count
        correction = delta.pow(2) * self.obs_count * batch_count / total_count
        new_var = (m_a + m_b + correction) / total_count

        self.obs_mean.copy_(new_mean)
        self.obs_var.copy_(new_var.clamp(min=self.obs_norm_epsilon))
        self.obs_count.copy_(total_count)

    def _normalize_obs(self, obs: torch.Tensor, update: bool = False) -> torch.Tensor:
        """Normalize observations as in the original RND implementation."""
        if not self.obs_norm:
            return obs
        if update:
            self._update_obs_rms(obs)
        obs = (obs - self.obs_mean) / torch.sqrt(self.obs_var + self.obs_norm_epsilon)
        return obs.clamp(-self.obs_clip, self.obs_clip)

    def compute_intrinsic_reward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return per-sample RND prediction error as intrinsic reward.

        Args:
            obs: Observation batch with shape ``(B, *obs_shape)``.

        Returns:
            Tensor of shape ``(B,)`` containing mean squared prediction error.
        """
        obs = self._normalize_obs(obs, update=not torch.is_grad_enabled())
        with torch.no_grad():
            target_features = self.target_network(obs)
            pred_features = self.predictor_network(obs)
        reward = (pred_features - target_features).pow(2).mean(dim=1)
        return reward

    def compute_loss(self, obs: torch.Tensor) -> torch.Tensor:
        """Return predictor MSE loss used to train RND.

        The target branch is evaluated without gradients. The predictor branch
        remains differentiable so optimizer updates only predictor parameters.
        """
        obs = self._normalize_obs(obs, update=False)
        with torch.no_grad():
            target_features = self.target_network(obs)
        pred_features = self.predictor_network(obs)
        return F.mse_loss(pred_features, target_features)

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor, next_obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """PPO-compatible curiosity interface.

        ``action`` is accepted for compatibility with ICM modules but is unused
        by RND. The next observation is used as the novelty target, matching the
        intrinsic reward augmentation point in the rollout collector.
        """
        del obs, action
        intrinsic_reward = self.compute_intrinsic_reward(next_obs)
        rnd_loss = self.compute_loss(next_obs)
        info = {
            "rnd_loss": rnd_loss.item(),
            "icm_loss": rnd_loss.item(),
            "intrinsic_reward_mean": intrinsic_reward.detach().mean().item(),
        }
        return intrinsic_reward.detach(), rnd_loss, info
