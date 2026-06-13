"""
GRPO-style advantage computation and policy gradient loss.

Group Relative Policy Optimisation (GRPO) — as used in DeepSeek-R1 —
avoids a learned value network by normalising rewards within a group of
rollouts for the same prompt:

    A_i = (r_i − mean({r_j | j ∈ group})) / (std({r_j}) + ε)

This module implements that formulation plus the policy gradient loss
that uses those advantages to update the ToolRoutingPolicy.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def compute_advantages(
    rewards: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """
    Compute GRPO group-relative advantages.

    Args:
        rewards: array of shape (K,) containing rewards for one group
        epsilon: numerical stability term

    Returns:
        advantages: normalised advantage estimates, shape (K,)

    The advantage of trajectory i is how much better than the group average
    it was, in units of within-group standard deviation.

        A_i = (r_i − μ) / (σ + ε)

    This is identical to the formulation in the GRPO paper (Shao et al., 2024)
    applied to prompt/tool routing rather than LLM token logits.
    """
    rewards = np.array(rewards, dtype=np.float64)
    mu = rewards.mean()
    sigma = rewards.std()
    advantages = (rewards - mu) / (sigma + epsilon)
    return advantages.astype(np.float32)


def policy_gradient_loss(
    strategy_probs: torch.Tensor,
    strategy_indices: list[int],
    advantages: torch.Tensor,
    entropy_coeff: float = 0.01,
    clip_ratio: float = 0.2,
    old_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    GRPO-style policy gradient loss with optional PPO clipping.

    L = −E_i [ A_i * log π(a_i | s_i) ] − entropy_coeff * H(π)

    With PPO-style clipping (when old_probs provided):
    L = −E_i [ min(r_i * A_i, clip(r_i, 1−ε, 1+ε) * A_i) ]

    Args:
        strategy_probs: (1, num_strategies) probability distribution
        strategy_indices: list of K sampled strategy indices
        advantages: (K,) GRPO advantages
        entropy_coeff: weight on entropy bonus for exploration
        clip_ratio: PPO clipping range ε
        old_probs: (1, num_strategies) from previous policy iteration (optional)

    Returns:
        scalar loss tensor
    """
    indices_t = torch.tensor(strategy_indices, dtype=torch.long)

    # Log probs for each sampled action under current policy
    # strategy_probs: (1, S) → expand to (K, S)
    probs_expanded = strategy_probs.expand(len(strategy_indices), -1)
    log_probs = torch.log(probs_expanded + 1e-8)
    selected_log_probs = log_probs.gather(
        1, indices_t.unsqueeze(1)
    ).squeeze(1)  # (K,)

    if old_probs is not None:
        # PPO-style clipping
        old_probs_expanded = old_probs.expand(len(strategy_indices), -1)
        old_log_probs = torch.log(old_probs_expanded + 1e-8)
        old_selected = old_log_probs.gather(
            1, indices_t.unsqueeze(1)
        ).squeeze(1)

        ratio = torch.exp(selected_log_probs - old_selected.detach())
        clipped = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
        pg_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    else:
        # Vanilla policy gradient (REINFORCE with advantage baseline)
        pg_loss = -(selected_log_probs * advantages.detach()).mean()

    # Entropy bonus: H(π) = -Σ p log p
    entropy = -(strategy_probs * torch.log(strategy_probs + 1e-8)).sum(dim=-1).mean()

    return pg_loss - entropy_coeff * entropy


def compute_kl_divergence(
    current_probs: torch.Tensor,
    reference_probs: torch.Tensor,
) -> torch.Tensor:
    """
    KL divergence D_KL(current || reference) for policy regularisation.
    Keeps the evolved policy from drifting too far from the initial policy.
    """
    return F.kl_div(
        torch.log(current_probs + 1e-8),
        reference_probs,
        reduction="batchmean",
    )


def group_reward_stats(rewards: np.ndarray) -> dict[str, float]:
    """Summary statistics for a reward group (for logging)."""
    return {
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards)),
        "min": float(np.min(rewards)),
        "max": float(np.max(rewards)),
        "range": float(np.max(rewards) - np.min(rewards)),
    }
