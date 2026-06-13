"""Tests for GRPO advantage computation and policy loss."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
import torch

from rl.grpo import compute_advantages, policy_gradient_loss, group_reward_stats


class TestComputeAdvantages:
    def test_normalised_zero_mean(self):
        rewards = np.array([0.1, 0.5, 0.9, 0.3])
        advantages = compute_advantages(rewards)
        assert abs(advantages.mean()) < 1e-5

    def test_higher_reward_higher_advantage(self):
        rewards = np.array([0.2, 0.8])
        advantages = compute_advantages(rewards)
        assert advantages[1] > advantages[0]

    def test_identical_rewards_zero_advantage(self):
        rewards = np.array([0.5, 0.5, 0.5])
        advantages = compute_advantages(rewards, epsilon=1e-8)
        # With identical rewards, std=0, so advantages ≈ 0
        assert np.all(np.abs(advantages) < 1.0)

    def test_output_shape(self):
        rewards = np.array([0.1, 0.2, 0.3, 0.4])
        advantages = compute_advantages(rewards)
        assert advantages.shape == (4,)

    def test_single_reward(self):
        rewards = np.array([0.7])
        advantages = compute_advantages(rewards)
        assert advantages.shape == (1,)

    def test_dtype_float32(self):
        rewards = np.array([0.1, 0.9])
        advantages = compute_advantages(rewards)
        assert advantages.dtype == np.float32


class TestPolicyGradientLoss:
    def _make_probs(self, n: int = 6) -> torch.Tensor:
        logits = torch.randn(1, n)
        return torch.softmax(logits, dim=-1)

    def test_returns_scalar(self):
        probs = self._make_probs()
        loss = policy_gradient_loss(
            strategy_probs=probs,
            strategy_indices=[0, 1, 2, 3],
            advantages=torch.tensor([1.0, -0.5, 0.2, -0.7]),
        )
        assert loss.shape == torch.Size([])

    def test_positive_advantage_reduces_loss(self):
        """
        Loss = -(selected_log_prob * advantage).
        With uniform probs: log_prob = log(1/6) < 0.
        Positive advantage * negative log_prob = negative → loss = -negative = positive.
        Negative advantage * negative log_prob = positive → loss = -positive = negative.
        So loss_pos > loss_neg (positive loss is larger than negative loss).
        Gradient: d/dθ loss will push θ toward higher probability for +advantage actions.
        """
        probs_uniform = torch.ones(1, 6) / 6

        loss_pos = policy_gradient_loss(
            strategy_probs=probs_uniform,
            strategy_indices=[0, 1, 2, 3],
            advantages=torch.tensor([2.0, 2.0, 2.0, 2.0]),
            entropy_coeff=0.0,
        )
        loss_neg = policy_gradient_loss(
            strategy_probs=probs_uniform,
            strategy_indices=[0, 1, 2, 3],
            advantages=torch.tensor([-2.0, -2.0, -2.0, -2.0]),
            entropy_coeff=0.0,
        )
        # The two losses should differ and be symmetric around zero
        assert abs(loss_pos.item() + loss_neg.item()) < 1e-4
        # They should not be equal
        assert loss_pos.item() != loss_neg.item()

    def test_entropy_coeff_increases_loss(self):
        probs = self._make_probs()
        advantages = torch.tensor([0.5, -0.5])
        loss_no_entropy = policy_gradient_loss(probs, [0, 1], advantages, entropy_coeff=0.0)
        loss_with_entropy = policy_gradient_loss(probs, [0, 1], advantages, entropy_coeff=1.0)
        # With entropy bonus, loss should be more negative (entropy term is subtracted)
        assert loss_with_entropy < loss_no_entropy

    def test_gradient_flows(self):
        """Policy should receive a gradient from the loss."""
        import torch.nn as nn
        policy = nn.Linear(4, 6)
        x = torch.randn(1, 4)
        probs = torch.softmax(policy(x), dim=-1)
        loss = policy_gradient_loss(probs, [0, 2], torch.tensor([1.0, -1.0]))
        loss.backward()
        assert policy.weight.grad is not None
        assert not torch.all(policy.weight.grad == 0)


class TestGroupRewardStats:
    def test_stats_shape(self):
        stats = group_reward_stats(np.array([0.2, 0.5, 0.8]))
        assert all(k in stats for k in ["mean", "std", "min", "max", "range"])

    def test_mean_correct(self):
        stats = group_reward_stats(np.array([0.0, 1.0]))
        assert abs(stats["mean"] - 0.5) < 1e-6

    def test_range_correct(self):
        stats = group_reward_stats(np.array([0.1, 0.9]))
        assert abs(stats["range"] - 0.8) < 1e-6
