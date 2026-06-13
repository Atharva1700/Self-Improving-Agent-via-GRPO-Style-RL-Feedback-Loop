"""Tests for ToolRoutingPolicy and StrategyLibrary."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
import torch

from agent.policy import ToolRoutingPolicy, ResidualBlock
from agent.strategies import StrategyLibrary


class TestToolRoutingPolicy:
    @pytest.fixture
    def policy(self):
        return ToolRoutingPolicy(
            embedding_dim=64,  # small for testing
            hidden_dim=32,
            num_strategies=4,
            num_tools=3,
            dropout=0.0,
        )

    def test_forward_output_shapes(self, policy):
        x = torch.randn(1, 64)
        strat_logits, tool_logits = policy(x)
        assert strat_logits.shape == (1, 4)
        assert tool_logits.shape == (1, 3)

    def test_batch_forward(self, policy):
        x = torch.randn(8, 64)
        strat_logits, tool_logits = policy(x)
        assert strat_logits.shape == (8, 4)
        assert tool_logits.shape == (8, 3)

    def test_distributions_valid(self, policy):
        x = torch.randn(1, 64)
        strat_dist, tool_dist = policy.get_distributions(x)
        # Probabilities should sum to 1
        strat_probs = strat_dist.probs
        assert abs(strat_probs.sum().item() - 1.0) < 1e-5

    def test_entropy_positive(self, policy):
        x = torch.randn(1, 64)
        entropy = policy.entropy(x)
        assert entropy.item() > 0

    def test_gradients_flow(self, policy):
        x = torch.randn(1, 64)
        strat_logits, _ = policy(x)
        loss = strat_logits.sum()
        loss.backward()
        for param in policy.parameters():
            if param.requires_grad and param.grad is not None:
                return  # found at least one gradient
        pytest.fail("No gradients found in policy parameters")

    def test_parameter_count_reasonable(self, policy):
        n_params = sum(p.numel() for p in policy.parameters())
        assert n_params < 100_000  # should be lightweight


class TestResidualBlock:
    def test_output_shape_preserved(self):
        block = ResidualBlock(dim=64, dropout=0.0)
        x = torch.randn(4, 64)
        out = block(x)
        assert out.shape == x.shape

    def test_residual_connection(self):
        block = ResidualBlock(dim=32, dropout=0.0)
        x = torch.randn(2, 32)
        # output should not be identical to input (there's a transformation)
        out = block(x)
        assert not torch.allclose(out, x, atol=1e-3)


class TestStrategyLibrary:
    @pytest.fixture
    def lib(self):
        return StrategyLibrary()

    def test_len(self, lib):
        assert len(lib) == 6

    def test_get_returns_strategy(self, lib):
        s = lib.get(0)
        assert s is not None
        assert hasattr(s, "name")
        assert hasattr(s, "system_prompt")

    def test_weights_sum_to_one(self, lib):
        assert abs(lib.get_weights().sum() - 1.0) < 1e-6

    def test_update_weights_persists(self, lib):
        new_w = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
        new_w /= new_w.sum()
        lib.update_weights(new_w)
        # After EMA update, dominant weight should still be strategy 0
        assert lib.get_weights()[0] > lib.get_weights()[1]

    def test_set_get_weights_roundtrip(self, lib):
        w = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
        lib.set_weights(w)
        np.testing.assert_allclose(lib.get_weights(), w, atol=1e-6)

    def test_format_task(self, lib):
        task = {
            "description": "Sum a list",
            "function_signature": "def f(nums): ...",
            "examples": [{"input": "[1,2]", "output": "3"}],
        }
        for i in range(len(lib)):
            formatted = lib.get(i).format_task(task)
            assert "Sum a list" in formatted
            assert len(formatted) > 20

    def test_sample_strategy_valid(self, lib):
        s = lib.sample_strategy()
        assert 0 <= s.idx < len(lib)

    def test_summary_contains_all_strategies(self, lib):
        summary = lib.summary()
        for i in range(len(lib)):
            assert str(lib.get(i).name) in summary
