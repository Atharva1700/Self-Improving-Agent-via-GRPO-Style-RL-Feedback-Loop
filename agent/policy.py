"""
ToolRoutingPolicy: lightweight neural network that maps task embeddings
to probability distributions over (strategy, tool) pairs.

This is the "policy" π_θ that gets updated via GRPO-style policy gradient.
It wraps the frozen LLM — the LLM's behaviour is conditioned on the strategy
and tool sequence that this policy selects.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ToolRoutingPolicy(nn.Module):
    """
    Maps a task embedding to:
      • strategy_logits  — which prompt strategy to use (Categorical)
      • tool_logits      — soft preference over tool types (Categorical)

    Architecture: 3-layer MLP with LayerNorm and residual connections.
    Kept deliberately small so that gradient updates are fast and stable.

                 [task_embedding: D]
                         │
                    Linear(D → H)
                    LayerNorm, ReLU, Dropout
                         │
                    Linear(H → H)  ←── residual
                    LayerNorm, ReLU, Dropout
                         │
              ┌──────────┴──────────┐
         Linear(H→S)          Linear(H→T)
         strategy_logits      tool_logits
    """

    def __init__(
        self,
        embedding_dim: int = 1536,
        hidden_dim: int = 256,
        num_strategies: int = 6,
        num_tools: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_strategies = num_strategies
        self.num_tools = num_tools

        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Residual block
        self.res_block = ResidualBlock(hidden_dim, dropout)

        # Strategy head
        self.strategy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_strategies),
        )

        # Tool routing head
        self.tool_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_tools),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self, task_embedding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            task_embedding: (batch, embedding_dim)
        Returns:
            strategy_logits: (batch, num_strategies)
            tool_logits:     (batch, num_tools)
        """
        h = self.encoder(task_embedding)
        h = self.res_block(h)
        return self.strategy_head(h), self.tool_head(h)

    def get_distributions(
        self, task_embedding: torch.Tensor
    ) -> tuple[torch.distributions.Categorical, torch.distributions.Categorical]:
        """Return Categorical distributions over strategies and tools."""
        strat_logits, tool_logits = self.forward(task_embedding)
        return (
            torch.distributions.Categorical(logits=strat_logits),
            torch.distributions.Categorical(logits=tool_logits),
        )

    def log_prob(
        self,
        task_embedding: torch.Tensor,
        strategy_idx: torch.Tensor,
        tool_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Log probability of a joint (strategy, tool) action."""
        strat_dist, tool_dist = self.get_distributions(task_embedding)
        return strat_dist.log_prob(strategy_idx) + tool_dist.log_prob(tool_idx)

    def entropy(self, task_embedding: torch.Tensor) -> torch.Tensor:
        """Joint entropy for exploration bonus."""
        strat_dist, tool_dist = self.get_distributions(task_embedding)
        return strat_dist.entropy() + tool_dist.entropy()

    def extra_repr(self) -> str:
        return (
            f"embedding_dim={self.embedding_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"num_strategies={self.num_strategies}, "
            f"num_tools={self.num_tools}"
        )


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))
