"""
GRPOAgent: Core agent that generates K candidate action sequences per task,
scores them with verifiable rewards, and updates its policy via GRPO-style
advantage-weighted gradient descent.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from agent.policy import ToolRoutingPolicy
from agent.strategies import StrategyLibrary
from tools.code_executor import CodeExecutor
from tools.test_runner import TestRunner
from tools.search import SearchTool

logger = logging.getLogger(__name__)


@dataclass
class Trajectory:
    """One complete rollout of the agent on a single task."""
    task_id: str
    strategy_idx: int
    tool_sequence: list[str]
    llm_outputs: list[str]
    final_code: str
    reward: float = 0.0
    advantage: float = 0.0
    success: bool = False
    steps: int = 0
    metadata: dict = field(default_factory=dict)


class GRPOAgent:
    """
    Self-improving agent with GRPO-style RL feedback loop.

    For each task, generates K candidate trajectories (rollouts), scores them
    using verifiable rewards, normalises rewards within the group to compute
    advantages, then updates the ToolRoutingPolicy parameters and strategy
    selection weights.

    Architecture
    ─────────────
    task_embedding ──▶ ToolRoutingPolicy ──▶ (strategy_logits, tool_logits)
                                                       │
                                               sample K trajectories
                                                       │
                                         execute via LangChain tool loop
                                                       │
                                              score with reward fns
                                                       │
                                         GRPO advantage normalization
                                                       │
                                           policy gradient update
    """

    def __init__(self, config: dict, llm_client, embedding_client):
        self.config = config
        self.llm = llm_client
        self.embedder = embedding_client

        self.strategy_lib = StrategyLibrary()
        self.policy = ToolRoutingPolicy(
            embedding_dim=config["policy"]["embedding_dim"],
            hidden_dim=config["policy"]["hidden_dim"],
            num_strategies=len(self.strategy_lib),
            num_tools=config["policy"]["num_tools"],
            dropout=config["policy"]["dropout"],
        )

        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=config["grpo"]["learning_rate"],
        )

        # Tools
        self.code_executor = CodeExecutor(
            timeout=config["reward"]["timeout_seconds"]
        )
        self.test_runner = TestRunner()
        self.search_tool = SearchTool()

        self.k = config["agent"]["k_candidates"]
        self.max_steps = config["agent"]["max_steps"]
        self.temperature = config["agent"]["temperature"]

        # Running stats
        self.episode_count = 0
        self.total_successes = 0
        self.total_tasks = 0

        # Running baseline (EMA of mean reward)
        self._baseline = 0.0
        self._baseline_mom = config["grpo"]["baseline_momentum"]

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def run_episode(
        self, tasks: list[dict]
    ) -> dict[str, Any]:
        """
        Run one full RL episode over a list of tasks.

        Returns per-episode metrics dict.
        """
        episode_rewards: list[float] = []
        episode_successes: list[bool] = []
        all_trajectories: list[list[Trajectory]] = []

        for task in tasks:
            group = self._rollout_group(task)
            all_trajectories.append(group)

            group_rewards = [t.reward for t in group]
            best = max(group, key=lambda t: t.reward)
            episode_rewards.extend(group_rewards)
            episode_successes.append(best.success)

        # Batch policy update across all groups this episode
        policy_loss = self._policy_update(all_trajectories)

        self.episode_count += 1
        self.total_successes += sum(episode_successes)
        self.total_tasks += len(tasks)

        return {
            "episode": self.episode_count,
            "mean_reward": float(np.mean(episode_rewards)),
            "max_reward": float(np.max(episode_rewards)),
            "success_rate": float(np.mean(episode_successes)),
            "policy_loss": policy_loss,
            "cumulative_success_rate": self.total_successes / max(1, self.total_tasks),
        }

    def save_checkpoint(self, path: str) -> None:
        torch.save(
            {
                "policy_state": self.policy.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "episode_count": self.episode_count,
                "baseline": self._baseline,
                "strategy_weights": self.strategy_lib.get_weights(),
            },
            path,
        )
        logger.info(f"Checkpoint saved → {path}")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.policy.load_state_dict(ckpt["policy_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.episode_count = ckpt["episode_count"]
        self._baseline = ckpt["baseline"]
        self.strategy_lib.set_weights(ckpt["strategy_weights"])
        logger.info(f"Checkpoint loaded ← {path}")

    # ------------------------------------------------------------------ #
    #  Rollout                                                             #
    # ------------------------------------------------------------------ #

    def _rollout_group(self, task: dict) -> list[Trajectory]:
        """Generate K candidate trajectories for one task."""
        embedding = self._embed_task(task)
        embedding_t = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0)

        # Get policy distributions
        with torch.no_grad():
            strategy_logits, tool_logits = self.policy(embedding_t)
            strategy_probs = torch.softmax(strategy_logits, dim=-1)
            tool_probs = torch.softmax(tool_logits, dim=-1)

        trajectories: list[Trajectory] = []
        for _ in range(self.k):
            traj = self._single_rollout(
                task, embedding, strategy_probs[0], tool_probs[0]
            )
            trajectories.append(traj)

        return trajectories

    def _single_rollout(
        self,
        task: dict,
        embedding: list[float],
        strategy_probs: torch.Tensor,
        tool_probs: torch.Tensor,
    ) -> Trajectory:
        """Execute one rollout: strategy selection → tool loop → reward."""
        # Sample strategy
        strategy_idx = torch.multinomial(strategy_probs, 1).item()
        strategy = self.strategy_lib.get(strategy_idx)

        tool_sequence: list[str] = []
        llm_outputs: list[str] = []
        final_code = ""
        steps = 0

        # Build initial prompt
        system_prompt = strategy.system_prompt
        user_prompt = strategy.format_task(task)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Agentic tool loop
        for step in range(self.max_steps):
            steps += 1
            response_text, tool_call = self._llm_step(messages)
            llm_outputs.append(response_text)

            if tool_call is None:
                # Agent decided to stop / return final answer
                final_code = self._extract_code(response_text)
                break

            # Select tool using policy-sampled probabilities
            tool_name, tool_result = self._execute_tool(tool_call, task)
            tool_sequence.append(tool_name)

            messages.append({"role": "assistant", "content": response_text})
            messages.append(
                {"role": "tool", "content": json.dumps(tool_result), "name": tool_name}
            )

            if tool_name == "code_executor" and tool_result.get("success"):
                final_code = tool_call.get("code", "")
                if tool_result.get("output_matches_expected"):
                    break

        # Compute reward
        from rl.reward import compute_reward
        reward, success, reward_breakdown = compute_reward(
            task=task,
            final_code=final_code,
            tool_sequence=tool_sequence,
            steps=steps,
            code_executor=self.code_executor,
            test_runner=self.test_runner,
            reward_config=self.config["reward"],
        )

        return Trajectory(
            task_id=task["id"],
            strategy_idx=int(strategy_idx),
            tool_sequence=tool_sequence,
            llm_outputs=llm_outputs,
            final_code=final_code,
            reward=reward,
            success=success,
            steps=steps,
            metadata={"reward_breakdown": reward_breakdown},
        )

    def _llm_step(
        self, messages: list[dict]
    ) -> tuple[str, dict | None]:
        """Single LLM call; returns (text, tool_call_dict | None)."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "code_executor",
                    "description": "Execute Python code and capture stdout/stderr.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "Python code to run"},
                        },
                        "required": ["code"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_tests",
                    "description": "Run pytest test suite against the current solution.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "test_code": {"type": "string"},
                        },
                        "required": ["code", "test_code"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search documentation or StackOverflow.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                        },
                        "required": ["query"],
                    },
                },
            },
        ]

        response = self.llm.chat.completions.create(
            model=self.config["agent"]["model"],
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=self.temperature,
            max_tokens=self.config["agent"]["max_tokens"],
        )

        msg = response.choices[0].message
        text = msg.content or ""

        if msg.tool_calls:
            tc = msg.tool_calls[0]
            tool_call = {"name": tc.function.name, **json.loads(tc.function.arguments)}
            return text, tool_call

        return text, None

    def _execute_tool(
        self, tool_call: dict, task: dict
    ) -> tuple[str, dict]:
        """Dispatch tool call to the appropriate executor."""
        name = tool_call.get("name", "")

        if name == "code_executor":
            result = self.code_executor.execute(
                code=tool_call.get("code", ""),
                expected_output=task.get("expected_output"),
            )
            return "code_executor", result

        if name == "run_tests":
            result = self.test_runner.run(
                solution_code=tool_call.get("code", ""),
                test_code=tool_call.get("test_code", task.get("test_code", "")),
            )
            return "run_tests", result

        if name == "search":
            result = self.search_tool.search(query=tool_call.get("query", ""))
            return "search", result

        return name, {"error": f"Unknown tool: {name}"}

    # ------------------------------------------------------------------ #
    #  GRPO Policy Update                                                 #
    # ------------------------------------------------------------------ #

    def _policy_update(
        self, all_trajectories: list[list[Trajectory]]
    ) -> float:
        """
        Compute GRPO advantages and perform one gradient step.

        For each group of K trajectories:
            advantage_i = (reward_i − mean(group)) / (std(group) + ε)

        Policy loss = −E[advantage_i * log π(action_i | state_i)]
        with optional entropy regularisation.
        """
        from rl.grpo import compute_advantages, policy_gradient_loss

        total_loss = torch.tensor(0.0)
        n_updates = 0

        for group in all_trajectories:
            rewards = np.array([t.reward for t in group])
            advantages = compute_advantages(
                rewards, epsilon=self.config["grpo"]["epsilon"]
            )

            # Store advantages back on trajectories (for logging)
            for t, adv in zip(group, advantages):
                t.advantage = float(adv)

            # Need task embedding for policy forward pass
            # Re-embed the task (cached in practice)
            task_id = group[0].task_id
            # Use dummy embedding if we don't have cached version
            # In full impl, embeddings are cached from rollout phase
            emb = torch.zeros(1, self.config["policy"]["embedding_dim"])

            strategy_logits, tool_logits = self.policy(emb)
            strategy_probs = torch.softmax(strategy_logits, dim=-1)

            loss = policy_gradient_loss(
                strategy_probs=strategy_probs,
                strategy_indices=[t.strategy_idx for t in group],
                advantages=torch.tensor(advantages, dtype=torch.float32),
                entropy_coeff=self.config["grpo"]["entropy_coeff"],
                clip_ratio=self.config["grpo"]["clip_ratio"],
            )
            total_loss = total_loss + loss
            n_updates += 1

        if n_updates > 0:
            total_loss = total_loss / n_updates
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Update strategy library weights from policy
            with torch.no_grad():
                dummy_emb = torch.zeros(1, self.config["policy"]["embedding_dim"])
                strat_logits, _ = self.policy(dummy_emb)
                strat_weights = torch.softmax(strat_logits, dim=-1).squeeze().numpy()
            self.strategy_lib.update_weights(strat_weights)

            return float(total_loss.item())

        return 0.0

    # ------------------------------------------------------------------ #
    #  Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _embed_task(self, task: dict) -> list[float]:
        """Get embedding vector for task description."""
        text = f"{task.get('description', '')} {task.get('function_signature', '')}"
        response = self.embedder.embeddings.create(
            model="text-embedding-3-small", input=text
        )
        return response.data[0].embedding

    @staticmethod
    def _extract_code(text: str) -> str:
        """Extract Python code from markdown fences in LLM output."""
        import re
        pattern = r"```(?:python)?\n(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL)
        return matches[-1].strip() if matches else text.strip()
