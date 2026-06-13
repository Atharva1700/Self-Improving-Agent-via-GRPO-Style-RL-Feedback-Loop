"""
Verifiable reward functions — no LLM-as-judge.

All rewards are ground-truth verifiable: code is executed, tests are run,
performance is measured. This is essential for RL stability.

Reward = α * correctness + β * efficiency + γ * test_pass_rate
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class RewardBreakdown:
    """Detailed decomposition of the composite reward signal."""
    correctness: float        # 0 or 1 — did code produce correct output?
    test_pass_rate: float     # fraction of test cases passed
    efficiency_score: float   # normalised speed / resource efficiency
    steps_penalty: float      # penalty for using too many steps
    composite: float          # weighted composite reward in [0, 1]
    success: bool             # binary success flag


def compute_reward(
    task: dict,
    final_code: str,
    tool_sequence: list[str],
    steps: int,
    code_executor,
    test_runner,
    reward_config: dict,
) -> tuple[float, bool, RewardBreakdown]:
    """
    Compute composite verifiable reward for a trajectory.

    Args:
        task: task dict with expected_output, test_code, etc.
        final_code: the final Python code string
        tool_sequence: list of tool names called
        steps: number of steps taken
        code_executor: CodeExecutor instance
        test_runner: TestRunner instance
        reward_config: dict with weight coefficients

    Returns:
        (reward: float, success: bool, breakdown: RewardBreakdown)
    """
    alpha = reward_config.get("correctness_weight", 0.60)
    beta = reward_config.get("efficiency_weight", 0.20)
    gamma = reward_config.get("test_pass_weight", 0.20)
    max_steps = reward_config.get("max_steps_for_efficiency", 8)

    # ── 1. Correctness ──────────────────────────────────────────────────
    correctness = 0.0
    if final_code:
        exec_result = code_executor.execute(
            code=final_code,
            expected_output=task.get("expected_output"),
        )
        if exec_result.get("success") and exec_result.get("output_matches_expected"):
            correctness = 1.0
        elif exec_result.get("success"):
            # Partial credit: code ran but output didn't match perfectly
            correctness = 0.3

    # ── 2. Test pass rate ────────────────────────────────────────────────
    test_pass_rate = 0.0
    test_code = task.get("test_code", "")
    if final_code and test_code:
        test_result = test_runner.run(
            solution_code=final_code,
            test_code=test_code,
        )
        test_pass_rate = test_result.get("pass_rate", 0.0)
    elif correctness > 0:
        # No test suite — use correctness as proxy
        test_pass_rate = correctness

    # ── 3. Efficiency ────────────────────────────────────────────────────
    # Normalise steps: fewer steps = higher efficiency score
    step_fraction = min(steps / max_steps, 1.0)
    efficiency_score = 1.0 - step_fraction  # 1.0 at 0 steps, 0 at max_steps

    # Bonus for not using search (more self-sufficient)
    if "search" not in tool_sequence:
        efficiency_score = min(1.0, efficiency_score + 0.1)

    # ── 4. Steps penalty ─────────────────────────────────────────────────
    steps_penalty = max(0.0, (steps - max_steps // 2) / max_steps)

    # ── 5. Composite ─────────────────────────────────────────────────────
    composite = (
        alpha * correctness
        + beta * efficiency_score
        + gamma * test_pass_rate
        - 0.05 * steps_penalty  # small penalty for excessive steps
    )
    composite = float(np.clip(composite, 0.0, 1.0))

    success = correctness == 1.0 and test_pass_rate >= 0.8

    breakdown = RewardBreakdown(
        correctness=correctness,
        test_pass_rate=test_pass_rate,
        efficiency_score=efficiency_score,
        steps_penalty=steps_penalty,
        composite=composite,
        success=success,
    )

    return composite, success, breakdown


def shape_reward(
    raw_reward: float,
    baseline: float,
    momentum: float = 0.9,
) -> tuple[float, float]:
    """
    Subtract a running EMA baseline from the reward (variance reduction).

    Returns (shaped_reward, updated_baseline).
    """
    shaped = raw_reward - baseline
    new_baseline = momentum * baseline + (1 - momentum) * raw_reward
    return shaped, new_baseline
