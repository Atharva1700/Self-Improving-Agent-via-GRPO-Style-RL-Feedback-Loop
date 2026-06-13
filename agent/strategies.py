"""
StrategyLibrary: collection of prompt strategies whose selection weights
are evolved by the GRPO policy gradient update.

Each strategy is a different way to prompt the LLM — different CoT formats,
decomposition patterns, tool-use hints. The policy learns which strategy
works best for which task type.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PromptStrategy:
    """A named prompting strategy with a system prompt and task formatter."""
    idx: int
    name: str
    description: str
    system_prompt: str
    _format_template: str

    def format_task(self, task: dict) -> str:
        desc = task.get("description", "")
        sig = task.get("function_signature", "")
        examples = task.get("examples", [])
        examples_str = "\n".join(
            f"  Input: {e['input']}  →  Output: {e['output']}"
            for e in examples[:3]
        )
        return self._format_template.format(
            description=desc,
            function_signature=sig,
            examples=examples_str or "None provided",
        )


_STRATEGIES = [
    PromptStrategy(
        idx=0,
        name="chain_of_thought",
        description="Step-by-step reasoning before writing code",
        system_prompt=(
            "You are an expert Python programmer. Before writing any code, "
            "think step-by-step about the algorithm. Show your reasoning explicitly "
            "using <think>...</think> tags, then produce the final code in a Python "
            "code block. Use the code_executor tool to verify your solution."
        ),
        _format_template=(
            "Task: {description}\n\n"
            "Function signature:\n```python\n{function_signature}\n```\n\n"
            "Examples:\n{examples}\n\n"
            "Think step by step, then implement and test."
        ),
    ),
    PromptStrategy(
        idx=1,
        name="test_driven",
        description="Write tests first, then implement to pass them",
        system_prompt=(
            "You are a test-driven Python developer. "
            "First use run_tests to write and run test cases. "
            "Then implement the solution until all tests pass. "
            "Focus on edge cases and correctness."
        ),
        _format_template=(
            "Implement this function using TDD:\n\n"
            "{description}\n\n"
            "Signature: {function_signature}\n"
            "Examples: {examples}\n\n"
            "Step 1: Write tests. Step 2: Run them (they should fail). "
            "Step 3: Implement. Step 4: Run again until all pass."
        ),
    ),
    PromptStrategy(
        idx=2,
        name="decompose_conquer",
        description="Break task into subtasks, solve each independently",
        system_prompt=(
            "You are an algorithmic problem solver. "
            "Decompose complex tasks into independent subtasks. "
            "Solve each subtask with a helper function, then combine. "
            "Use code_executor after each subtask to validate it works."
        ),
        _format_template=(
            "Decompose and solve:\n\n"
            "Problem: {description}\n"
            "Interface: {function_signature}\n"
            "Test cases: {examples}\n\n"
            "Identify subtasks → implement helpers → integrate → test."
        ),
    ),
    PromptStrategy(
        idx=3,
        name="iterative_refinement",
        description="Write naive solution, profile, then optimise",
        system_prompt=(
            "You are a performance-oriented Python engineer. "
            "First write a correct naive solution. Execute and verify it. "
            "Then analyse its complexity and identify bottlenecks. "
            "Iteratively optimise until you achieve good performance."
        ),
        _format_template=(
            "Implement efficiently:\n\n"
            "{description}\n"
            "Signature: {function_signature}\n"
            "Examples: {examples}\n\n"
            "Phase 1: Naive correct solution. "
            "Phase 2: Profile. Phase 3: Optimise."
        ),
    ),
    PromptStrategy(
        idx=4,
        name="search_augmented",
        description="Search for relevant algorithms/libraries before coding",
        system_prompt=(
            "You are a resourceful Python developer. "
            "When facing algorithmic challenges, first search for relevant "
            "algorithms, standard library functions, or known patterns. "
            "Then implement using the best approach you found."
        ),
        _format_template=(
            "Research and implement:\n\n"
            "{description}\n"
            "Signature: {function_signature}\n"
            "Examples: {examples}\n\n"
            "First: search for relevant algorithms or Python idioms. "
            "Then: implement the best approach."
        ),
    ),
    PromptStrategy(
        idx=5,
        name="direct_implementation",
        description="Direct, no-frills implementation with immediate testing",
        system_prompt=(
            "You are a pragmatic Python programmer. "
            "Implement the solution directly and efficiently. "
            "Write clean, idiomatic Python. Execute immediately to verify."
        ),
        _format_template=(
            "{description}\n\n"
            "```python\n{function_signature}\n```\n\n"
            "Examples: {examples}\n\n"
            "Implement and execute."
        ),
    ),
]


class StrategyLibrary:
    """
    Manages the collection of prompt strategies and their selection weights.
    Weights are updated by the GRPO policy (converted from strategy logits).
    """

    def __init__(self):
        self._strategies = _STRATEGIES
        self._weights = np.ones(len(_STRATEGIES)) / len(_STRATEGIES)

    def __len__(self) -> int:
        return len(self._strategies)

    def get(self, idx: int) -> PromptStrategy:
        return self._strategies[idx]

    def get_weights(self) -> np.ndarray:
        return self._weights.copy()

    def set_weights(self, weights: np.ndarray) -> None:
        self._weights = np.array(weights)

    def update_weights(self, new_weights: np.ndarray) -> None:
        """EMA update — blend policy-derived weights with current."""
        alpha = 0.3  # blend factor
        self._weights = (1 - alpha) * self._weights + alpha * new_weights
        self._weights /= self._weights.sum()

    def sample_strategy(self) -> PromptStrategy:
        """Sample a strategy according to current weights."""
        idx = np.random.choice(len(self._strategies), p=self._weights)
        return self._strategies[idx]

    def summary(self) -> str:
        lines = ["Strategy weights:"]
        for s, w in zip(self._strategies, self._weights):
            bar = "█" * int(w * 40)
            lines.append(f"  [{s.idx}] {s.name:<25} {w:.3f}  {bar}")
        return "\n".join(lines)
