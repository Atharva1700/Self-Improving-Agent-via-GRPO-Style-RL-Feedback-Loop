"""Tests for verifiable reward computation."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from rl.reward import compute_reward, shape_reward, RewardBreakdown
from tools.code_executor import CodeExecutor
from tools.test_runner import TestRunner


REWARD_CONFIG = {
    "correctness_weight": 0.60,
    "efficiency_weight": 0.20,
    "test_pass_weight": 0.20,
    "timeout_seconds": 5,
    "max_steps_for_efficiency": 8,
}


@pytest.fixture
def code_executor():
    return CodeExecutor(timeout=5)


@pytest.fixture
def test_runner():
    return TestRunner(timeout=15)


@pytest.fixture
def simple_task():
    return {
        "id": "TEST_001",
        "description": "Sum a list",
        "expected_output": "15",
        "test_code": """
def test_sum():
    assert sum_list([1,2,3,4,5]) == 15

def test_empty():
    assert sum_list([]) == 0
""",
    }


class TestComputeReward:
    def test_correct_solution_high_reward(self, simple_task, code_executor, test_runner):
        code = "def sum_list(nums):\n    return sum(nums)\nprint(sum_list([1,2,3,4,5]))"
        reward, success, breakdown = compute_reward(
            task=simple_task,
            final_code=code,
            tool_sequence=["code_executor"],
            steps=2,
            code_executor=code_executor,
            test_runner=test_runner,
            reward_config=REWARD_CONFIG,
        )
        # Test pass rate is 1.0 → reward should be meaningful
        assert reward > 0.3
        assert breakdown.test_pass_rate == 1.0

    def test_empty_code_zero_reward(self, simple_task, code_executor, test_runner):
        reward, success, breakdown = compute_reward(
            task=simple_task,
            final_code="",
            tool_sequence=[],
            steps=8,
            code_executor=code_executor,
            test_runner=test_runner,
            reward_config=REWARD_CONFIG,
        )
        assert reward == 0.0
        assert success is False

    def test_reward_in_unit_interval(self, simple_task, code_executor, test_runner):
        code = "def sum_list(nums):\n    return sum(nums)"
        reward, _, _ = compute_reward(
            task=simple_task,
            final_code=code,
            tool_sequence=[],
            steps=1,
            code_executor=code_executor,
            test_runner=test_runner,
            reward_config=REWARD_CONFIG,
        )
        assert 0.0 <= reward <= 1.0

    def test_fewer_steps_higher_efficiency(self, simple_task, code_executor, test_runner):
        code = "def sum_list(nums):\n    return sum(nums)"
        _, _, bd_few = compute_reward(
            task=simple_task, final_code=code, tool_sequence=[],
            steps=1, code_executor=code_executor, test_runner=test_runner,
            reward_config=REWARD_CONFIG,
        )
        _, _, bd_many = compute_reward(
            task=simple_task, final_code=code, tool_sequence=[],
            steps=7, code_executor=code_executor, test_runner=test_runner,
            reward_config=REWARD_CONFIG,
        )
        assert bd_few.efficiency_score > bd_many.efficiency_score


class TestShapeReward:
    def test_above_baseline_positive(self):
        shaped, _ = shape_reward(raw_reward=0.8, baseline=0.5)
        assert shaped > 0

    def test_below_baseline_negative(self):
        shaped, _ = shape_reward(raw_reward=0.2, baseline=0.5)
        assert shaped < 0

    def test_baseline_updates(self):
        _, new_baseline = shape_reward(raw_reward=1.0, baseline=0.0, momentum=0.9)
        assert new_baseline > 0.0
        assert new_baseline < 1.0


class TestCodeExecutor:
    def test_simple_execution(self):
        executor = CodeExecutor(timeout=5)
        result = executor.execute("print(2 + 2)", expected_output="4")
        assert result["success"] is True
        assert result["output_matches_expected"] is True

    def test_syntax_error(self):
        executor = CodeExecutor(timeout=5)
        result = executor.execute("def broken(:\n    pass")
        assert result["success"] is False

    def test_timeout(self):
        executor = CodeExecutor(timeout=1)
        result = executor.execute("import time; time.sleep(5)")
        assert result["success"] is False
        assert result.get("is_timeout") is True


class TestTestRunner:
    def test_passing_tests(self):
        runner = TestRunner(timeout=15)
        solution = "def add(a, b):\n    return a + b"
        tests = "def test_add():\n    assert add(1, 2) == 3\n\ndef test_add_negative():\n    assert add(-1, 1) == 0"
        result = runner.run(solution, tests)
        assert result["pass_rate"] == 1.0
        assert result["passed"] == 2

    def test_failing_tests(self):
        runner = TestRunner(timeout=15)
        solution = "def add(a, b):\n    return a - b"  # wrong implementation
        tests = "def test_add():\n    assert add(1, 2) == 3"
        result = runner.run(solution, tests)
        assert result["pass_rate"] == 0.0

    def test_empty_inputs(self):
        runner = TestRunner()
        result = runner.run("", "")
        assert result["pass_rate"] == 0.0
