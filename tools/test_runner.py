"""
TestRunner: runs pytest-style test suites against agent-generated solutions
and returns a pass_rate in [0, 1] as part of the verifiable reward signal.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path


class TestRunner:
    """
    Executes a test suite against a solution and returns structured results.
    Uses pytest under the hood with JSON output capture.
    """

    def __init__(self, timeout: int = 30):
        self.timeout = timeout

    def run(
        self,
        solution_code: str,
        test_code: str,
    ) -> dict:
        """
        Run test_code against solution_code.

        Returns:
            {
                "pass_rate": float,       # 0.0 – 1.0
                "passed": int,
                "failed": int,
                "errors": int,
                "total": int,
                "details": list[dict],
                "output": str,
            }
        """
        if not solution_code or not test_code:
            return self._empty_result()

        with tempfile.TemporaryDirectory(prefix="grpo_test_") as tmpdir:
            solution_file = Path(tmpdir) / "solution.py"
            test_file = Path(tmpdir) / "test_solution.py"
            conftest_file = Path(tmpdir) / "conftest.py"

            solution_file.write_text(solution_code)

            # Inject solution import into test file
            full_test = (
                "from solution import *\n"
                "import pytest\n\n"
                + test_code
            )
            test_file.write_text(full_test)

            # Minimal conftest to suppress warnings
            conftest_file.write_text(
                "import warnings\n"
                "warnings.filterwarnings('ignore')\n"
            )

            try:
                result = subprocess.run(
                    [
                        sys.executable, "-m", "pytest",
                        str(test_file),
                        "--tb=short",
                        "-q",
                        "--no-header",
                        f"--rootdir={tmpdir}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    cwd=tmpdir,
                )

                return self._parse_pytest_output(result.stdout + result.stderr)

            except subprocess.TimeoutExpired:
                return {
                    "pass_rate": 0.0,
                    "passed": 0,
                    "failed": 0,
                    "errors": 1,
                    "total": 1,
                    "details": [{"name": "timeout", "status": "error"}],
                    "output": f"Test suite timed out after {self.timeout}s",
                }
            except Exception as e:
                return self._error_result(str(e))

    @staticmethod
    def _parse_pytest_output(output: str) -> dict:
        """Parse pytest stdout to extract pass/fail counts."""
        passed = failed = errors = 0
        details = []

        for line in output.splitlines():
            line_stripped = line.strip()
            if " PASSED" in line_stripped:
                name = line_stripped.split(" PASSED")[0].strip()
                details.append({"name": name, "status": "passed"})
                passed += 1
            elif " FAILED" in line_stripped:
                name = line_stripped.split(" FAILED")[0].strip()
                details.append({"name": name, "status": "failed"})
                failed += 1
            elif " ERROR" in line_stripped:
                name = line_stripped.split(" ERROR")[0].strip()
                details.append({"name": name, "status": "error"})
                errors += 1

        # Fallback: parse summary line "X passed, Y failed"
        if passed == 0 and failed == 0 and errors == 0:
            import re
            summary_match = re.search(
                r"(\d+) passed(?:.*?(\d+) failed)?(?:.*?(\d+) error)?",
                output,
            )
            if summary_match:
                passed = int(summary_match.group(1) or 0)
                failed = int(summary_match.group(2) or 0)
                errors = int(summary_match.group(3) or 0)

        total = passed + failed + errors
        pass_rate = passed / total if total > 0 else 0.0

        return {
            "pass_rate": pass_rate,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "total": total,
            "details": details,
            "output": output[:2000],  # truncate for logging
        }

    @staticmethod
    def _empty_result() -> dict:
        return {
            "pass_rate": 0.0,
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "total": 0,
            "details": [],
            "output": "No test code provided",
        }

    @staticmethod
    def _error_result(msg: str) -> dict:
        return {
            "pass_rate": 0.0,
            "passed": 0,
            "failed": 0,
            "errors": 1,
            "total": 1,
            "details": [{"name": "runner_error", "status": "error", "msg": msg}],
            "output": msg,
        }
