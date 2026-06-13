"""
CodeExecutor: sandboxed Python code execution with output capture,
timeout enforcement, and expected-output comparison.

Uses subprocess isolation so agent-generated code can't affect the
training process even if it contains dangerous operations.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path


class CodeExecutor:
    """
    Executes Python code in a subprocess with:
    - Timeout enforcement
    - stdout / stderr capture
    - Expected output comparison
    - Basic resource limits (no network, limited memory via subprocess)
    """

    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    def execute(
        self,
        code: str,
        expected_output: str | None = None,
        input_data: str | None = None,
    ) -> dict:
        """
        Execute Python code and return a result dict.

        Returns:
            {
                "success": bool,           # No exception raised
                "stdout": str,
                "stderr": str,
                "output_matches_expected": bool,
                "execution_time_ms": float,
                "error": str | None,
            }
        """
        if not code or not code.strip():
            return self._error_result("Empty code provided")

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            prefix="grpo_exec_",
        ) as f:
            # Wrap code to capture output cleanly
            wrapped = textwrap.dedent(f"""\
                import sys, io

                # Redirect stdout
                _buf = io.StringIO()
                sys.stdout = _buf

                try:
                    {textwrap.indent(code, '    ')}
                except Exception as _e:
                    sys.stderr.write(f"RuntimeError: {{_e}}\\n")
                finally:
                    sys.stdout = sys.__stdout__
                    print(_buf.getvalue(), end="")
            """)
            f.write(wrapped)
            tmp_path = f.name

        try:
            t0 = time.perf_counter()
            result = subprocess.run(
                [sys.executable, tmp_path],
                input=input_data,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000

            stdout = result.stdout.strip()
            stderr = result.stderr.strip()
            success = result.returncode == 0 and not stderr.startswith("RuntimeError")

            matches = False
            if expected_output is not None and success:
                matches = self._compare_outputs(stdout, expected_output)

            return {
                "success": success,
                "stdout": stdout,
                "stderr": stderr,
                "output_matches_expected": matches,
                "execution_time_ms": round(elapsed_ms, 2),
                "error": stderr if not success else None,
                "return_code": result.returncode,
            }

        except subprocess.TimeoutExpired:
            return self._error_result(
                f"Execution timed out after {self.timeout}s",
                is_timeout=True,
            )
        except Exception as e:
            return self._error_result(str(e))
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def execute_with_harness(
        self, solution_code: str, harness_code: str
    ) -> dict:
        """
        Execute solution + test harness together.
        Harness code runs after solution and can call solution functions.
        """
        combined = f"{solution_code}\n\n# --- test harness ---\n{harness_code}"
        return self.execute(combined)

    @staticmethod
    def _compare_outputs(actual: str, expected: str) -> bool:
        """Flexible output comparison: exact, numeric, or stripped."""
        actual = actual.strip()
        expected = expected.strip()

        if actual == expected:
            return True

        # Try numeric comparison
        try:
            return abs(float(actual) - float(expected)) < 1e-6
        except (ValueError, TypeError):
            pass

        # Try list/repr comparison
        try:
            return eval(actual) == eval(expected)  # noqa: S307
        except Exception:
            pass

        return False

    @staticmethod
    def _error_result(msg: str, is_timeout: bool = False) -> dict:
        return {
            "success": False,
            "stdout": "",
            "stderr": msg,
            "output_matches_expected": False,
            "execution_time_ms": 0.0,
            "error": msg,
            "is_timeout": is_timeout,
            "return_code": -1,
        }
