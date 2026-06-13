"""
MLflow experiment tracker for GRPO training runs.

Logs per-episode metrics, policy artifacts, and final learning curves
to a local (or remote) MLflow tracking server.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch

logger = logging.getLogger(__name__)


class MLflowLogger:
    """
    Thin wrapper around MLflow for GRPO experiment tracking.

    Logs:
      - Per-episode scalar metrics (reward, success_rate, policy_loss, ...)
      - Strategy weight evolution as params
      - Policy checkpoints as artifacts
      - Final summary JSON
    """

    def __init__(
        self,
        experiment_name: str = "grpo_agent_v1",
        run_name: str | None = None,
        tracking_uri: str = "./mlruns",
        tags: dict | None = None,
    ):
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self.tags = tags or {}

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        self._run = None
        self._run_id: str | None = None

    def start_run(self, run_name: str | None = None) -> None:
        self._run = mlflow.start_run(
            run_name=run_name or self.run_name,
            tags=self.tags,
        )
        self._run_id = self._run.info.run_id
        logger.info(f"MLflow run started: {self._run_id}")

    def end_run(self) -> None:
        if self._run:
            mlflow.end_run()
            logger.info(f"MLflow run ended: {self._run_id}")

    @property
    def run_id(self) -> str | None:
        return self._run_id

    def log_params(self, params: dict) -> None:
        if self._run:
            # MLflow params must be strings; flatten nested dicts
            flat = self._flatten(params)
            mlflow.log_params({k: str(v) for k, v in flat.items()})

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        if not self._run:
            return
        scalar_metrics = {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        mlflow.log_metrics(scalar_metrics, step=step)

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        if self._run:
            mlflow.log_artifact(local_path, artifact_path)

    def log_model(self, model, artifact_path: str = "policy") -> None:
        if self._run:
            mlflow.pytorch.log_model(model, artifact_path)

    def log_summary(self, history: list[dict]) -> None:
        """Write training summary JSON and log as artifact."""
        if not self._run or not history:
            return

        summary = {
            "total_episodes": len(history),
            "initial_success_rate": float(history[0].get("success_rate", 0)),
            "final_success_rate": float(history[-1].get("success_rate", 0)),
            "peak_reward": float(max(m.get("mean_reward", 0) for m in history)),
            "final_policy_loss": float(history[-1].get("policy_loss", 0)),
            "reward_curve": [float(m.get("mean_reward", 0)) for m in history],
            "success_curve": [float(m.get("success_rate", 0)) for m in history],
        }

        summary_path = Path("/tmp/grpo_summary.json")
        summary_path.write_text(json.dumps(summary, indent=2))
        self.log_artifact(str(summary_path), "summary")

    @staticmethod
    def _flatten(d: dict, parent_key: str = "", sep: str = ".") -> dict:
        items: list = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(MLflowLogger._flatten(v, new_key, sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
