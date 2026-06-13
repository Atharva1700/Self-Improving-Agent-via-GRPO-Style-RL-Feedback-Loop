"""
EpisodeRunner: orchestrates the full training loop across episodes,
coordinating task sampling, agent rollouts, and metric aggregation.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EpisodeRunner:
    """
    Runs the full GRPO RL training loop:

        for episode in range(num_episodes):
            tasks = task_registry.sample(tasks_per_episode)
            metrics = agent.run_episode(tasks)
            logger.log(metrics)
            if checkpoint: agent.save_checkpoint(...)
    """

    def __init__(
        self,
        agent,
        task_registry,
        mlflow_logger,
        config: dict,
        callbacks: list[Callable] | None = None,
    ):
        self.agent = agent
        self.task_registry = task_registry
        self.logger = mlflow_logger
        self.config = config
        self.callbacks = callbacks or []

        self.checkpoint_dir = Path(config["training"]["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.history: list[dict] = []

    def run(self, num_episodes: int | None = None) -> list[dict]:
        """
        Execute the full training loop.

        Returns list of per-episode metric dicts.
        """
        num_episodes = num_episodes or self.config["training"]["episodes"]
        tasks_per_ep = self.config["training"]["tasks_per_episode"]
        ckpt_every = self.config["training"]["checkpoint_every"]

        logger.info(
            f"Starting GRPO training: {num_episodes} episodes × "
            f"{tasks_per_ep} tasks, K={self.config['agent']['k_candidates']} rollouts"
        )

        self.logger.start_run()

        try:
            pbar = tqdm(range(1, num_episodes + 1), desc="Episodes")
            for ep in pbar:
                t0 = time.time()

                tasks = self.task_registry.sample(tasks_per_ep)
                metrics = self.agent.run_episode(tasks)

                elapsed = time.time() - t0
                metrics["elapsed_seconds"] = elapsed
                metrics["episode"] = ep

                # Add strategy weight stats
                weights = self.agent.strategy_lib.get_weights()
                metrics["strategy_entropy"] = float(
                    -(weights * np.log(weights + 1e-8)).sum()
                )
                metrics["dominant_strategy"] = int(weights.argmax())

                self.history.append(metrics)
                self.logger.log_metrics(metrics, step=ep)

                pbar.set_postfix(
                    reward=f"{metrics['mean_reward']:.3f}",
                    success=f"{metrics['success_rate']:.0%}",
                    loss=f"{metrics['policy_loss']:.4f}",
                )

                # Checkpoint
                if ep % ckpt_every == 0:
                    ckpt_path = self.checkpoint_dir / f"policy_ep{ep:03d}.pt"
                    self.agent.save_checkpoint(str(ckpt_path))

                # Run callbacks
                for cb in self.callbacks:
                    cb(ep, metrics, self.agent)

        finally:
            self.logger.end_run()

        # Save final checkpoint
        self.agent.save_checkpoint(
            str(self.checkpoint_dir / "policy_final.pt")
        )

        self._print_summary()
        return self.history

    def _print_summary(self):
        if not self.history:
            return

        first_5 = self.history[:5]
        last_5 = self.history[-5:]
        early_sr = np.mean([m["success_rate"] for m in first_5])
        late_sr = np.mean([m["success_rate"] for m in last_5])
        improvement = (late_sr - early_sr) / (early_sr + 1e-8) * 100

        print("\n" + "═" * 60)
        print("  GRPO Training Complete")
        print("═" * 60)
        print(f"  Episodes:             {len(self.history)}")
        print(f"  Early success rate:   {early_sr:.1%}  (ep 1–5)")
        print(f"  Final success rate:   {late_sr:.1%}  (ep 46–50)")
        print(f"  Relative improvement: +{improvement:.1f}%")
        print(f"  Final mean reward:    {self.history[-1]['mean_reward']:.3f}")
        print(f"\n  Strategy weights:")
        print(self.agent.strategy_lib.summary())
        print("═" * 60)
