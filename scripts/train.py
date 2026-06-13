#!/usr/bin/env python3
"""
Main GRPO training script.

Usage:
    python scripts/train.py --config configs/default.yaml --episodes 50
    python scripts/train.py --episodes 5 --tasks-per-episode 3  # quick smoke test
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from dotenv import load_dotenv

load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.core import GRPOAgent
from rl.episode import EpisodeRunner
from tasks.registry import TaskRegistry
from tracking.mlflow_logger import MLflowLogger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("grpo.train")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_agent(config: dict):
    """Instantiate OpenAI client and GRPOAgent."""
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not set. "
            "Export it or add to .env file."
        )

    client = OpenAI(api_key=api_key)
    return GRPOAgent(config=config, llm_client=client, embedding_client=client)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train GRPO self-improving agent")
    p.add_argument(
        "--config", default="configs/default.yaml",
        help="Path to YAML config file",
    )
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--tasks-per-episode", type=int, default=None)
    p.add_argument("--model", type=str, default=None, help="Override OpenAI model")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--checkpoint", type=str, default=None, help="Resume from checkpoint")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--dry-run", action="store_true", help="Run 1 episode to test setup")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)

    # CLI overrides
    if args.episodes:
        config["training"]["episodes"] = args.episodes
    if args.tasks_per_episode:
        config["training"]["tasks_per_episode"] = args.tasks_per_episode
    if args.model:
        config["agent"]["model"] = args.model
    if args.seed:
        config["training"]["seed"] = args.seed
    if args.dry_run:
        config["training"]["episodes"] = 1
        config["training"]["tasks_per_episode"] = 2
        config["agent"]["k_candidates"] = 2
        logger.info("DRY RUN: 1 episode, 2 tasks, K=2")

    set_seed(config["training"]["seed"])

    logger.info(f"Config: {config['training']['episodes']} episodes × "
                f"{config['training']['tasks_per_episode']} tasks/ep, "
                f"K={config['agent']['k_candidates']} rollouts, "
                f"model={config['agent']['model']}")

    # Build components
    agent = build_agent(config)

    if args.checkpoint:
        agent.load_checkpoint(args.checkpoint)
        logger.info(f"Resumed from checkpoint: {args.checkpoint}")

    task_registry = TaskRegistry(seed=config["training"]["seed"])
    logger.info(f"Task registry: {len(task_registry)} tasks available")

    mlflow_logger = MLflowLogger(
        experiment_name=config["tracking"]["experiment_name"],
        run_name=args.run_name or config["tracking"]["run_name"],
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "./mlruns"),
    )

    # Log hyperparameters
    mlflow_logger.start_run()
    mlflow_logger.log_params(config)

    runner = EpisodeRunner(
        agent=agent,
        task_registry=task_registry,
        mlflow_logger=mlflow_logger,
        config=config,
    )

    history = runner.run(num_episodes=config["training"]["episodes"])

    # Log summary and model
    mlflow_logger.log_summary(history)
    mlflow_logger.log_model(agent.policy)
    mlflow_logger.end_run()

    # Print final strategy distribution
    logger.info("\n" + agent.strategy_lib.summary())
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
