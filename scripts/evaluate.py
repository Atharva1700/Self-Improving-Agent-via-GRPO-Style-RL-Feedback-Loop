#!/usr/bin/env python3
"""
Evaluate a trained GRPO policy checkpoint against the full benchmark suite.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/policy_final.pt
    python scripts/evaluate.py --checkpoint checkpoints/policy_ep050.pt --tasks all
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.core import GRPOAgent
from tasks.registry import TaskRegistry
from tools.code_executor import CodeExecutor
from tools.test_runner import TestRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger("grpo.eval")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--tasks", default="all", help="'all' or comma-separated task IDs")
    p.add_argument("--output", default="eval_results.json")
    p.add_argument("--k", type=int, default=1, help="Rollouts per task at eval time")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    agent = GRPOAgent(config=config, llm_client=client, embedding_client=client)
    agent.load_checkpoint(args.checkpoint)
    agent.policy.eval()

    config["agent"]["k_candidates"] = args.k

    registry = TaskRegistry()
    if args.tasks == "all":
        tasks = registry.all_tasks()
    else:
        ids = args.tasks.split(",")
        tasks = [registry.get(tid) for tid in ids if registry.get(tid)]

    logger.info(f"Evaluating on {len(tasks)} tasks with K={args.k}")

    results = []
    successes = []

    for task in tasks:
        group = agent._rollout_group(task)
        best = max(group, key=lambda t: t.reward)
        results.append({
            "task_id": task["id"],
            "difficulty": task["difficulty"],
            "tags": task["tags"],
            "reward": best.reward,
            "success": best.success,
            "steps": best.steps,
            "strategy": best.strategy_idx,
        })
        successes.append(best.success)
        status = "✓" if best.success else "✗"
        logger.info(f"  {status} {task['id']}  reward={best.reward:.3f}  steps={best.steps}")

    # Aggregate
    success_rate = float(np.mean(successes))
    mean_reward = float(np.mean([r["reward"] for r in results]))

    by_difficulty = {}
    for r in results:
        d = r["difficulty"]
        by_difficulty.setdefault(d, []).append(r["success"])
    diff_summary = {d: float(np.mean(v)) for d, v in by_difficulty.items()}

    summary = {
        "checkpoint": args.checkpoint,
        "num_tasks": len(tasks),
        "success_rate": success_rate,
        "mean_reward": mean_reward,
        "by_difficulty": diff_summary,
        "results": results,
    }

    Path(args.output).write_text(json.dumps(summary, indent=2))
    logger.info(f"\nEvaluation complete:")
    logger.info(f"  Success rate: {success_rate:.1%}")
    logger.info(f"  Mean reward:  {mean_reward:.3f}")
    logger.info(f"  By difficulty: {diff_summary}")
    logger.info(f"  Results saved → {args.output}")


if __name__ == "__main__":
    main()
