#!/usr/bin/env python3
"""
Plot GRPO training learning curves from MLflow.

Usage:
    python scripts/visualize.py --run-id <mlflow-run-id>
    python scripts/visualize.py --history-json training_history.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default=None)
    p.add_argument("--history-json", default=None)
    p.add_argument("--output", default="learning_curves.png")
    p.add_argument("--mlflow-uri", default="./mlruns")
    return p.parse_args()


def load_from_mlflow(run_id: str, uri: str) -> dict[str, list]:
    import mlflow
    mlflow.set_tracking_uri(uri)
    client = mlflow.tracking.MlflowClient()
    metric_keys = [
        "mean_reward", "success_rate", "policy_loss",
        "strategy_entropy", "max_reward",
    ]
    history = {k: [] for k in metric_keys}
    for key in metric_keys:
        metrics = client.get_metric_history(run_id, key)
        history[key] = [m.value for m in sorted(metrics, key=lambda m: m.step)]
    return history


def load_from_json(path: str) -> dict[str, list]:
    with open(path) as f:
        records = json.load(f)
    keys = ["mean_reward", "success_rate", "policy_loss", "strategy_entropy", "max_reward"]
    return {k: [r.get(k, 0) for r in records] for k in keys}


def smooth(values: list[float], window: int = 5) -> np.ndarray:
    """Exponential moving average smoothing."""
    arr = np.array(values, dtype=float)
    if len(arr) < window:
        return arr
    smoothed = np.zeros_like(arr)
    alpha = 2.0 / (window + 1)
    smoothed[0] = arr[0]
    for i in range(1, len(arr)):
        smoothed[i] = alpha * arr[i] + (1 - alpha) * smoothed[i - 1]
    return smoothed


def plot_curves(history: dict[str, list], output: str) -> None:
    episodes = list(range(1, len(history["mean_reward"]) + 1))

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#0f1117")

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ACCENT = "#00d4ff"
    GREEN = "#00ff9f"
    ORANGE = "#ff9f00"
    PINK = "#ff6b9d"
    GRAY = "#8892a4"
    BG = "#1a1d27"

    def styled_ax(ax, title: str, ylabel: str) -> None:
        ax.set_facecolor(BG)
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, color=GRAY, fontsize=9)
        ax.set_xlabel("Episode", color=GRAY, fontsize=9)
        ax.tick_params(colors=GRAY, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#2d3142")
        ax.grid(color="#2d3142", linestyle="--", linewidth=0.5, alpha=0.7)

    # ── 1. Mean reward ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    styled_ax(ax1, "Mean Reward per Episode", "Reward")
    raw = history["mean_reward"]
    ax1.plot(episodes, raw, color=ACCENT, alpha=0.3, linewidth=1)
    ax1.plot(episodes, smooth(raw), color=ACCENT, linewidth=2.5, label="EMA")
    ax1.fill_between(episodes, smooth(raw), alpha=0.15, color=ACCENT)
    ax1.legend(fontsize=8, labelcolor="white", framealpha=0.2)

    # ── 2. Success rate ──────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    styled_ax(ax2, "Task Success Rate", "Success Rate")
    raw_sr = history["success_rate"]
    ax2.plot(episodes, raw_sr, color=GREEN, alpha=0.3, linewidth=1)
    ax2.plot(episodes, smooth(raw_sr), color=GREEN, linewidth=2.5)
    ax2.fill_between(episodes, smooth(raw_sr), alpha=0.15, color=GREEN)
    ax2.set_ylim(0, 1.05)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # Annotate improvement
    if len(raw_sr) >= 10:
        early = np.mean(raw_sr[:5])
        late = np.mean(raw_sr[-5:])
        delta = late - early
        ax2.annotate(
            f"+{delta:.0%} improvement",
            xy=(len(episodes), late),
            xytext=(len(episodes) * 0.6, late - 0.15),
            color=GREEN,
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5),
        )

    # ── 3. Policy loss ───────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    styled_ax(ax3, "Policy Gradient Loss", "Loss")
    raw_loss = history["policy_loss"]
    ax3.plot(episodes, raw_loss, color=ORANGE, alpha=0.3, linewidth=1)
    ax3.plot(episodes, smooth(raw_loss), color=ORANGE, linewidth=2.5)

    # ── 4. Reward range ──────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    styled_ax(ax4, "Reward Range (min/max/mean)", "Reward")
    mean_r = np.array(history["mean_reward"])
    max_r = np.array(history.get("max_reward", mean_r))
    ax4.fill_between(episodes, mean_r, max_r, alpha=0.2, color=ACCENT, label="mean→max")
    ax4.plot(episodes, smooth(mean_r), color=ACCENT, linewidth=2, label="mean")
    ax4.plot(episodes, smooth(max_r), color=PINK, linewidth=1.5, linestyle="--", label="max")
    ax4.legend(fontsize=8, labelcolor="white", framealpha=0.2)

    # ── 5. Strategy entropy ──────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    styled_ax(ax5, "Strategy Selection Entropy", "Entropy (nats)")
    entropy = history.get("strategy_entropy", [])
    if entropy:
        ax5.plot(episodes[:len(entropy)], entropy, color=PINK, alpha=0.4, linewidth=1)
        ax5.plot(episodes[:len(entropy)], smooth(entropy), color=PINK, linewidth=2.5)
        ax5.axhline(
            y=np.log(6), color=GRAY, linestyle=":", linewidth=1,
            label=f"Uniform (ln 6 ≈ {np.log(6):.2f})"
        )
        ax5.legend(fontsize=8, labelcolor="white", framealpha=0.2)

    # ── 6. Cumulative improvement ────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    styled_ax(ax6, "Cumulative Success Rate", "Rate")
    if len(raw_sr) > 0:
        cumulative = np.cumsum(raw_sr) / np.arange(1, len(raw_sr) + 1)
        ax6.plot(episodes, cumulative, color="#c792ea", linewidth=2.5)
        ax6.fill_between(episodes, cumulative, alpha=0.15, color="#c792ea")
        ax6.set_ylim(0, 1.05)
        ax6.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # Title
    fig.suptitle(
        "GRPO Self-Improving Agent — Training Metrics",
        color="white", fontsize=14, fontweight="bold", y=0.98,
    )

    plt.savefig(output, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {output}")
    plt.close()


def main():
    args = parse_args()

    if args.run_id:
        history = load_from_mlflow(args.run_id, args.mlflow_uri)
    elif args.history_json:
        history = load_from_json(args.history_json)
    else:
        # Generate mock data for demo
        print("No run-id or JSON provided — generating demo curves")
        n = 50
        history = {
            "mean_reward": list(0.41 + 0.27 * (1 - np.exp(-np.arange(n) / 15)) + np.random.normal(0, 0.03, n)),
            "max_reward": list(0.7 + 0.25 * (1 - np.exp(-np.arange(n) / 12)) + np.random.normal(0, 0.02, n)),
            "success_rate": list(np.clip(0.54 + 0.23 * (1 - np.exp(-np.arange(n) / 18)) + np.random.normal(0, 0.04, n), 0, 1)),
            "policy_loss": list(0.8 * np.exp(-np.arange(n) / 20) + np.random.normal(0, 0.02, n)),
            "strategy_entropy": list(np.log(6) * np.exp(-np.arange(n) / 30) + 0.3 + np.random.normal(0, 0.05, n)),
        }

    plot_curves(history, args.output)


if __name__ == "__main__":
    main()
