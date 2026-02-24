import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create blog-ready plots for policy stability experiment.")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--top-drops", type=int, default=5)
    return parser.parse_args()


def annotate_largest_drops(ax, eval_df: pd.DataFrame, top_drops: int) -> None:
    if len(eval_df) < 2:
        return
    deltas = []
    for i in range(1, len(eval_df)):
        prev = eval_df.iloc[i - 1]
        cur = eval_df.iloc[i]
        delta = float(cur["eval_mean_reward"] - prev["eval_mean_reward"])
        deltas.append(
            {
                "i": i,
                "prev_step": int(prev["timestep"]),
                "cur_step": int(cur["timestep"]),
                "prev_reward": float(prev["eval_mean_reward"]),
                "cur_reward": float(cur["eval_mean_reward"]),
                "delta": delta,
            }
        )
    deltas = sorted(deltas, key=lambda x: x["delta"])[:top_drops]
    for d in deltas:
        x1, y1 = d["prev_step"], d["prev_reward"]
        x2, y2 = d["cur_step"], d["cur_reward"]
        ax.plot([x1, x2], [y1, y2], color="#c62828", linewidth=2.5, alpha=0.9, zorder=4)
        label = f"{x1//1000}k->{x2//1000}k: {y1:.1f}->{y2:.1f}"
        ax.annotate(
            label,
            xy=(x2, y2),
            xytext=(6, -14),
            textcoords="offset points",
            fontsize=8,
            color="#b71c1c",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ef9a9a", alpha=0.9),
        )


def make_eval_instability_plot(run_dir: Path, eval_df: pd.DataFrame, out_dir: Path, top_drops: int) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.plot(
        eval_df["timestep"],
        eval_df["eval_mean_reward"],
        color="#ef6c00",
        marker="o",
        linewidth=2.5,
        markersize=7,
        label="Evaluation mean reward",
    )
    ax.fill_between(
        eval_df["timestep"],
        eval_df["eval_mean_reward"] - eval_df["eval_std_reward"],
        eval_df["eval_mean_reward"] + eval_df["eval_std_reward"],
        color="#ffcc80",
        alpha=0.35,
        label="Eval +/- 1 std",
    )

    annotate_largest_drops(ax, eval_df, top_drops=top_drops)

    best_idx = eval_df["eval_mean_reward"].idxmax()
    final_idx = eval_df.index[-1]
    best = eval_df.loc[best_idx]
    final = eval_df.loc[final_idx]
    ax.scatter([best["timestep"]], [best["eval_mean_reward"]], color="#2e7d32", s=90, zorder=5, label="Best eval")
    ax.scatter([final["timestep"]], [final["eval_mean_reward"]], color="#1565c0", s=90, zorder=5, label="Final eval")

    ax.set_title("PPO Evaluation Instability Across Training Checkpoints")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Evaluation Mean Reward")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_path = out_dir / "eval_instability_annotated.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def make_best_vs_final_plot(run_dir: Path, eval_df: pd.DataFrame, train_df: pd.DataFrame, out_dir: Path) -> Path:
    best_idx = eval_df["eval_mean_reward"].idxmax()
    best_eval = float(eval_df.loc[best_idx, "eval_mean_reward"])
    best_step = int(eval_df.loc[best_idx, "timestep"])
    final_eval = float(eval_df.iloc[-1]["eval_mean_reward"])
    final_step = int(eval_df.iloc[-1]["timestep"])
    train_last_10_mean = float(train_df.tail(10)["episode_reward"].mean())

    labels = ["Best Eval", "Final Eval", "Train Last-10 Mean"]
    values = [best_eval, final_eval, train_last_10_mean]
    colors = ["#2e7d32", "#1565c0", "#6a1b9a"]

    fig, ax = plt.subplots(figsize=(8.5, 6))
    bars = ax.bar(labels, values, color=colors, alpha=0.9)
    ax.axhline(0, color="#424242", linewidth=1)
    ax.set_title("Best vs Final Performance (and Late Training Reward)")
    ax.set_ylabel("Reward")
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (4 if value >= 0 else -12),
            f"{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=10,
            fontweight="bold",
        )

    ax.text(
        0.02,
        0.95,
        f"Best eval at {best_step:,} steps\nFinal eval at {final_step:,} steps",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bdbdbd", alpha=0.9),
    )

    fig.tight_layout()
    out_path = out_dir / "best_vs_final_comparison.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def make_combined_two_panel_plot(eval_df: pd.DataFrame, train_df: pd.DataFrame, out_dir: Path, top_drops: int) -> Path:
    best_idx = eval_df["eval_mean_reward"].idxmax()
    best_eval = float(eval_df.loc[best_idx, "eval_mean_reward"])
    best_step = int(eval_df.loc[best_idx, "timestep"])
    final_eval = float(eval_df.iloc[-1]["eval_mean_reward"])
    final_step = int(eval_df.iloc[-1]["timestep"])
    train_last_10_mean = float(train_df.tail(10)["episode_reward"].mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

    # Left panel: evaluation instability with annotated drops.
    ax1.plot(
        eval_df["timestep"],
        eval_df["eval_mean_reward"],
        color="#ef6c00",
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        label="Evaluation mean reward",
    )
    ax1.fill_between(
        eval_df["timestep"],
        eval_df["eval_mean_reward"] - eval_df["eval_std_reward"],
        eval_df["eval_mean_reward"] + eval_df["eval_std_reward"],
        color="#ffcc80",
        alpha=0.35,
        label="Eval +/- 1 std",
    )
    annotate_largest_drops(ax1, eval_df, top_drops=top_drops)
    ax1.scatter([best_step], [best_eval], color="#2e7d32", s=80, zorder=5, label="Best eval")
    ax1.scatter([final_step], [final_eval], color="#1565c0", s=80, zorder=5, label="Final eval")
    ax1.set_title("Evaluation Instability")
    ax1.set_xlabel("Environment Steps")
    ax1.set_ylabel("Reward")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    # Right panel: best vs final summary bars.
    labels = ["Best Eval", "Final Eval", "Train Last-10 Mean"]
    values = [best_eval, final_eval, train_last_10_mean]
    colors = ["#2e7d32", "#1565c0", "#6a1b9a"]
    bars = ax2.bar(labels, values, color=colors, alpha=0.9)
    ax2.axhline(0, color="#424242", linewidth=1)
    ax2.set_title("Best vs Final Comparison")
    ax2.set_ylabel("Reward")
    ax2.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value + (4 if value >= 0 else -12),
            f"{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
            fontweight="bold",
        )
    ax2.text(
        0.03,
        0.95,
        f"Best at {best_step:,} steps\nFinal at {final_step:,} steps",
        transform=ax2.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bdbdbd", alpha=0.9),
    )

    fig.suptitle("PPO LunarLander: Policy Instability and Train-Eval Mismatch", fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    out_path = out_dir / "policy_instability_two_panel.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    metrics_dir = run_dir / "metrics"
    out_dir = run_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_df = pd.read_csv(metrics_dir / "eval_rewards.csv")
    train_df = pd.read_csv(metrics_dir / "train_rewards.csv")

    p1 = make_eval_instability_plot(run_dir, eval_df, out_dir, top_drops=args.top_drops)
    p2 = make_best_vs_final_plot(run_dir, eval_df, train_df, out_dir)
    p3 = make_combined_two_panel_plot(eval_df, train_df, out_dir, top_drops=args.top_drops)

    print(f"Saved: {p1}")
    print(f"Saved: {p2}")
    print(f"Saved: {p3}")


if __name__ == "__main__":
    main()
