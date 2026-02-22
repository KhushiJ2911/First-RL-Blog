import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot policy stability metrics.")
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Run directory, e.g. policy_stability_experiment/outputs/exp4/ppo_lunarlander_policy_stability",
    )
    parser.add_argument("--rolling-window", type=int, default=20)
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    metrics_dir = run_dir / "metrics"
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    train_csv = metrics_dir / "train_rewards.csv"
    eval_csv = metrics_dir / "eval_rewards.csv"
    if not train_csv.exists() or not eval_csv.exists():
        raise FileNotFoundError("Missing metrics CSV files. Run training first.")

    train_df = pd.read_csv(train_csv)
    eval_df = pd.read_csv(eval_csv)
    train_df["episode_reward_smooth"] = train_df["episode_reward"].rolling(
        window=args.rolling_window, min_periods=1
    ).mean()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        train_df["timestep"],
        train_df["episode_reward"],
        color="#90a4ae",
        alpha=0.35,
        linewidth=1.0,
        label="Train episode reward (raw)",
    )
    ax.plot(
        train_df["timestep"],
        train_df["episode_reward_smooth"],
        color="#1565c0",
        linewidth=2.0,
        label=f"Train reward ({args.rolling_window}-ep moving avg)",
    )
    ax.plot(
        eval_df["timestep"],
        eval_df["eval_mean_reward"],
        color="#d84315",
        marker="o",
        linewidth=2.0,
        label="Evaluation reward (deterministic policy)",
    )
    ax.fill_between(
        eval_df["timestep"],
        eval_df["eval_mean_reward"] - eval_df["eval_std_reward"],
        eval_df["eval_mean_reward"] + eval_df["eval_std_reward"],
        color="#ffab91",
        alpha=0.35,
        label="Eval +/- 1 std",
    )

    ax.set_title("LunarLander PPO: Train Reward vs Evaluation Reward")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Reward")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_path = plots_dir / "reward_vs_eval_reward.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"Saved plot: {out_path}")

    if not args.no_wandb:
        try:
            import wandb

            run = wandb.run
            if run is not None:
                wandb.log({"plots/reward_vs_eval_reward": wandb.Image(str(out_path))})
        except Exception as exc:
            print(f"W&B plot logging skipped: {exc}")


if __name__ == "__main__":
    main()
