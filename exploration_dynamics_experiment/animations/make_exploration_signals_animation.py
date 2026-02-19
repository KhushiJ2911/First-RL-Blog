import argparse
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import wandb
except Exception:
    wandb = None


COLORS = {
    "fast_decay": "#d62728",
    "slow_decay": "#1f77b4",
    "constant": "#2ca02c",
}


def load_schedule_mean_std(metrics_root: Path, schedule: str, seeds: list[int]):
    values = {
        "epsilon": [],
        "entropy": [],
        "greedy_ratio": [],
    }
    episodes = None

    for seed in seeds:
        path = metrics_root / f"{schedule}_seed{seed}" / "metrics.npz"
        if not path.exists():
            continue
        data = np.load(path)
        if episodes is None:
            episodes = data["episode"]
        values["epsilon"].append(data["epsilon"].astype(float))
        values["entropy"].append(data["policy_entropy_mean"].astype(float))
        values["greedy_ratio"].append(data["policy_greedy_action_ratio"].astype(float))

    if episodes is None:
        return None

    out = {"episode": episodes}
    for k in ("epsilon", "entropy", "greedy_ratio"):
        arr = np.vstack(values[k])
        out[f"{k}_mean"] = np.nanmean(arr, axis=0)
        out[f"{k}_std"] = np.nanstd(arr, axis=0)
    return out


def make_animation(series: dict, out_gif: Path, fps: int, stride: int):
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    schedules = list(series.keys())
    n_points = len(series[schedules[0]]["episode"])
    steps = list(range(1, n_points, stride))
    if steps[-1] != n_points - 1:
        steps.append(n_points - 1)

    frames = []
    for end_idx in steps:
        fig, axs = plt.subplots(3, 1, figsize=(9, 10), dpi=120, sharex=True)
        panels = [
            ("epsilon", "Epsilon (Exploration Rate)", (0.0, 1.05)),
            ("entropy", "Policy Entropy", None),
            ("greedy_ratio", "Greedy Action Ratio", (0.0, 1.05)),
        ]

        for ax, (metric_key, title, y_lim) in zip(axs, panels):
            for sched in schedules:
                x = series[sched]["episode"][: end_idx + 1]
                m = series[sched][f"{metric_key}_mean"][: end_idx + 1]
                s = series[sched][f"{metric_key}_std"][: end_idx + 1]
                c = COLORS.get(sched, None)
                ax.plot(x, m, label=sched, color=c, linewidth=2.0)
                ax.fill_between(x, m - s, m + s, color=c, alpha=0.15)
            ax.set_title(title)
            ax.grid(alpha=0.25)
            if y_lim is not None:
                ax.set_ylim(*y_lim)

        axs[-1].set_xlabel("Episode")
        axs[0].legend(loc="upper right")
        axs[-1].set_xlim(0, n_points - 1)
        fig.suptitle("Exploration Signals Over Training (Taxi-v3)", fontsize=14, y=0.995)
        fig.tight_layout()

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[..., :3]
        frames.append(frame)
        plt.close(fig)

    imageio.mimsave(out_gif, frames, fps=fps)
    return out_gif


def parse_args():
    parser = argparse.ArgumentParser(description="Animate epsilon, entropy, and greedy ratio together.")
    parser.add_argument("--metrics-root", type=str, default="../outputs/exp3/metrics")
    parser.add_argument("--gif-root", type=str, default="../outputs/exp3/gifs")
    parser.add_argument("--out-name", type=str, default="exploration_signals.gif")
    parser.add_argument("--schedules", nargs="+", default=["fast_decay", "slow_decay", "constant"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--project", type=str, default="rl-blog-exploration-dynamics")
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    metrics_root = Path(args.metrics_root).resolve()
    gif_root = Path(args.gif_root).resolve()
    out_gif = gif_root / args.out_name

    series = {}
    for sched in args.schedules:
        data = load_schedule_mean_std(metrics_root, sched, args.seeds)
        if data is not None:
            series[sched] = data

    if not series:
        raise FileNotFoundError(f"No metrics found in {metrics_root}")

    make_animation(series=series, out_gif=out_gif, fps=args.fps, stride=args.stride)
    print(f"Saved: {out_gif}")

    if (not args.no_wandb) and wandb is not None:
        wandb.init(
            project=args.project,
            group="exp3_exploration_dynamics_media",
            name="exploration_signals_animation",
            tags=["taxi", "exploration", "entropy", "epsilon", "experiment-3"],
        )
        wandb.log({"animation/exploration_signals": wandb.Video(str(out_gif), format="gif")})
        wandb.finish()


if __name__ == "__main__":
    main()
