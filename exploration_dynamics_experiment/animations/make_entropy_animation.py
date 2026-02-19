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
    all_entropy = []
    all_eps = []
    episodes = None

    for seed in seeds:
        path = metrics_root / f"{schedule}_seed{seed}" / "metrics.npz"
        if not path.exists():
            continue
        data = np.load(path)
        if episodes is None:
            episodes = data["episode"]
        all_entropy.append(data["policy_entropy_mean"].astype(float))
        all_eps.append(data["epsilon"].astype(float))

    if not all_entropy:
        return None

    entropy_arr = np.vstack(all_entropy)
    eps_arr = np.vstack(all_eps)
    return {
        "episode": episodes,
        "entropy_mean": np.nanmean(entropy_arr, axis=0),
        "entropy_std": np.nanstd(entropy_arr, axis=0),
        "epsilon_mean": np.nanmean(eps_arr, axis=0),
    }


def make_entropy_animation(
    series: dict,
    out_gif: Path,
    fps: int,
    stride: int,
):
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames = []

    schedules = list(series.keys())
    n_points = len(series[schedules[0]]["episode"])
    steps = list(range(1, n_points, stride))
    if steps[-1] != n_points - 1:
        steps.append(n_points - 1)

    for end_idx in steps:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
        for sched in schedules:
            x = series[sched]["episode"][: end_idx + 1]
            m = series[sched]["entropy_mean"][: end_idx + 1]
            s = series[sched]["entropy_std"][: end_idx + 1]
            c = COLORS.get(sched, None)
            ax.plot(x, m, label=sched, color=c, linewidth=2.0)
            ax.fill_between(x, m - s, m + s, color=c, alpha=0.16)

        ax.set_title("Policy Entropy Over Training (Taxi-v3)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Entropy")
        ax.grid(alpha=0.25)
        ax.legend()
        ax.set_xlim(0, n_points - 1)

        fig.tight_layout()
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[..., :3]
        frames.append(frame)
        plt.close(fig)

    imageio.mimsave(out_gif, frames, fps=fps)
    return out_gif


def parse_args():
    parser = argparse.ArgumentParser(description="Animate policy entropy curve reveal.")
    parser.add_argument("--metrics-root", type=str, default="../outputs/exp3/metrics")
    parser.add_argument("--gif-root", type=str, default="../outputs/exp3/gifs")
    parser.add_argument("--out-name", type=str, default="entropy_over_training.gif")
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
        sched_data = load_schedule_mean_std(metrics_root, sched, args.seeds)
        if sched_data is not None:
            series[sched] = sched_data

    if not series:
        raise FileNotFoundError(f"No metrics found under: {metrics_root}")

    make_entropy_animation(series=series, out_gif=out_gif, fps=args.fps, stride=args.stride)
    print(f"Saved: {out_gif}")

    if (not args.no_wandb) and wandb is not None:
        run = wandb.init(
            project=args.project,
            group="exp3_exploration_dynamics_media",
            name="entropy_animation",
            tags=["taxi", "entropy", "gif", "experiment-3"],
        )
        wandb.log({"animation/entropy_over_training": wandb.Video(str(out_gif), format="gif")})
        wandb.finish()


if __name__ == "__main__":
    main()
