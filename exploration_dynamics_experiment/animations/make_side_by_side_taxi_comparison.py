import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_taxi_q import epsilon_for_episode, epsilon_greedy_action, row_entropy

try:
    import wandb
except Exception:
    wandb = None


COLORS = {
    "fast_decay": "#d62728",
    "slow_decay": "#1f77b4",
    "constant": "#2ca02c",
}


def greedy_prob(q_row: np.ndarray, epsilon: float) -> float:
    n_actions = q_row.shape[0]
    max_q = np.max(q_row)
    greedy_actions = np.flatnonzero(q_row == max_q)
    k = max(1, greedy_actions.size)
    return float((1.0 - epsilon) / k + epsilon / n_actions)


def compose_frame(schedule_frames: dict, meta: dict, checkpoint_episode: int):
    schedules = list(schedule_frames.keys())
    fig, axes = plt.subplots(1, len(schedules), figsize=(5.6 * len(schedules), 5), dpi=120)
    if len(schedules) == 1:
        axes = [axes]

    for ax, schedule in zip(axes, schedules):
        ax.imshow(schedule_frames[schedule])
        ax.axis("off")
        c = COLORS.get(schedule, "#333333")
        m = meta[schedule]
        ax.set_title(
            (
                f"{schedule}\n"
                f"eps={m['epsilon']:.3f}  H={m['entropy']:.3f}  p(greedy)={m['greedy_prob']:.3f}\n"
                f"step={m['step']}  return={m['return']:.1f}"
            ),
            fontsize=10,
            color=c,
        )

    fig.suptitle(f"Taxi-v3 Side-by-Side Exploration Comparison | checkpoint episode={checkpoint_episode}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[..., :3]
    plt.close(fig)
    return frame


def rollout_segment(checkpoint_q_tables: dict, schedule_order: list[str], checkpoint_episode: int, seed: int, max_steps: int):
    streams = {}
    for schedule in schedule_order:
        env = gym.make("Taxi-v3", render_mode="rgb_array")
        state, _ = env.reset(seed=seed + checkpoint_episode)
        epsilon = epsilon_for_episode(schedule, checkpoint_episode, 1.0, 0.01)
        streams[schedule] = {
            "env": env,
            "q": checkpoint_q_tables[schedule],
            "rng": np.random.default_rng(seed + checkpoint_episode + abs(hash(schedule)) % 10000),
            "state": int(state),
            "epsilon": float(epsilon),
            "step": 0,
            "return": 0.0,
            "done": False,
            "truncated": False,
        }

    frames = []
    for _ in range(max_steps + 1):
        schedule_frames = {}
        meta = {}

        for schedule in schedule_order:
            st = streams[schedule]
            q_row = st["q"][st["state"]]
            schedule_frames[schedule] = st["env"].render()
            meta[schedule] = {
                "epsilon": st["epsilon"],
                "entropy": row_entropy(q_row, st["epsilon"]),
                "greedy_prob": greedy_prob(q_row, st["epsilon"]),
                "step": st["step"],
                "return": st["return"],
            }

        frames.append(compose_frame(schedule_frames, meta, checkpoint_episode))

        for schedule in schedule_order:
            st = streams[schedule]
            if st["done"] or st["truncated"]:
                continue
            action, _ = epsilon_greedy_action(st["rng"], st["q"][st["state"]], st["epsilon"])
            next_state, reward, done, truncated, _ = st["env"].step(action)
            st["state"] = int(next_state)
            st["return"] += float(reward)
            st["step"] += 1
            st["done"] = bool(done)
            st["truncated"] = bool(truncated)

    for schedule in schedule_order:
        streams[schedule]["env"].close()

    return frames


def parse_args():
    parser = argparse.ArgumentParser(description="Create synchronized side-by-side Taxi comparison GIF.")
    parser.add_argument("--metrics-root", type=str, default="../outputs/exp3/metrics")
    parser.add_argument("--gif-root", type=str, default="../outputs/exp3/gifs")
    parser.add_argument("--schedules", nargs="+", default=["fast_decay", "slow_decay", "constant"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[0, 100, 500, 1500, 2999])
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--fps", type=int, default=3)
    parser.add_argument("--out-name", type=str, default="side_by_side_taxi_comparison.gif")
    parser.add_argument("--project", type=str, default="rl-blog-exploration-dynamics")
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    metrics_root = Path(args.metrics_root).resolve()
    gif_root = Path(args.gif_root).resolve()
    out_path = gif_root / args.out_name

    all_frames = []
    for checkpoint_episode in args.checkpoints:
        checkpoint_q_tables = {}
        missing = False
        for schedule in args.schedules:
            ckpt_path = metrics_root / f"{schedule}_seed{args.seed}" / "checkpoints.npz"
            if not ckpt_path.exists():
                print(f"Missing checkpoints file: {ckpt_path}")
                missing = True
                break
            ckpt_data = np.load(ckpt_path)
            if str(checkpoint_episode) not in ckpt_data.files:
                print(f"Missing checkpoint episode={checkpoint_episode} for {schedule}")
                missing = True
                break
            checkpoint_q_tables[schedule] = ckpt_data[str(checkpoint_episode)]

        if missing:
            continue

        segment_frames = rollout_segment(
            checkpoint_q_tables=checkpoint_q_tables,
            schedule_order=args.schedules,
            checkpoint_episode=checkpoint_episode,
            seed=args.seed,
            max_steps=args.max_steps,
        )
        all_frames.extend(segment_frames)
        if segment_frames:
            all_frames.extend([segment_frames[-1]] * args.fps)

    if not all_frames:
        raise RuntimeError("No frames produced. Check checkpoints and schedule names.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, all_frames, fps=args.fps)
    print(f"Saved: {out_path}")

    if (not args.no_wandb) and wandb is not None:
        wandb.init(
            project=args.project,
            group="exp3_exploration_dynamics_media",
            name=f"side_by_side_taxi_seed{args.seed}",
            tags=["taxi", "comparison", "exploration", "experiment-3"],
        )
        wandb.log({"animation/side_by_side_taxi_comparison": wandb.Video(str(out_path), format="gif")})
        wandb.finish()


if __name__ == "__main__":
    main()
