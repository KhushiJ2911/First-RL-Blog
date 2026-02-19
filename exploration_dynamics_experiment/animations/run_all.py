import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd: Path):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(cwd))


def parse_args():
    parser = argparse.ArgumentParser(description="Run full animation pipeline for exploration dynamics.")
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--schedules", nargs="+", default=["fast_decay", "slow_decay", "constant"])
    parser.add_argument("--project", type=str, default="rl-blog-exploration-dynamics")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[0, 100, 500, 1500, 2999])
    parser.add_argument("--seed-for-gif", type=int, default=0)
    parser.add_argument("--render-style", type=str, default="actual", choices=["actual", "custom", "auto"])
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    base = Path(__file__).resolve().parent
    metrics_root = (base / "../outputs/exp3/metrics").resolve()
    gif_root = (base / "../outputs/exp3/gifs").resolve()
    no_wandb_flag = ["--no-wandb"] if args.no_wandb else []

    run(
        [
            sys.executable,
            "train_taxi_q.py",
            "--episodes",
            str(args.episodes),
            "--seeds",
            *[str(s) for s in args.seeds],
            "--schedules",
            *args.schedules,
            "--project",
            args.project,
            "--checkpoints",
            *[str(c) for c in args.checkpoints],
            "--out-dir",
            str(metrics_root),
            *no_wandb_flag,
        ],
        cwd=base,
    )

    run(
        [
            sys.executable,
            "make_rollout_gifs.py",
            "--metrics-root",
            str(metrics_root),
            "--gif-root",
            str(gif_root),
            "--seed",
            str(args.seed_for_gif),
            "--schedules",
            *args.schedules,
            "--project",
            args.project,
            "--render-style",
            args.render_style,
            *no_wandb_flag,
        ],
        cwd=base,
    )

    run(
        [
            sys.executable,
            "make_entropy_animation.py",
            "--metrics-root",
            str(metrics_root),
            "--gif-root",
            str(gif_root),
            "--schedules",
            *args.schedules,
            "--seeds",
            *[str(s) for s in args.seeds],
            "--project",
            args.project,
            *no_wandb_flag,
        ],
        cwd=base,
    )

    run(
        [
            sys.executable,
            "make_exploration_signals_animation.py",
            "--metrics-root",
            str(metrics_root),
            "--gif-root",
            str(gif_root),
            "--schedules",
            *args.schedules,
            "--seeds",
            *[str(s) for s in args.seeds],
            "--project",
            args.project,
            *no_wandb_flag,
        ],
        cwd=base,
    )

    run(
        [
            sys.executable,
            "make_side_by_side_taxi_comparison.py",
            "--metrics-root",
            str(metrics_root),
            "--gif-root",
            str(gif_root),
            "--schedules",
            *args.schedules,
            "--seed",
            str(args.seed_for_gif),
            "--checkpoints",
            *[str(c) for c in args.checkpoints],
            "--project",
            args.project,
            *no_wandb_flag,
        ],
        cwd=base,
    )

    schedule_gifs = [gif_root / f"{schedule}_seed{args.seed_for_gif}_timeline.gif" for schedule in args.schedules]
    schedule_gifs = [p for p in schedule_gifs if p.exists()]
    if len(schedule_gifs) >= 2:
        run(
            [
                sys.executable,
                "combine_schedule_gifs.py",
                "--inputs",
                *[str(p) for p in schedule_gifs],
                "--out",
                str(gif_root / "combined_schedule_timelines.gif"),
                "--fps",
                "3",
            ],
            cwd=base,
        )

    print(f"Done. Check outputs in: {gif_root}")


if __name__ == "__main__":
    main()
