import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd: Path):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(cwd))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full policy stability experiment pipeline.")
    parser.add_argument("--run-name", type=str, default="ppo_lunarlander_policy_stability")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--total-timesteps", type=int, default=250000)
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--checkpoint-freq", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--wandb-mode", type=str, default="auto", choices=["auto", "online", "offline", "disabled"])
    parser.add_argument("--wandb-project", type=str, default="rl-blog-policy-stability")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    base = Path(__file__).resolve().parent
    out_root = (base / "outputs" / "exp4").resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    train_cmd = [
        sys.executable,
        "train_ppo_lunarlander.py",
        "--run-name",
        args.run_name,
        "--out-dir",
        str(out_root),
        "--seed",
        str(args.seed),
        "--total-timesteps",
        str(args.total_timesteps),
        "--eval-freq",
        str(args.eval_freq),
        "--checkpoint-freq",
        str(args.checkpoint_freq),
        "--eval-episodes",
        str(args.eval_episodes),
        "--learning-rate",
        str(args.learning_rate),
        "--wandb-mode",
        args.wandb_mode,
        "--wandb-project",
        args.wandb_project,
        "--device",
        args.device,
    ]
    if args.wandb_entity:
        train_cmd += ["--wandb-entity", args.wandb_entity]
    if args.no_wandb:
        train_cmd.append("--no-wandb")

    run(train_cmd, cwd=base)

    run_dir = out_root / args.run_name
    plot_cmd = [sys.executable, "plot_metrics.py", "--run-dir", str(run_dir)]
    anim_cmd = [sys.executable, "make_checkpoint_animations.py", "--run-dir", str(run_dir), "--seed", str(args.seed)]
    if args.no_wandb:
        plot_cmd.append("--no-wandb")
        anim_cmd.append("--no-wandb")

    run(plot_cmd, cwd=base)
    run(anim_cmd, cwd=base)
    print(f"Done. Outputs are in: {run_dir}")


if __name__ == "__main__":
    main()
