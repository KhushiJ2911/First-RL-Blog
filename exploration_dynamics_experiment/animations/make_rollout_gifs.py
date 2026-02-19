import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

from render_taxi import render_taxi_frame
from train_taxi_q import epsilon_for_episode, epsilon_greedy_action

try:
    import wandb
except Exception:
    wandb = None


def rollout_frames(
    q_table: np.ndarray,
    checkpoint_episode: int,
    schedule_type: str,
    seed: int,
    max_steps: int,
    epsilon_start: float,
    epsilon_min: float,
    render_style: str,
):
    def _rollout_with_env_render():
        env = gym.make("Taxi-v3", render_mode="rgb_array")
        rng = np.random.default_rng(seed + checkpoint_episode)
        state, _ = env.reset(seed=seed + checkpoint_episode)
        epsilon = epsilon_for_episode(schedule_type, checkpoint_episode, epsilon_start, epsilon_min)

        frames = [env.render()]
        done = False
        truncated = False
        step = 0
        while not (done or truncated) and step < max_steps:
            action, _ = epsilon_greedy_action(rng, q_table[state], epsilon)
            next_state, _, done, truncated, _ = env.step(action)
            step += 1
            frames.append(env.render())
            state = next_state

        env.close()
        return frames

    def _rollout_with_custom_render():
        env = gym.make("Taxi-v3")
        rng = np.random.default_rng(seed + checkpoint_episode)
        state, _ = env.reset(seed=seed + checkpoint_episode)
        epsilon = epsilon_for_episode(schedule_type, checkpoint_episode, epsilon_start, epsilon_min)

        frames = []
        cum_reward = 0.0
        done = False
        truncated = False
        step = 0
        frames.append(
            render_taxi_frame(
                state=state,
                step=step,
                title=f"{schedule_type} | checkpoint ep={checkpoint_episode}",
                epsilon=epsilon,
            )
        )

        while not (done or truncated) and step < max_steps:
            action, _ = epsilon_greedy_action(rng, q_table[state], epsilon)
            next_state, reward, done, truncated, _ = env.step(action)
            cum_reward += reward
            step += 1
            frames.append(
                render_taxi_frame(
                    state=next_state,
                    step=step,
                    title=f"{schedule_type} | checkpoint ep={checkpoint_episode}",
                    epsilon=epsilon,
                    action=action,
                    reward=reward,
                    cumulative_reward=cum_reward,
                )
            )
            state = next_state

        env.close()
        return frames

    if render_style == "custom":
        return _rollout_with_custom_render()

    if render_style == "actual":
        return _rollout_with_env_render()

    try:
        return _rollout_with_env_render()
    except Exception as e:
        print(f"Auto render fallback to custom for {schedule_type} ep={checkpoint_episode}: {e}")
        return _rollout_with_custom_render()


def build_timeline_gif(
    checkpoints_npz: Path,
    schedule_type: str,
    seed: int,
    out_gif: Path,
    max_steps: int,
    fps: int,
    epsilon_start: float,
    epsilon_min: float,
    render_style: str,
):
    ckpt_data = np.load(checkpoints_npz)
    checkpoint_keys = sorted([int(k) for k in ckpt_data.files])

    all_frames = []
    for ep in checkpoint_keys:
        q_table = ckpt_data[str(ep)]
        frames = rollout_frames(
            q_table=q_table,
            checkpoint_episode=ep,
            schedule_type=schedule_type,
            seed=seed,
            max_steps=max_steps,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            render_style=render_style,
        )
        all_frames.extend(frames)
        if frames:
            all_frames.extend([frames[-1]] * fps)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_gif, all_frames, fps=fps)
    return out_gif


def parse_args():
    parser = argparse.ArgumentParser(description="Create Taxi explanatory rollout GIFs from checkpoints.")
    parser.add_argument("--metrics-root", type=str, default="../outputs/exp3/metrics")
    parser.add_argument("--gif-root", type=str, default="../outputs/exp3/gifs")
    parser.add_argument("--schedules", nargs="+", default=["fast_decay", "slow_decay", "constant"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--fps", type=int, default=3)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.01)
    parser.add_argument("--render-style", type=str, default="actual", choices=["actual", "custom", "auto"])
    parser.add_argument("--project", type=str, default="rl-blog-exploration-dynamics")
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    metrics_root = Path(args.metrics_root).resolve()
    gif_root = Path(args.gif_root).resolve()

    for schedule in args.schedules:
        run_dir = metrics_root / f"{schedule}_seed{args.seed}"
        checkpoints_npz = run_dir / "checkpoints.npz"
        if not checkpoints_npz.exists():
            print(f"Skip {schedule}: missing {checkpoints_npz}")
            continue

        out_gif = gif_root / f"{schedule}_seed{args.seed}_timeline.gif"
        build_timeline_gif(
            checkpoints_npz=checkpoints_npz,
            schedule_type=schedule,
            seed=args.seed,
            out_gif=out_gif,
            max_steps=args.max_steps,
            fps=args.fps,
            epsilon_start=args.epsilon_start,
            epsilon_min=args.epsilon_min,
            render_style=args.render_style,
        )
        print(f"Saved: {out_gif}")

        if (not args.no_wandb) and wandb is not None:
            run = wandb.init(
                project=args.project,
                group="exp3_exploration_dynamics_media",
                name=f"rollout_{schedule}_seed{args.seed}",
                tags=["taxi", "exploration", "gif", "experiment-3"],
            )
            wandb.log({f"rollout/{schedule}_seed{args.seed}": wandb.Video(str(out_gif), format="gif")})
            wandb.finish()


if __name__ == "__main__":
    main()
