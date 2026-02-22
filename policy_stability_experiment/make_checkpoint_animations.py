import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create rollout GIFs from saved PPO checkpoints.")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--env-id", type=str, default="LunarLander-v3")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--num-checkpoints", type=int, default=6)
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def overlay_text(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    padding = 8
    draw.rectangle((0, 0, img.width, 24), fill=(0, 0, 0))
    draw.text((padding, 6), text, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def make_title_frame(width: int, height: int, text: str) -> np.ndarray:
    img = Image.new("RGB", (width, height), color=(20, 24, 28))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    box_height = int(height * 0.35)
    y0 = (height - box_height) // 2
    draw.rectangle((30, y0, width - 30, y0 + box_height), outline=(230, 230, 230), width=2)
    draw.multiline_text((50, y0 + 30), text, fill=(245, 245, 245), font=font, spacing=8)
    return np.asarray(img)


def render_rollout(
    model_path: Path,
    env_id: str,
    seed: int,
    max_steps: int,
    overlay_label: str,
) -> List[np.ndarray]:
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    model = PPO.load(str(model_path), device="cpu")

    frames: List[np.ndarray] = []
    episode_reward = 0.0
    for step in range(max_steps):
        frame = env.render()
        frame = overlay_text(frame, f"{overlay_label} | rollout_step={step}")
        frames.append(frame)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward
        if terminated or truncated:
            break
    env.close()
    return frames, float(episode_reward)


def pick_checkpoint_steps(eval_df: pd.DataFrame, num_checkpoints: int) -> List[int]:
    if eval_df.empty:
        return []
    if len(eval_df) <= num_checkpoints:
        return [int(x) for x in eval_df["timestep"].tolist()]
    idx = np.linspace(0, len(eval_df) - 1, num_checkpoints).astype(int)
    return [int(eval_df.iloc[i]["timestep"]) for i in idx]


def build_eval_lookup(eval_df: pd.DataFrame) -> Dict[int, Tuple[float, float]]:
    lookup = {}
    for _, row in eval_df.iterrows():
        lookup[int(row["timestep"])] = (float(row["eval_mean_reward"]), float(row["eval_std_reward"]))
    return lookup


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    eval_csv = run_dir / "metrics" / "eval_rewards.csv"
    checkpoints_dir = run_dir / "checkpoints"
    anim_dir = run_dir / "animations"
    anim_dir.mkdir(parents=True, exist_ok=True)

    if not eval_csv.exists():
        raise FileNotFoundError(f"Missing eval metrics: {eval_csv}")
    eval_df = pd.read_csv(eval_csv)
    eval_lookup = build_eval_lookup(eval_df)
    selected_steps = pick_checkpoint_steps(eval_df, args.num_checkpoints)
    if not selected_steps:
        raise RuntimeError("No eval checkpoints found.")

    combined_frames: List[np.ndarray] = []
    checkpoint_rewards = []
    render_seed = args.seed + 999
    first_size = None

    for step in selected_steps:
        model_path = checkpoints_dir / f"model_step_{step}.zip"
        if not model_path.exists():
            continue
        eval_mean, eval_std = eval_lookup.get(step, (np.nan, np.nan))
        label = f"t={step} | eval={eval_mean:.1f}+/-{eval_std:.1f}"
        frames, rollout_reward = render_rollout(
            model_path=model_path,
            env_id=args.env_id,
            seed=render_seed,
            max_steps=args.max_steps,
            overlay_label=label,
        )
        checkpoint_rewards.append({"timestep": step, "rollout_reward": rollout_reward})
        gif_path = anim_dir / f"checkpoint_{step}.gif"
        imageio.mimsave(gif_path, frames, fps=args.fps)
        print(f"Saved {gif_path}")

        if first_size is None:
            first_size = (frames[0].shape[1], frames[0].shape[0])
        title = make_title_frame(
            width=first_size[0],
            height=first_size[1],
            text=f"PPO LunarLander checkpoint\nstep={step}\neval_mean={eval_mean:.1f}\nrollout_reward={rollout_reward:.1f}",
        )
        combined_frames.extend([title] * max(1, int(args.fps * 1.2)))
        combined_frames.extend(frames)

    timeline_path = anim_dir / "policy_instability_timeline.gif"
    imageio.mimsave(timeline_path, combined_frames, fps=args.fps)
    print(f"Saved {timeline_path}")

    rollout_csv = anim_dir / "checkpoint_rollout_rewards.csv"
    pd.DataFrame(checkpoint_rewards).to_csv(rollout_csv, index=False)
    print(f"Saved {rollout_csv}")

    if not args.no_wandb:
        try:
            import wandb

            if wandb.run is not None:
                wandb.log(
                    {
                        "animations/policy_instability_timeline": wandb.Video(str(timeline_path), fps=args.fps),
                    }
                )
        except Exception as exc:
            print(f"W&B animation logging skipped: {exc}")


if __name__ == "__main__":
    main()
