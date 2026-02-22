import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv


@dataclass
class ExperimentConfig:
    env_id: str = "LunarLander-v3"
    seed: int = 7
    total_timesteps: int = 250_000
    eval_freq: int = 10_000
    checkpoint_freq: int = 10_000
    eval_episodes: int = 5
    learning_rate: float = 1e-3
    gamma: float = 0.99
    n_steps: int = 1024
    batch_size: int = 64
    n_epochs: int = 10
    gae_lambda: float = 0.98
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    wandb_mode: str = "offline"
    wandb_project: str = "rl-blog-policy-stability"
    wandb_entity: Optional[str] = None
    device: str = "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Policy stability experiment with PPO on LunarLander.")
    parser.add_argument("--env-id", type=str, default="LunarLander-v3")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--total-timesteps", type=int, default=250_000)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--checkpoint-freq", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gae-lambda", type=float, default=0.98)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--run-name", type=str, default="ppo_lunarlander_policy_stability")
    parser.add_argument("--out-dir", type=str, default="policy_stability_experiment/outputs/exp4")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default="auto",
        choices=["auto", "online", "offline", "disabled"],
    )
    parser.add_argument("--wandb-project", type=str, default="rl-blog-policy-stability")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    return parser.parse_args()


def resolve_wandb_mode(no_wandb: bool, requested_mode: str) -> str:
    if no_wandb or requested_mode == "disabled":
        return "disabled"
    if requested_mode in {"online", "offline"}:
        return requested_mode
    # auto mode: try online only if API key is set, else fallback to offline.
    return "online" if os.getenv("WANDB_API_KEY") else "offline"


def make_train_env(env_id: str, seed: int) -> DummyVecEnv:
    def _factory():
        env = gym.make(env_id)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return DummyVecEnv([_factory])


class PolicyStabilityCallback(BaseCallback):
    def __init__(
        self,
        eval_env: gym.Env,
        out_dir: Path,
        eval_freq: int,
        checkpoint_freq: int,
        eval_episodes: int,
        use_wandb: bool,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.out_dir = out_dir
        self.eval_freq = eval_freq
        self.checkpoint_freq = checkpoint_freq
        self.eval_episodes = eval_episodes
        self.use_wandb = use_wandb
        self.metrics_dir = out_dir / "metrics"
        self.checkpoints_dir = out_dir / "checkpoints"
        self.policy_weights_dir = out_dir / "policy_weights"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.policy_weights_dir.mkdir(parents=True, exist_ok=True)
        self.train_rows = []
        self.eval_rows = []
        self.best_eval_mean = -np.inf
        self._next_eval_step = 0
        self._next_checkpoint_step = 0

    def _on_training_start(self) -> None:
        self._next_eval_step = self.eval_freq
        self._next_checkpoint_step = self.checkpoint_freq
        self._save_checkpoint("step_0")

    def _save_checkpoint(self, step_tag: str) -> None:
        model_path = self.checkpoints_dir / f"model_{step_tag}.zip"
        policy_path = self.policy_weights_dir / f"policy_{step_tag}.pt"
        self.model.save(str(model_path))
        torch.save(self.model.policy.state_dict(), policy_path)

    def _record_train_rewards(self):
        infos = self.locals.get("infos", [])
        for info in infos:
            episode = info.get("episode")
            if episode is None:
                continue
            row = {
                "timestep": int(self.num_timesteps),
                "episode_reward": float(episode["r"]),
                "episode_length": int(episode["l"]),
            }
            self.train_rows.append(row)
            if self.use_wandb:
                import wandb

                wandb.log(
                    {
                        "train/episode_reward": row["episode_reward"],
                        "train/episode_length": row["episode_length"],
                    },
                    step=row["timestep"],
                )

    def _run_eval(self):
        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=self.eval_episodes,
            deterministic=True,
            render=False,
            return_episode_rewards=False,
        )
        row = {
            "timestep": int(self.num_timesteps),
            "eval_mean_reward": float(mean_reward),
            "eval_std_reward": float(std_reward),
            "eval_episodes": int(self.eval_episodes),
        }
        self.eval_rows.append(row)
        if row["eval_mean_reward"] > self.best_eval_mean:
            self.best_eval_mean = row["eval_mean_reward"]
            self._save_checkpoint("best")
        if self.use_wandb:
            import wandb

            wandb.log(
                {
                    "eval/mean_reward": row["eval_mean_reward"],
                    "eval/std_reward": row["eval_std_reward"],
                    "eval/best_mean_reward": float(self.best_eval_mean),
                },
                step=row["timestep"],
            )

    def _on_step(self) -> bool:
        self._record_train_rewards()
        if self.num_timesteps >= self._next_checkpoint_step:
            self._save_checkpoint(f"step_{self.num_timesteps}")
            self._next_checkpoint_step += self.checkpoint_freq
        if self.num_timesteps >= self._next_eval_step:
            self._run_eval()
            self._next_eval_step += self.eval_freq
        return True

    def _save_csv(self, rows, path: Path):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def _on_training_end(self) -> None:
        self._save_checkpoint(f"step_{self.num_timesteps}")
        self._save_csv(self.train_rows, self.metrics_dir / "train_rewards.csv")
        self._save_csv(self.eval_rows, self.metrics_dir / "eval_rewards.csv")
        summary = {
            "total_timesteps": int(self.num_timesteps),
            "num_train_episodes": len(self.train_rows),
            "num_eval_points": len(self.eval_rows),
            "best_eval_mean_reward": float(self.best_eval_mean),
        }
        with (self.metrics_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve() / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    wandb_mode = resolve_wandb_mode(args.no_wandb, args.wandb_mode)
    config = ExperimentConfig(
        env_id=args.env_id,
        seed=args.seed,
        total_timesteps=args.total_timesteps,
        eval_freq=args.eval_freq,
        checkpoint_freq=args.checkpoint_freq,
        eval_episodes=args.eval_episodes,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        wandb_mode=wandb_mode,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        device=args.device,
    )
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    use_wandb = wandb_mode != "disabled"
    if use_wandb:
        import wandb

        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.run_name,
            config=asdict(config),
            mode=wandb_mode,
        )

    train_env = make_train_env(config.env_id, config.seed)
    eval_env = gym.make(config.env_id)
    eval_env = Monitor(eval_env)
    eval_env.reset(seed=config.seed + 123)

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        seed=config.seed,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        verbose=1,
        tensorboard_log=str(out_dir / "tb"),
        device=config.device,
    )

    callback = PolicyStabilityCallback(
        eval_env=eval_env,
        out_dir=out_dir,
        eval_freq=config.eval_freq,
        checkpoint_freq=config.checkpoint_freq,
        eval_episodes=config.eval_episodes,
        use_wandb=use_wandb,
    )
    model.learn(total_timesteps=config.total_timesteps, callback=callback, progress_bar=True)

    final_model_path = out_dir / "checkpoints" / "model_final.zip"
    model.save(str(final_model_path))

    train_env.close()
    eval_env.close()

    if use_wandb:
        import wandb

        wandb.log({"artifact/final_model_path": str(final_model_path)})
        wandb.finish()

    print(f"Training complete. Outputs: {out_dir}")


if __name__ == "__main__":
    main()
