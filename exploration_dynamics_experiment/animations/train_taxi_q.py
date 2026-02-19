import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

try:
    import wandb
except Exception:
    wandb = None


SCHEDULES = ("fast_decay", "slow_decay", "constant")


def epsilon_for_episode(schedule_type: str, episode: int, epsilon_start: float, epsilon_min: float) -> float:
    if schedule_type == "fast_decay":
        return max(epsilon_min, epsilon_start * (0.995 ** episode))
    if schedule_type == "slow_decay":
        return max(epsilon_min, epsilon_start * (0.999 ** episode))
    if schedule_type == "constant":
        return 0.1
    raise ValueError(f"Unknown schedule_type: {schedule_type}")


def epsilon_greedy_action(rng: np.random.Generator, q_row: np.ndarray, epsilon: float) -> tuple[int, bool]:
    n_actions = q_row.shape[0]
    if rng.random() < epsilon:
        return int(rng.integers(0, n_actions)), True
    max_q = np.max(q_row)
    greedy_actions = np.flatnonzero(q_row == max_q)
    return int(rng.choice(greedy_actions)), False


def row_entropy(q_row: np.ndarray, epsilon: float) -> float:
    n_actions = q_row.shape[0]
    max_q = np.max(q_row)
    greedy_actions = np.flatnonzero(q_row == max_q)
    k = max(1, greedy_actions.size)
    probs = np.full(n_actions, epsilon / n_actions, dtype=np.float64)
    probs[greedy_actions] += (1.0 - epsilon) / k
    return float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum())


def train_single_run(
    schedule_type: str,
    seed: int,
    episodes: int,
    alpha: float,
    gamma: float,
    epsilon_start: float,
    epsilon_min: float,
    checkpoint_episodes: list[int],
    log_wandb: bool,
    project: str,
    out_dir: Path,
) -> dict:
    env = gym.make("Taxi-v3")
    rng = np.random.default_rng(seed)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions), dtype=np.float32)

    metrics = {
        "episode": [],
        "epsilon": [],
        "train_return": [],
        "train_steps": [],
        "policy_entropy_mean": [],
        "policy_greedy_action_ratio": [],
    }
    checkpoints = {}

    run = None
    if log_wandb and wandb is not None:
        run = wandb.init(
            project=project,
            group="exp3_exploration_dynamics",
            name=f"taxi_q_{schedule_type}_seed{seed}",
            config={
                "env_name": "Taxi-v3",
                "algo": "q_learning",
                "alpha": alpha,
                "gamma": gamma,
                "episodes": episodes,
                "seed": seed,
                "schedule_type": schedule_type,
                "epsilon_start": epsilon_start,
                "epsilon_min": epsilon_min,
            },
            tags=["taxi", "q-learning", "entropy", "exploration", "experiment-3"],
        )

    for episode in range(episodes):
        epsilon = epsilon_for_episode(schedule_type, episode, epsilon_start, epsilon_min)
        state, _ = env.reset(seed=seed + episode)
        done = False
        truncated = False

        ep_return = 0.0
        ep_steps = 0
        visited_states = []
        greedy_count = 0
        action_count = 0

        while not (done or truncated):
            action, is_random = epsilon_greedy_action(rng, q_table[state], epsilon)
            next_state, reward, done, truncated, _ = env.step(action)
            td_target = reward + gamma * np.max(q_table[next_state]) * (0.0 if (done or truncated) else 1.0)
            q_table[state, action] = q_table[state, action] + alpha * (td_target - q_table[state, action])

            ep_return += reward
            ep_steps += 1
            visited_states.append(state)
            action_count += 1
            if not is_random:
                greedy_count += 1
            state = next_state

        if visited_states:
            entropies = [row_entropy(q_table[s], epsilon) for s in visited_states]
            entropy_mean = float(np.mean(entropies))
        else:
            entropy_mean = float("nan")

        greedy_ratio = float(greedy_count / max(1, action_count))

        metrics["episode"].append(episode)
        metrics["epsilon"].append(epsilon)
        metrics["train_return"].append(ep_return)
        metrics["train_steps"].append(ep_steps)
        metrics["policy_entropy_mean"].append(entropy_mean)
        metrics["policy_greedy_action_ratio"].append(greedy_ratio)

        if run is not None:
            wandb.log(
                {
                    "episode": episode,
                    "epsilon": epsilon,
                    "policy/epsilon": epsilon,
                    "train/return": ep_return,
                    "train/steps": ep_steps,
                    "policy/entropy_mean": entropy_mean,
                    "policy/greedy_action_ratio": greedy_ratio,
                }
            )

        if episode in checkpoint_episodes:
            checkpoints[str(episode)] = q_table.copy()

    env.close()

    final_100_returns = np.array(metrics["train_return"][-100:], dtype=np.float64)
    final_100_entropy = np.array(metrics["policy_entropy_mean"][-100:], dtype=np.float64)
    summary = {
        "summary/final_100_return_mean": float(np.nanmean(final_100_returns)),
        "summary/final_entropy_mean": float(np.nanmean(final_100_entropy)),
    }

    if run is not None:
        wandb.summary.update(summary)
        wandb.finish()

    run_dir = out_dir / f"{schedule_type}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "metrics.npz", **{k: np.array(v) for k, v in metrics.items()})
    np.savez_compressed(run_dir / "checkpoints.npz", **checkpoints)
    np.save(run_dir / "q_final.npy", q_table)
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "run_dir": str(run_dir),
        "schedule_type": schedule_type,
        "seed": seed,
        "metrics_path": str(run_dir / "metrics.npz"),
        "checkpoints_path": str(run_dir / "checkpoints.npz"),
        "q_final_path": str(run_dir / "q_final.npy"),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train Taxi Q-learning for exploration dynamics experiment.")
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--schedules", type=str, nargs="+", default=list(SCHEDULES), choices=list(SCHEDULES))
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[0, 100, 500, 1500, 2999])
    parser.add_argument("--project", type=str, default="rl-blog-exploration-dynamics")
    parser.add_argument("--out-dir", type=str, default="../outputs/exp3/metrics")
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for schedule_type in args.schedules:
        for seed in args.seeds:
            result = train_single_run(
                schedule_type=schedule_type,
                seed=seed,
                episodes=args.episodes,
                alpha=args.alpha,
                gamma=args.gamma,
                epsilon_start=args.epsilon_start,
                epsilon_min=args.epsilon_min,
                checkpoint_episodes=args.checkpoints,
                log_wandb=not args.no_wandb,
                project=args.project,
                out_dir=out_dir,
            )
            results.append(result)
            print(f"Saved metrics for {schedule_type}, seed={seed}: {result['run_dir']}")

    with open(out_dir / "index.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Done. Metrics saved in: {out_dir}")


if __name__ == "__main__":
    main()
