# Experiment 4: Policy Stability In Deep RL (PPO on LunarLander)

This experiment shows a key deep RL behavior:
policy quality does not improve monotonically over training.

You will:
- Train PPO on `LunarLander-v3`
- Save model checkpoints and raw policy weights every `X` steps
- Evaluate the policy periodically
- Plot `train reward` vs `evaluation reward`
- Render checkpoint rollout GIFs and a combined timeline animation

## Why this is useful

Even when training reward trends upward on average, evaluation reward can dip and recover.
That instability is a real feature of deep RL optimization.

This fits your blog narrative as a deeper follow-up to tabular experiments and aligns with your Distill-style inspiration: visuals + mechanisms + interpretation.

## Setup

Install runtime dependencies (if missing):

```bash
python -m pip install "gymnasium[box2d]" swig stable-baselines3 torch wandb matplotlib pandas pillow imageio
```

W&B login (for online dashboards):

```bash
python -m wandb login
```

If you skip login, use `--wandb-mode offline` or `--no-wandb`.

## Run full pipeline

From `policy_stability_experiment/`:

```bash
python run_all.py --run-name ppo_lander_exp4 --total-timesteps 250000 --eval-freq 10000 --checkpoint-freq 10000 --eval-episodes 5 --wandb-mode auto
```

## Main outputs

Generated under:

`policy_stability_experiment/outputs/exp4/<run_name>/`

Key files:
- `metrics/train_rewards.csv`
- `metrics/eval_rewards.csv`
- `plots/reward_vs_eval_reward.png`
- `checkpoints/model_step_<t>.zip`
- `policy_weights/policy_step_<t>.pt`
- `animations/checkpoint_<t>.gif`
- `animations/policy_instability_timeline.gif`

## Suggested blog framing

1. Show the reward-vs-eval plot.
2. Point out dips in evaluation despite continued training.
3. Show checkpoint timeline GIF: behavior can visibly regress before improving again.
4. Explain: deep RL policy updates are noisy, non-convex, and sensitive to on-policy data shifts.
