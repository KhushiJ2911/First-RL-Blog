# Exploration Dynamics Animation Toolkit

This folder contains scripts to create clear explanatory animations for the Taxi exploration experiment.

## What you get
- Train Q-learning with `fast_decay`, `slow_decay`, `constant` epsilon schedules
- Save metrics (`epsilon`, return, entropy) to disk
- Generate environment rollout GIFs for each schedule
- Generate entropy animation GIF
- Generate combined exploration-signals animation (`epsilon`, entropy, greedy ratio)
- Generate synchronized side-by-side Taxi comparison animation (all schedules in one frame)
- Combine schedule GIFs side-by-side
- Optional W&B logging for produced media

## Files
- `train_taxi_q.py`: train and export metrics/checkpoints
- `render_taxi.py`: render Taxi states to RGB frames (no dependency on env RGB rendering)
- `make_rollout_gifs.py`: create rollout timeline GIFs from checkpoints
- `make_entropy_animation.py`: animate entropy curves over episodes
- `make_exploration_signals_animation.py`: animate epsilon + entropy + greedy-ratio panels
- `make_side_by_side_taxi_comparison.py`: synchronized 3-way Taxi environment comparison with overlays
- `combine_schedule_gifs.py`: combine multiple GIFs horizontally
- `run_all.py`: run end-to-end pipeline

## Quick start
From `exploration_dynamics_experiment/animations`:

```powershell
python run_all.py --episodes 3000 --seeds 0 1 2 3 4 --project rl-blog-exploration-dynamics --render-style actual
```

Outputs are written to:
- `exploration_dynamics_experiment/outputs/exp3/metrics`
- `exploration_dynamics_experiment/outputs/exp3/gifs`

## Optional: W&B
W&B logging is enabled by default in scripts that support it.
Disable with:

```powershell
python run_all.py --no-wandb
```

## Render style
- `--render-style actual`: use native Gym Taxi visuals (recommended)
- `--render-style custom`: use labeled custom grid renderer
- `--render-style auto`: try native first, fallback to custom if unavailable
