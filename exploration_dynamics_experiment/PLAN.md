# Experiment 3 Plan: Exploration Dynamics Visualization (Taxi-v3)

## Goal
Show how exploration transitions into exploitation by comparing Q-learning under different epsilon schedules in `Taxi-v3`, and visualize this through policy entropy over training.

## Core Idea
Train the same Q-learning agent with three exploration settings:
1. Fast epsilon decay
2. Slow epsilon decay
3. Constant epsilon

Track and plot policy entropy during training.  
Lower entropy means more deterministic action selection (more exploitation).  
Higher entropy means more random action selection (more exploration).

## Research Questions
1. How quickly does policy entropy drop for each epsilon schedule?
2. Which schedule gives the best reward-learning tradeoff?
3. Does constant exploration keep entropy high even after policy quality improves?

## Experimental Setup
- Environment: `Gymnasium Taxi-v3`
- Algorithm: Tabular Q-learning
- State space: discrete Taxi states
- Action space: 6 actions
- Discount factor (`gamma`): 0.99 (initial default)
- Learning rate (`alpha`): 0.1 (initial default)
- Episodes: 3000 (adjust after pilot)
- Seeds: 5 seeds per configuration

## Epsilon Configurations
Use one shared format for logging:
- `schedule_type`: `fast_decay` | `slow_decay` | `constant`
- `epsilon_start`: 1.0
- `epsilon_min`: 0.01

Suggested initial values:
1. Fast decay:
   - `epsilon_t = max(epsilon_min, epsilon_start * (0.995 ** episode))`
2. Slow decay:
   - `epsilon_t = max(epsilon_min, epsilon_start * (0.999 ** episode))`
3. Constant:
   - `epsilon_t = 0.1`

## Metrics To Log (W&B)
Per episode:
- `episode`
- `epsilon`
- `train/return`
- `train/steps`
- `policy/entropy_mean` (mean state-wise policy entropy)
- `policy/greedy_action_ratio` (fraction of greedy actions taken)

Per run summary:
- `summary/final_100_return_mean`
- `summary/final_entropy_mean`
- `summary/time_to_entropy_below_threshold` (optional)

## How To Compute Entropy
For each visited state `s`, derive an epsilon-greedy action distribution over actions `a`:
- Greedy action gets: `1 - epsilon + epsilon / |A|`
- Non-greedy actions get: `epsilon / |A|`

Then compute:
- `H(s) = -sum_a p(a|s) * log(p(a|s))`
- `policy/entropy_mean = mean(H(s))` over tracked states

Note:
- Use natural log consistently.
- To compare across action sizes, optionally log normalized entropy:
  - `H_norm = H / log(|A|)`

## Visual Outputs
1. Static plot:
   - X-axis: episode
   - Y-axis: policy entropy
   - 3 curves (fast/slow/constant), each mean over seeds with shaded std

2. Companion plot:
   - X-axis: episode
   - Y-axis: episodic return
   - Same 3 schedules for context

3. Animation:
   - Frame progression over episode checkpoints (e.g., every 50 episodes)
   - Visualize:
     - entropy curve revealed over time
     - optional Taxi policy snapshot/grid annotation at each checkpoint
   - Log animation to W&B as `wandb.Video` or GIF artifact

## W&B Structure
- Project: `rl-blog-exploration-dynamics`
- Run name pattern: `taxi_q_{schedule_type}_seed{seed}`
- Config fields:
  - `env_name`, `algo`, `alpha`, `gamma`, `episodes`, `seed`
  - `schedule_type`, `epsilon_start`, `epsilon_min`, `decay_rate`
- Group runs by:
  - `group = "exp3_exploration_dynamics"`
- Tags:
  - `taxi`, `q-learning`, `entropy`, `exploration`, `experiment-3`

## Execution Plan
1. Create experiment folder and script scaffold.
2. Implement Q-learning trainer with pluggable epsilon schedule.
3. Add entropy computation and metric logging.
4. Run pilot (single seed) to validate metric behavior.
5. Run full sweep (3 schedules x 5 seeds).
6. Generate static plots and export figures.
7. Generate animation(s) and log/store in W&B.
8. Write result summary + intuition for blog section.

## Expected Outcomes (Hypotheses)
1. Fast decay:
   - Entropy drops quickly.
   - Risk: premature exploitation and lower asymptotic return.
2. Slow decay:
   - Entropy declines gradually.
   - Better exploration coverage, likely stronger final policy.
3. Constant epsilon:
   - Entropy plateaus above zero.
   - Stable exploration but less deterministic final behavior.

## Intuition Notes For Blog
- Early high entropy helps discover useful transitions in Taxi.
- Reducing entropy over time converts search behavior into stable control.
- Too-fast decay reduces exploration before Q-values become reliable.
- Constant exploration prevents full convergence to deterministic policy.

## Risks and Controls
- High variance across seeds:
  - Control with 5+ seeds and confidence bands.
- Entropy definition mismatch:
  - Keep consistent epsilon-greedy entropy computation across runs.
- Misleading return comparisons:
  - Compare both training return and entropy jointly.

## Deliverables
1. W&B dashboard with grouped runs and entropy/return charts
2. Exported figure: `exp3_entropy_vs_episode.png`
3. Exported figure: `exp3_return_vs_episode.png`
4. Exported animation: `exp3_exploration_dynamics.gif`
5. Blog-ready section:
   - setup
   - results
   - intuition
   - takeaway

## Open Choices To Finalize
1. Exact episode budget (3000 vs 5000)
2. Decay rates after pilot check
3. Whether to use normalized entropy in main plot
4. Animation style:
   - curve-only
   - curve + policy snapshot
