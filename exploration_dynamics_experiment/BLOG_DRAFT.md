# Experiment 3: Exploration Dynamics in Taxi-v3

## Intro
In this experiment, I study one of the central ideas in reinforcement learning: the exploration-exploitation tradeoff.  
The goal is to visualize how an agent moves from trying many actions (exploration) to relying on learned actions (exploitation).

I use tabular Q-learning on `Taxi-v3` with three epsilon strategies:
1. Fast epsilon decay
2. Slow epsilon decay
3. Constant epsilon

The key signal is **policy entropy** over training. Entropy measures how random action selection is:
- High entropy -> more exploration
- Low entropy -> more exploitation

This lets us directly visualize exploration collapsing into exploitation.

## Why This Matters
If an agent explores too little, it can lock into weak behavior early.  
If it explores too much for too long, it delays convergence.

Good RL behavior is usually:
1. Explore broadly early
2. Exploit confidently later

Epsilon-greedy is the simplest way to do this.

## Method
- Environment: `Gymnasium Taxi-v3`
- Algorithm: Q-learning
- Episodes: 3000
- Seeds: 5 per epsilon schedule

Schedules:
1. Fast decay: `epsilon_t = max(0.01, 1.0 * 0.995**episode)`
2. Slow decay: `epsilon_t = max(0.01, 1.0 * 0.999**episode)`
3. Constant: `epsilon_t = 0.1`

Logged metrics (W&B):
- `train/return`
- `train/steps`
- `epsilon`
- `policy/entropy_mean`
- `policy/greedy_action_ratio`

## Entropy Definition
For epsilon-greedy in a state with `|A|` actions:
- `p(greedy) = 1 - epsilon + epsilon/|A|`
- `p(non-greedy) = epsilon/|A|`

State entropy:
`H(s) = -sum_a p(a|s) log p(a|s)`

Episode entropy:
mean of `H(s)` over visited states.

## Visuals
1. Entropy vs episode (mean across seeds + std band)
2. Return vs episode (same grouping)
3. Animation over checkpoints showing entropy curve reveal

W&B project: `rl-blog-exploration-dynamics`  
Group: `exp3_exploration_dynamics`

## Expected Pattern
1. Fast decay:
   - Entropy falls quickly
   - Risk of early lock-in and weaker final returns
2. Slow decay:
   - Entropy decreases smoothly
   - Better balance, often strongest final policy
3. Constant epsilon:
   - Entropy stays above zero
   - Continued exploration, less deterministic behavior

## How To Write The Conclusion
Use this template after you run and inspect plots:

1. State what entropy showed:
   - "Entropy dropped fastest for fast decay, gradually for slow decay, and plateaued for constant epsilon."
2. Connect entropy to behavior:
   - "Lower entropy corresponded to more greedy action selection and reduced randomness."
3. Link to performance:
   - "The best return came from [schedule], showing the most effective exploration-exploitation balance."
4. Give the RL takeaway:
   - "Exploration is necessary early, but sustained high randomness can cap final policy quality."

## Example Conclusion (Edit With Your Numbers)
This experiment shows that exploration scheduling strongly shapes learning dynamics.  
Fast decay reduced entropy quickly but tended to commit early. Constant epsilon preserved exploration but prevented fully stable exploitation. Slow decay provided the best transition, letting the agent discover useful trajectories before converging to consistent decision-making.  

Overall, the entropy curves made the exploration-exploitation tradeoff visible: effective RL is not about maximizing exploration or exploitation alone, but about timing the shift between them.

## Results (Current Run)
From the current 3000-episode sweep (5 seeds per schedule), the exploration signals were clearly separated:

1. Fast decay (`epsilon: 1.0 -> 0.01` quickly)
   - Fastest entropy collapse
   - Fastest increase in greedy-action ratio (near 1.0 early)
   - Best final return in this setup
2. Slow decay (`epsilon: 1.0 -> ~0.05` by end)
   - Gradual entropy decline
   - Delayed rise in greedy-action ratio
   - Mid-range final return
3. Constant epsilon (`epsilon=0.1`)
   - Entropy plateaued at a higher level
   - Greedy-action ratio stayed lower than decayed schedules
   - Lowest final return among the three

Approximate final-100-episode averages from current runs:
- Fast decay: return `~7.78`, entropy `~0.062`, greedy ratio `~0.991`, steps `~12.88`
- Slow decay: return `~5.72`, entropy `~0.249`, greedy ratio `~0.953`, steps `~13.48`
- Constant: return `~2.95`, entropy `~0.421`, greedy ratio `~0.910`, steps `~14.33`

## Final Conclusion
In Taxi-v3, epsilon scheduling strongly controlled the speed of transition from exploration to exploitation.  
Fast decay pushed the agent into exploitation earliest and achieved the best sample efficiency and final performance in this experiment. Slow decay preserved exploration longer, producing a slower but steadier transition. Constant epsilon maintained persistent randomness, which kept entropy high and prevented full policy commitment.

The key takeaway is that exploration dynamics are best interpreted through **epsilon + entropy + greedy-action-ratio together**, not from raw environment rollouts alone.

# Experiment 4: Policy Stability in Deep RL (PPO on LunarLander)

## Intro
For this experiment, I moved from tabular RL to deep RL and tested a subtle but important claim:
**policy quality in deep RL is not monotonic during training**.

Setup:
1. Environment: `Gymnasium LunarLander-v3`
2. Algorithm: `PPO (stable-baselines3)`
3. Save model + policy network weights every fixed number of steps
4. Run periodic deterministic evaluation
5. Compare `train reward` vs `evaluation reward`

This follows the same visual-first spirit as Distill-style RL analysis: inspect behavior, not just final score.

## Method
Run used for current results:
1. Total steps: `120000`
2. Eval frequency: every `10000` steps
3. Checkpoint frequency: every `10000` steps
4. Eval episodes per checkpoint: `5`
5. Learning rate: `7e-4` (intentionally aggressive enough to expose instability)
6. Seed: `7`

Saved artifacts:
1. Plot: `policy_stability_experiment/outputs/exp4/ppo_lander_exp4/plots/reward_vs_eval_reward.png`
2. Timeline GIF: `policy_stability_experiment/outputs/exp4/ppo_lander_exp4/animations/policy_instability_timeline.gif`
3. Per-checkpoint GIFs: `policy_stability_experiment/outputs/exp4/ppo_lander_exp4/animations/checkpoint_*.gif`
4. Policy weights: `policy_stability_experiment/outputs/exp4/ppo_lander_exp4/policy_weights/policy_step_*.pt`

## Results (Current Run)
The instability is explicit in the eval curve:
1. Best eval mean reward: `101.17` at step `60000`
2. Final eval mean reward: `9.89` at step `120000`
3. Train reward near end still looked strong:
   - Mean of last 10 training episodes: `~120.93`

Large evaluation drops happened multiple times:
1. `10000 -> 20000`: `90.41 -> -327.64`
2. `60000 -> 70000`: `101.17 -> -67.95`
3. `80000 -> 90000`: `94.81 -> 6.16`
4. `110000 -> 120000`: `89.38 -> 9.89`

Behavior snapshots from checkpoint rollouts reinforce this:
1. Step `10000` rollout reward: `189.35`
2. Step `30000` rollout reward: `-242.89`
3. Step `50000` rollout reward: `-325.14`
4. Step `90000` rollout reward: `170.79`
5. Step `120000` rollout reward: `107.95`

## Interpretation
This is the point of the experiment:
1. Deep RL training curves can look “better” while true policy quality oscillates.
2. On-policy updates and non-convex optimization can produce temporary regressions.
3. You should track periodic evaluation and checkpoint behavior, not only training return.

In short: **deep RL policies often improve in bursts, regress, and recover; they do not improve monotonically.**

