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
