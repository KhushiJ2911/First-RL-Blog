import wandb

from env_setup import make_env, random_policy
from mc_eval import mc_evaluate
from td_eval import td_evaluate
from animate import make_gif
from true_value import compute_true_value

seeds = [0, 1, 2, 3, 4]

env = make_env()
policy = random_policy(env.action_space.n)

print("Computing true value function...")
V_true = compute_true_value(env)

# ---------- MONTE CARLO ----------
for seed in seeds:
    wandb.init(project="td-vs-mc-variance", name=f"MC_seed_{seed}")

    mc_snaps = mc_evaluate(env, policy, V_true, seed)
    mc_gif = make_gif(mc_snaps, f"mc_seed_{seed}")

    wandb.log({"value_propagation": wandb.Video(mc_gif)})
    wandb.finish()

# ---------- TD ----------
for seed in seeds:
    wandb.init(project="td-vs-mc-variance", name=f"TD_seed_{seed}")

    td_snaps = td_evaluate(env, policy, V_true, seed)
    td_gif = make_gif(td_snaps, f"td_seed_{seed}")

    wandb.log({"value_propagation": wandb.Video(td_gif)})
    wandb.finish()


from render_agent import record_agent_gif

print("Recording agent behavior...")
agent_gif = record_agent_gif(policy)

wandb.init(project="td-vs-mc-variance", name="agent_demo")
wandb.log({"Agent Behavior": wandb.Video(agent_gif)})
wandb.finish()
