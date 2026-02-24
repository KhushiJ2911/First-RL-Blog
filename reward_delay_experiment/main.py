import wandb

from env_factory import make_sparse_env, make_step_env
from utils import random_policy
from mc_eval import mc_evaluate
from td_eval import td_evaluate
from true_value import compute_true_value
from render_agent import record_agent


def run(env_fn, algo_name, evaluator):
    env = env_fn()
    policy = random_policy(env.action_space.n)
    V_true = compute_true_value(env)

    wandb.init(project="reward-delay-experiment", name=algo_name)

    evaluator(env, policy, V_true)

    gif = record_agent(env_fn, policy, f"{algo_name}.gif")
    wandb.log({"agent_behavior": wandb.Video(gif)})

    wandb.finish()


run(make_sparse_env, "MC_sparse", mc_evaluate)
run(make_sparse_env, "TD_sparse", td_evaluate)
run(make_step_env, "MC_step_reward", mc_evaluate)
run(make_step_env, "TD_step_reward", td_evaluate)
