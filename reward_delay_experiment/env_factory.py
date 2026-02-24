import gymnasium as gym
from reward_env import StepRewardWrapper

def make_sparse_env():
    return gym.make("FrozenLake-v1", is_slippery=False)

def make_step_env():
    base = gym.make("FrozenLake-v1", is_slippery=False)
    return StepRewardWrapper(base, step_reward=-0.01)
