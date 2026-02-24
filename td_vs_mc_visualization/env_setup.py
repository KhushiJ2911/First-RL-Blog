import gymnasium as gym
import numpy as np

def make_env():
    return gym.make("FrozenLake-v1", is_slippery=False)

def random_policy(nA):
    def policy(_):
        return np.random.randint(nA)
    return policy
