import numpy as np

def random_policy(nA):
    def policy(_):
        return np.random.randint(nA)
    return policy
