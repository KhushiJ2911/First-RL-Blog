import numpy as np

def compute_true_value(env, gamma=0.99, iterations=500):
    nS = env.observation_space.n
    nA = env.action_space.n

    V = np.zeros(nS)

    for _ in range(iterations):
        V_new = np.zeros_like(V)

        for s in range(nS):
            v = 0
            for a in range(nA):
                for prob, next_s, reward, _ in env.unwrapped.P[s][a]:
                    v += (1 / nA) * prob * (reward + gamma * V[next_s])
            V_new[s] = v

        V = V_new

    return V
