import numpy as np
import wandb

def mc_evaluate(env, policy, V_true, episodes=2000, gamma=0.99):
    V = np.zeros(env.observation_space.n)
    returns = {s: [] for s in range(env.observation_space.n)}

    for ep in range(episodes):
        episode = []
        state, _ = env.reset()
        done = False

        while not done:
            action = policy(state)
            next_state, reward, done, _, _ = env.step(action)
            episode.append((state, reward))
            state = next_state

        G = 0
        for s, r in reversed(episode):
            G = gamma * G + r
            returns[s].append(G)
            V[s] = np.mean(returns[s])

        wandb.log({
            "value_mean": V.mean(),
            "value_std": V.std(),
            "value_error": np.linalg.norm(V - V_true)
        })
