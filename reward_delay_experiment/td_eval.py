import numpy as np
import wandb

def td_evaluate(env, policy, V_true, episodes=2000, alpha=0.1, gamma=0.99):
    V = np.zeros(env.observation_space.n)

    for ep in range(episodes):
        state, _ = env.reset()
        done = False

        while not done:
            action = policy(state)
            next_state, reward, done, _, _ = env.step(action)

            V[state] += alpha * (
                reward + gamma * V[next_state] - V[state]
            )

            state = next_state

        wandb.log({
            "value_mean": V.mean(),
            "value_std": V.std(),
            "value_error": np.linalg.norm(V - V_true)
        })
