import gymnasium as gym
import imageio

def record_agent_gif(policy, filename="agent.gif", steps=60):
    env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="rgb_array")

    frames = []
    state, _ = env.reset(seed=42)

    for _ in range(steps):
        frames.append(env.render())

        action = policy(state)
        state, _, done, _, _ = env.step(action)

        if done:
            state, _ = env.reset()

    env.close()
    imageio.mimsave(filename, frames, fps=3)
    return filename
