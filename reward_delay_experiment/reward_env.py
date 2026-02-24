import gymnasium as gym

class StepRewardWrapper(gym.Wrapper):
    def __init__(self, env, step_reward=-0.01):
        super().__init__(env)
        self.step_reward = step_reward

    def step(self, action):
        state, reward, done, truncated, info = self.env.step(action)

        if reward == 0:
            reward = self.step_reward

        return state, reward, done, truncated, info
