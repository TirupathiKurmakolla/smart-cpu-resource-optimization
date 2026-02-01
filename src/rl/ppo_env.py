import gym
import numpy as np
from gym import spaces


class CPUAutoscalingEnv(gym.Env):
    """
    Custom Gym environment for PPO-based
    CPU autoscaling decisions.
    """

    def __init__(self):
        super(CPUAutoscalingEnv, self).__init__()

        # Actions:
        # 0 -> scale up
        # 1 -> no change
        # 2 -> scale down
        self.action_space = spaces.Discrete(3)

        # Observation: current CPU utilization (0 to 1)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        self.cpu_utilization = 0.5
        self.step_size = 0.05

    def reset(self):
        """
        Reset environment to initial state.
        """
        self.cpu_utilization = np.random.uniform(0.3, 0.7)
        return np.array([self.cpu_utilization], dtype=np.float32)

    def step(self, action):
        """
        Execute one action step.
        """
        if action == 0:
            self.cpu_utilization += self.step_size
        elif action == 2:
            self.cpu_utilization -= self.step_size

        self.cpu_utilization = np.clip(
            self.cpu_utilization, 0.0, 1.0
        )

        # Reward logic based on optimal CPU range
        if 0.3 <= self.cpu_utilization <= 0.7:
            reward = 1.0
        else:
            reward = -1.0

        done = False  # Continuous control problem

        info = {
            "cpu_utilization": self.cpu_utilization
        }

        return (
            np.array([self.cpu_utilization], dtype=np.float32),
            reward,
            done,
            info
        )

