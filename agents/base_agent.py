from abc import ABC, abstractmethod
from typing import Any, Dict
from envs.puzzle_env import ColorMatchPuzzleEnv

class BasePlaytestingAgent(ABC):
    """Abstract Base Class for all Playtesting AI Agents."""

    def __init__(self, name: str = "BaseAgent"):
        self.name = name

    @abstractmethod
    def select_action(self, env: ColorMatchPuzzleEnv) -> int:
        """Selects an action given the current environment state."""
        pass

    def run_episode(self, env: ColorMatchPuzzleEnv) -> Dict[str, Any]:
        """Runs a complete game episode and returns trajectory analytics."""
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        actions_taken = []

        while not done:
            action = self.select_action(env)
            actions_taken.append(action)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        return {
            "agent_name": self.name,
            "won": info["score"] >= info["target_score"],
            "total_score": info["score"],
            "moves_used": info["moves_used"],
            "total_reward": total_reward,
            "actions": actions_taken,
            "history": env.history
        }
