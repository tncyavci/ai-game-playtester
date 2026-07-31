import random
from agents.base_agent import BasePlaytestingAgent
from envs.puzzle_env import ColorMatchPuzzleEnv

class RandomPlaytestingAgent(BasePlaytestingAgent):
    """Baseline Agent that selects random valid actions."""

    def __init__(self, name: str = "RandomBaselineAgent"):
        super().__init__(name=name)

    def select_action(self, env: ColorMatchPuzzleEnv) -> int:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            return env.action_space.sample()
        return random.choice(valid_actions)
