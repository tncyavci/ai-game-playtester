import math
import random
import numpy as np
from typing import List, Optional, Dict, Any
from agents.base_agent import BasePlaytestingAgent
from envs.puzzle_env import ColorMatchPuzzleEnv

class MCTSNode:
    """Node in the Monte Carlo Tree Search graph."""

    def __init__(self, env_state: ColorMatchPuzzleEnv, parent: Optional['MCTSNode'] = None, action: Optional[int] = None):
        self.env_state = env_state
        self.parent = parent
        self.action = action
        self.children: Dict[int, 'MCTSNode'] = {}
        self.visits = 0
        self.value = 0.0
        self.untried_actions: List[int] = env_state.get_valid_actions()

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def ucb1_value(self, c_param: float = 1.414) -> float:
        if self.visits == 0:
            return float('inf')
        exploitation = self.value / self.visits
        exploration = c_param * math.sqrt(math.log(self.parent.visits) / self.visits) if self.parent else 0.0
        return exploitation + exploration

    def best_child(self, c_param: float = 1.414) -> 'MCTSNode':
        return max(self.children.values(), key=lambda child: child.ucb1_value(c_param))


class MCTSPlaytestingAgent(BasePlaytestingAgent):
    """
    Monte Carlo Tree Search (MCTS) Playtesting Agent.
    Executes Selection, Expansion, Simulation (Rollout), and Backpropagation to find optimal level paths.
    """

    def __init__(self, num_simulations: int = 100, max_rollout_depth: int = 10, c_param: float = 1.414, name: str = "MCTSAgent"):
        super().__init__(name=name)
        self.num_simulations = num_simulations
        self.max_rollout_depth = max_rollout_depth
        self.c_param = c_param

    def select_action(self, env: ColorMatchPuzzleEnv) -> int:
        root_env = env.clone()
        root = MCTSNode(env_state=root_env)

        for _ in range(self.num_simulations):
            node = root
            sim_env = root_env.clone()

            # 1. Selection
            while node.is_fully_expanded() and node.children:
                node = node.best_child(c_param=self.c_param)
                p1, p2 = sim_env.action_to_swap(node.action)
                sim_env.step(node.action)

            # 2. Expansion
            if not node.is_fully_expanded():
                action = node.untried_actions.pop(random.randrange(len(node.untried_actions)))
                p1, p2 = sim_env.action_to_swap(action)
                sim_env.step(action)
                child_node = MCTSNode(env_state=sim_env.clone(), parent=node, action=action)
                node.children[action] = child_node
                node = child_node

            # 3. Simulation (Rollout)
            rollout_score = self._rollout(sim_env)

            # 4. Backpropagation
            while node is not None:
                node.visits += 1
                node.value += rollout_score
                node = node.parent

        # Select child with highest visits (most robust choice)
        if not root.children:
            valid_actions = env.get_valid_actions()
            return random.choice(valid_actions) if valid_actions else env.action_space.sample()

        best_action = max(root.children.items(), key=lambda item: item[1].visits)[0]
        return best_action

    def _rollout(self, sim_env: ColorMatchPuzzleEnv) -> float:
        """Simulates rollout steps up to max_rollout_depth or game termination."""
        depth = 0
        total_rollout_reward = 0.0

        while depth < self.max_rollout_depth:
            valid_actions = sim_env.get_valid_actions()
            if not valid_actions:
                break
            action = random.choice(valid_actions)
            _, reward, terminated, truncated, info = sim_env.step(action)
            total_rollout_reward += reward

            if terminated:
                total_rollout_reward += 20.0  # Big reward for winning level rollout
                break
            if truncated:
                break
            depth += 1

        return total_rollout_reward
