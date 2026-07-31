import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from envs.puzzle_env import ColorMatchPuzzleEnv
from agents.mcts_agent import MCTSPlaytestingAgent
from agents.random_agent import RandomPlaytestingAgent

class ProceduralLevelGenerator:
    """
    Procedural Level Generator for Grid Puzzle Games.
    Generates level board layouts with configurable obstacles, colors, and target criteria.
    """

    def __init__(self, grid_size: Tuple[int, int] = (6, 6), seed: Optional[int] = None):
        self.grid_rows, self.grid_cols = grid_size
        self.rng = np.random.default_rng(seed)

    def generate_level(
        self,
        num_colors: int = 4,
        obstacle_density: float = 0.1,
        max_moves: int = 20,
        target_score: int = 15
    ) -> Dict[str, Any]:
        """Generates a procedural grid layout with obstacles."""
        grid = self.rng.integers(1, num_colors + 1, size=(self.grid_rows, self.grid_cols), dtype=np.int32)
        
        # Add obstacles (-1)
        num_obstacles = int(self.grid_rows * self.grid_cols * obstacle_density)
        if num_obstacles > 0:
            indices = self.rng.choice(self.grid_rows * self.grid_cols, size=num_obstacles, replace=False)
            for idx in indices:
                r, c = idx // self.grid_cols, idx % self.grid_cols
                grid[r, c] = -1

        return {
            "grid": grid,
            "grid_size": (self.grid_rows, self.grid_cols),
            "num_colors": num_colors,
            "obstacle_density": obstacle_density,
            "max_moves": max_moves,
            "target_score": target_score
        }


class LevelDifficultyEvaluator:
    """
    Evaluates procedural levels using automated playtesting agents.
    Calculates Win Rate %, Avg Moves, Deadlock %, and categorizes level balance.
    """

    def __init__(self, mcts_simulations: int = 40):
        self.mcts_agent = MCTSPlaytestingAgent(num_simulations=mcts_simulations)
        self.random_agent = RandomPlaytestingAgent()

    def evaluate_level(self, level_config: Dict[str, Any], num_episodes: int = 10) -> Dict[str, Any]:
        """Runs playtesting episodes across agents and evaluates level metrics."""
        env = ColorMatchPuzzleEnv(
            grid_size=level_config["grid_size"],
            num_colors=level_config["num_colors"],
            max_moves=level_config["max_moves"],
            target_score=level_config["target_score"],
            custom_grid=level_config["grid"]
        )

        mcts_wins = 0
        mcts_moves_list = []
        random_wins = 0
        deadlock_count = 0

        for _ in range(num_episodes):
            # Run MCTS episode
            mcts_res = self.mcts_agent.run_episode(env)
            if mcts_res["won"]:
                mcts_wins += 1
                mcts_moves_list.append(mcts_res["moves_used"])

            # Check deadlock in history
            if any(item.get("is_deadlock", False) for item in mcts_res["history"]):
                deadlock_count += 1

            # Run Random Baseline episode
            rand_res = self.random_agent.run_episode(env)
            if rand_res["won"]:
                random_wins += 1

        win_rate = (mcts_wins / num_episodes) * 100.0
        random_win_rate = (random_wins / num_episodes) * 100.0
        avg_moves = float(np.mean(mcts_moves_list)) if mcts_moves_list else float(level_config["max_moves"])
        deadlock_rate = (deadlock_count / num_episodes) * 100.0

        # Classify difficulty category
        if win_rate >= 90.0:
            category = "Easy"
        elif 40.0 <= win_rate < 90.0:
            category = "Optimal (Balanced)"
        else:
            category = "Hard / Unplayable"

        return {
            "win_rate_mcts": win_rate,
            "win_rate_random": random_win_rate,
            "avg_moves_to_win": avg_moves,
            "deadlock_rate": deadlock_rate,
            "difficulty_category": category,
            "level_config": level_config
        }

    def auto_tune_level(
        self,
        generator: ProceduralLevelGenerator,
        target_category: str = "Optimal (Balanced)",
        max_iterations: int = 5
    ) -> Dict[str, Any]:
        """Iteratively generates and tunes levels until target difficulty category is achieved."""
        obstacle_density = 0.1
        num_colors = 4

        for itr in range(max_iterations):
            level_config = generator.generate_level(
                num_colors=num_colors,
                obstacle_density=obstacle_density,
                max_moves=20,
                target_score=15
            )
            eval_res = self.evaluate_level(level_config, num_episodes=5)

            if eval_res["difficulty_category"] == target_category:
                eval_res["tuning_iterations"] = itr + 1
                return eval_res

            # Adjust parameters based on feedback
            if eval_res["win_rate_mcts"] > 80.0:
                obstacle_density = min(0.3, obstacle_density + 0.05)
                num_colors = min(6, num_colors + 1)
            else:
                obstacle_density = max(0.0, obstacle_density - 0.05)
                num_colors = max(3, num_colors - 1)

        eval_res["tuning_iterations"] = max_iterations
        return eval_res
