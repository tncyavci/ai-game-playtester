import copy
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    class MockSpace:
        def __init__(self, low=0, high=1, shape=None, dtype=None, n=None):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype
            self.n = n
        def sample(self):
            if self.n is not None:
                return int(np.random.randint(0, self.n))
            return np.random.randint(0, 4, size=self.shape)

    class spaces:
        Box = MockSpace
        Discrete = MockSpace

    class gym:
        class Env:
            def __init__(self):
                self.np_random = np.random.default_rng()
            def reset(self, seed=None):
                if seed is not None:
                    self.np_random = np.random.default_rng(seed)


class ColorMatchPuzzleEnv(gym.Env):
    """
    Custom Environment for a Grid-Based Tile Match / Color Sorting Puzzle Game.
    Used for automated playtesting and MCTS difficulty evaluation.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        grid_size: Tuple[int, int] = (6, 6),
        num_colors: int = 4,
        max_moves: int = 20,
        target_score: int = 15,
        custom_grid: Optional[np.ndarray] = None,
        render_mode: Optional[str] = None
    ):
        super().__init__()
        self.grid_rows, self.grid_cols = grid_size
        self.num_colors = num_colors
        self.max_moves = max_moves
        self.target_score = target_score
        self.custom_grid = custom_grid
        self.render_mode = render_mode
        self.np_random = np.random.default_rng()

        # Observation space: 2D matrix representing grid colors (0: Empty, 1-N: Color IDs, -1: Obstacle)
        self.observation_space = spaces.Box(
            low=-1,
            high=num_colors,
            shape=(self.grid_rows, self.grid_cols),
            dtype=np.int32
        )

        # Action space: Number of valid adjacent swap actions
        self.num_horizontal_swaps = self.grid_rows * (self.grid_cols - 1)
        self.num_vertical_swaps = (self.grid_rows - 1) * self.grid_cols
        self.action_space = spaces.Discrete(n=self.num_horizontal_swaps + self.num_vertical_swaps)

        # Environment State Variables
        self.grid = np.zeros(grid_size, dtype=np.int32)
        self.current_moves = 0
        self.current_score = 0
        self.history: List[Dict[str, Any]] = []

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        if options and "custom_grid" in options:
            self.grid = np.array(options["custom_grid"], dtype=np.int32).copy()
        elif self.custom_grid is not None:
            self.grid = self.custom_grid.copy()
        else:
            # Generate random board without initial 3-in-a-row matches
            self.grid = self.np_random.integers(1, self.num_colors + 1, size=(self.grid_rows, self.grid_cols), dtype=np.int32)
            self._resolve_matches_silently()

        self.current_moves = 0
        self.current_score = 0
        self.history = [{"grid": self.grid.copy(), "score": 0, "moves_left": self.max_moves}]

        return self.grid.copy(), self._get_info()

    def action_to_swap(self, action: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Converts discrete action index to ((r1, c1), (r2, c2)) swap coordinates."""
        if action < self.num_horizontal_swaps:
            r = action // (self.grid_cols - 1)
            c = action % (self.grid_cols - 1)
            return (r, c), (r, c + 1)
        else:
            v_idx = action - self.num_horizontal_swaps
            r = v_idx // self.grid_cols
            c = v_idx % self.grid_cols
            return (r, c), (r + 1, c)

    def swap_to_action(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Converts swap coordinates to discrete action index."""
        r1, c1 = pos1
        r2, c2 = pos2
        if r1 == r2 and abs(c1 - c2) == 1:
            c = min(c1, c2)
            return r1 * (self.grid_cols - 1) + c
        elif c1 == c2 and abs(r1 - r2) == 1:
            r = min(r1, r2)
            return self.num_horizontal_swaps + r * self.grid_cols + c1
        raise ValueError(f"Invalid swap between {pos1} and {pos2}")

    def get_valid_actions(self) -> List[int]:
        """Returns list of action IDs that produce at least one match."""
        valid_actions = []
        for a in range(self.action_space.n):
            p1, p2 = self.action_to_swap(a)
            # Cannot swap obstacles (-1)
            if self.grid[p1] == -1 or self.grid[p2] == -1:
                continue
            # Check if swapping creates a match
            temp_grid = self.grid.copy()
            temp_grid[p1], temp_grid[p2] = temp_grid[p2], temp_grid[p1]
            if self._find_matches_on_grid(temp_grid):
                valid_actions.append(a)

        # If no matching action exists, allow any non-obstacle swap
        if not valid_actions:
            for a in range(self.action_space.n):
                p1, p2 = self.action_to_swap(a)
                if self.grid[p1] != -1 and self.grid[p2] != -1:
                    valid_actions.append(a)
        return valid_actions

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        p1, p2 = self.action_to_swap(action)
        
        # Execute swap
        self.grid[p1], self.grid[p2] = self.grid[p2], self.grid[p1]
        self.current_moves += 1

        # Check for matches
        cleared_tiles, points = self._process_cascades()
        self.current_score += points

        # Calculate reward
        reward = float(points)
        if points == 0:
            reward -= 0.5  # Penalty for non-matching move

        terminated = self.current_score >= self.target_score
        truncated = self.current_moves >= self.max_moves and not terminated

        if terminated:
            reward += 10.0 + (self.max_moves - self.current_moves) * 2.0  # Bonus for quick win

        self.history.append({
            "action": action,
            "swap": (p1, p2),
            "cleared_tiles": cleared_tiles,
            "points": points,
            "grid": self.grid.copy(),
            "score": self.current_score,
            "moves_left": self.max_moves - self.current_moves
        })

        return self.grid.copy(), reward, terminated, truncated, self._get_info()

    def clone(self) -> 'ColorMatchPuzzleEnv':
        """Creates a deep copy of the environment state for MCTS tree search rollouts."""
        cloned = ColorMatchPuzzleEnv(
            grid_size=(self.grid_rows, self.grid_cols),
            num_colors=self.num_colors,
            max_moves=self.max_moves,
            target_score=self.target_score
        )
        cloned.grid = self.grid.copy()
        cloned.current_moves = self.current_moves
        cloned.current_score = self.current_score
        cloned.np_random = self.np_random
        return cloned

    def _get_info(self) -> Dict[str, Any]:
        return {
            "moves_used": self.current_moves,
            "moves_left": self.max_moves - self.current_moves,
            "score": self.current_score,
            "target_score": self.target_score,
            "valid_actions_count": len(self.get_valid_actions()),
            "is_deadlock": len(self.get_valid_actions()) == 0
        }

    def _find_matches_on_grid(self, grid: np.ndarray) -> List[Tuple[int, int]]:
        matches = set()
        # Horizontal matches
        for r in range(self.grid_rows):
            for c in range(self.grid_cols - 2):
                color = grid[r, c]
                if color > 0 and grid[r, c+1] == color and grid[r, c+2] == color:
                    matches.update([(r, c), (r, c+1), (r, c+2)])

        # Vertical matches
        for r in range(self.grid_rows - 2):
            for c in range(self.grid_cols):
                color = grid[r, c]
                if color > 0 and grid[r+1, c] == color and grid[r+2, c] == color:
                    matches.update([(r, c), (r+1, c), (r+2, c)])

        return list(matches)

    def _process_cascades(self) -> Tuple[int, int]:
        total_cleared = 0
        total_points = 0

        while True:
            matched_coords = self._find_matches_on_grid(self.grid)
            if not matched_coords:
                break

            total_cleared += len(matched_coords)
            total_points += len(matched_coords) * 10

            # Clear matched tiles
            for r, c in matched_coords:
                self.grid[r, c] = 0

            # Gravity drop
            for c in range(self.grid_cols):
                col_vals = [self.grid[r, c] for r in range(self.grid_rows) if self.grid[r, c] != 0]
                num_empty = self.grid_rows - len(col_vals)
                new_col = [int(self.np_random.integers(1, self.num_colors + 1)) for _ in range(num_empty)] + col_vals
                for r in range(self.grid_rows):
                    self.grid[r, c] = new_col[r]

        return total_cleared, total_points

    def _resolve_matches_silently(self):
        while True:
            matches = self._find_matches_on_grid(self.grid)
            if not matches:
                break
            for r, c in matches:
                self.grid[r, c] = self.np_random.integers(1, self.num_colors + 1)
