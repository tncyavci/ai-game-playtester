import pytest
import numpy as np
from envs.puzzle_env import ColorMatchPuzzleEnv

def test_puzzle_env_reset():
    env = ColorMatchPuzzleEnv(grid_size=(4, 4), num_colors=3, max_moves=10, target_score=10)
    grid, info = env.reset(seed=42)
    
    assert grid.shape == (4, 4)
    assert info["moves_used"] == 0
    assert info["score"] == 0

def test_puzzle_env_step():
    env = ColorMatchPuzzleEnv(grid_size=(4, 4), num_colors=3, max_moves=10, target_score=10)
    env.reset(seed=42)
    valid_actions = env.get_valid_actions()
    
    assert len(valid_actions) > 0
    action = valid_actions[0]
    next_grid, reward, terminated, truncated, info = env.step(action)
    
    assert next_grid.shape == (4, 4)
    assert info["moves_used"] == 1

def test_puzzle_env_clone():
    env = ColorMatchPuzzleEnv(grid_size=(4, 4), num_colors=3)
    env.reset(seed=42)
    cloned = env.clone()
    
    assert np.array_equal(env.grid, cloned.grid)
    assert env.current_moves == cloned.current_moves
