import pytest
from envs.puzzle_env import ColorMatchPuzzleEnv
from agents.mcts_agent import MCTSPlaytestingAgent
from agents.random_agent import RandomPlaytestingAgent

def test_random_agent():
    env = ColorMatchPuzzleEnv(grid_size=(4, 4), num_colors=3, max_moves=5, target_score=10)
    agent = RandomPlaytestingAgent()
    res = agent.run_episode(env)
    
    assert "won" in res
    assert res["moves_used"] <= 5

def test_mcts_agent_select_action():
    env = ColorMatchPuzzleEnv(grid_size=(4, 4), num_colors=3, max_moves=5, target_score=10)
    env.reset(seed=42)
    agent = MCTSPlaytestingAgent(num_simulations=10, max_rollout_depth=5)
    action = agent.select_action(env)
    
    assert isinstance(action, int)
    assert 0 <= action < env.action_space.n
