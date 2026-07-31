import pytest
from generator.level_generator import ProceduralLevelGenerator, LevelDifficultyEvaluator

def test_level_generator():
    generator = ProceduralLevelGenerator(grid_size=(4, 4), seed=42)
    level_config = generator.generate_level(num_colors=3, obstacle_density=0.1, max_moves=10, target_score=10)
    
    assert level_config["grid"].shape == (4, 4)
    assert level_config["num_colors"] == 3

def test_level_evaluator():
    generator = ProceduralLevelGenerator(grid_size=(4, 4), seed=42)
    level_config = generator.generate_level(num_colors=3, obstacle_density=0.0, max_moves=10, target_score=5)
    evaluator = LevelDifficultyEvaluator(mcts_simulations=5)
    
    res = evaluator.evaluate_level(level_config, num_episodes=2)
    assert "win_rate_mcts" in res
    assert "difficulty_category" in res
