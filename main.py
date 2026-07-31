import argparse
from generator.level_generator import ProceduralLevelGenerator, LevelDifficultyEvaluator

def main():
    parser = argparse.ArgumentParser(description="Autonomous Game Playtester & Level Balancer CLI")
    parser.add_argument("--levels", type=int, default=3, help="Number of procedural levels to generate and test")
    parser.add_argument("--episodes", type=int, default=5, help="Playtesting episodes per level")
    parser.add_argument("--mcts-sims", type=int, default=40, help="MCTS tree search simulations per action")
    args = parser.parse_args()

    print("=" * 60)
    print("🕹️  AUTONOMOUS GAME PLAYTESTER & AI LEVEL BALANCER (MCTS)")
    print("=" * 60)
    print(f"Config: {args.levels} levels | {args.episodes} episodes/level | {args.mcts_sims} MCTS sims\n")

    generator = ProceduralLevelGenerator(grid_size=(6, 6), seed=42)
    evaluator = LevelDifficultyEvaluator(mcts_simulations=args.mcts_sims)

    for idx in range(1, args.levels + 1):
        config = generator.generate_level(
            num_colors=4,
            obstacle_density=0.05 * idx,
            max_moves=20,
            target_score=15
        )
        print(f"--- Testing Level {idx} (Obstacles: {config['obstacle_density']:.2f}) ---")
        metrics = evaluator.evaluate_level(config, num_episodes=args.episodes)
        
        print(f"  MCTS Win Rate:       {metrics['win_rate_mcts']:.1f}%")
        print(f"  Baseline Win Rate:   {metrics['win_rate_random']:.1f}%")
        print(f"  Avg Moves to Win:    {metrics['avg_moves_to_win']:.1f}")
        print(f"  Difficulty Category: {metrics['difficulty_category']}\n")

    print("=" * 60)
    print("✅ Automated Playtesting Batch Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
