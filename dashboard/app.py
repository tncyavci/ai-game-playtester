import os
import sys
import time
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from envs.puzzle_env import ColorMatchPuzzleEnv
from agents.mcts_agent import MCTSPlaytestingAgent
from agents.random_agent import RandomPlaytestingAgent
from generator.level_generator import ProceduralLevelGenerator, LevelDifficultyEvaluator

# Page Configuration
st.set_page_config(
    page_title="Autonomous Game Playtester & Level Balancer",
    page_icon="🕹️",
    layout="wide"
)

st.title("🕹️ Autonomous Game Playtester & AI Level Balancer")
st.markdown("""
**Automated Playtesting, MCTS Solvability Evaluation & Procedural Level Balancing Platform**  
Designed for Rollic (Zynga / Take-Two) AI Engineering Workflows.
""")

# Sidebar Controls
st.sidebar.header("⚙️ Level & Simulation Settings")
grid_rows = st.sidebar.slider("Grid Rows", min_value=4, max_value=8, value=6)
grid_cols = st.sidebar.slider("Grid Cols", min_value=4, max_value=8, value=6)
num_colors = st.sidebar.slider("Tile Colors Count", min_value=3, max_value=6, value=4)
obstacle_density = st.sidebar.slider("Obstacle Density", min_value=0.0, max_value=0.3, value=0.1, step=0.05)
max_moves = st.sidebar.slider("Max Allowed Moves", min_value=10, max_value=40, value=20)
target_score = st.sidebar.slider("Target Win Score", min_value=5, max_value=30, value=15)

mcts_sims = st.sidebar.slider("MCTS Rollout Simulations", min_value=10, max_value=200, value=40, step=10)

# Color Palette Mapping
COLOR_MAP = {
    -1: "#333333",  # Obstacle: Dark Gray
     0: "#FFFFFF",  # Empty: White
     1: "#FF4B4B",  # Red
     2: "#1E88E5",  # Blue
     3: "#4CAF50",  # Green
     4: "#FFC107",  # Yellow
     5: "#9C27B0",  # Purple
     6: "#FF9800"   # Orange
}

def render_board(grid: np.ndarray, title: str = "Game Grid"):
    """Renders the grid board visually using matplotlib."""
    fig, ax = plt.subplots(figsize=(5, 5))
    rows, cols = grid.shape
    
    # Create colored matrix
    rgb_grid = np.zeros((rows, cols, 3))
    for r in range(rows):
        for c in range(cols):
            hex_col = COLOR_MAP.get(int(grid[r, c]), "#CCCCCC")
            rgb_grid[r, c] = [int(hex_col[i:i+2], 16)/255.0 for i in (1, 3, 5)]

    ax.imshow(rgb_grid)
    ax.set_xticks(np.arange(-.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-.5, rows, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=2)
    ax.tick_params(which='both', size=0, labelbottom=False, labelleft=False)
    ax.set_title(title, fontsize=14, fontweight='bold')
    st.pyplot(fig)
    plt.close(fig)

# Initialize Session State
if "level_config" not in st.st_state if hasattr(st, "st_state") else st.session_state:
    generator = ProceduralLevelGenerator(grid_size=(grid_rows, grid_cols), seed=42)
    st.session_state["level_config"] = generator.generate_level(
        num_colors=num_colors,
        obstacle_density=obstacle_density,
        max_moves=max_moves,
        target_score=target_score
    )

# Action Tabs
tab1, tab2, tab3 = st.tabs(["🎮 Playtest & Replay", "📊 Difficulty Analytics", "🤖 Auto-Tune Level"])

with tab1:
    st.subheader("1. Interactive Playtesting Simulation")
    col1, col2 = st.columns([1, 2])

    with col1:
        if st.button("🎲 Generate New Level"):
            generator = ProceduralLevelGenerator(grid_size=(grid_rows, grid_cols))
            st.session_state["level_config"] = generator.generate_level(
                num_colors=num_colors,
                obstacle_density=obstacle_density,
                max_moves=max_moves,
                target_score=target_score
            )
            st.success("New procedural level generated!")

        level_config = st.session_state["level_config"]
        st.write(f"**Grid Size:** {level_config['grid_size']}")
        st.write(f"**Colors:** {level_config['num_colors']} | **Max Moves:** {level_config['max_moves']}")
        st.write(f"**Target Score:** {level_config['target_score']}")
        render_board(level_config["grid"], title="Generated Initial Board")

    with col2:
        if st.button("🚀 Run MCTS Automated Playtest"):
            env = ColorMatchPuzzleEnv(
                grid_size=level_config["grid_size"],
                num_colors=level_config["num_colors"],
                max_moves=level_config["max_moves"],
                target_score=level_config["target_score"],
                custom_grid=level_config["grid"]
            )
            agent = MCTSPlaytestingAgent(num_simulations=mcts_sims)
            
            with st.spinner("Running MCTS Tree Search & Rollouts..."):
                episode_result = agent.run_episode(env)

            st.session_state["episode_result"] = episode_result
            if episode_result["won"]:
                st.balloons()
                st.success(f"🎉 Level Solved in {episode_result['moves_used']} moves! Final Score: {episode_result['total_score']}")
            else:
                st.warning(f"⚠️ Level Failed (Moves Exceeded). Final Score: {episode_result['total_score']} / {level_config['target_score']}")

        if "episode_result" in st.session_state:
            ep_res = st.session_state["episode_result"]
            history = ep_res["history"]
            
            step_idx = st.slider("Replay Move Step", min_value=0, max_value=len(history)-1, value=0)
            current_step = history[step_idx]
            
            st.write(f"**Step {step_idx} / {len(history)-1}** — Moves Left: {current_step['moves_left']} | Score: {current_step['score']}")
            render_board(current_step["grid"], title=f"State at Move {step_idx}")

with tab2:
    st.subheader("2. Level Difficulty & Solvability Evaluation")
    if st.button("📊 Run Batch Evaluation (10 Episodes)"):
        evaluator = LevelDifficultyEvaluator(mcts_simulations=mcts_sims)
        with st.spinner("Evaluating level win rate and bottleneck metrics..."):
            eval_metrics = evaluator.evaluate_level(st.session_state["level_config"], num_episodes=10)

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("MCTS Win Rate", f"{eval_metrics['win_rate_mcts']:.1f}%")
        col_m2.metric("Baseline Random Win Rate", f"{eval_metrics['win_rate_random']:.1f}%")
        col_m3.metric("Avg Moves to Win", f"{eval_metrics['avg_moves_to_win']:.1f}")
        col_m4.metric("Difficulty Tier", eval_metrics['difficulty_category'])

        # Difficulty Distribution Bar Chart
        fig, ax = plt.subplots(figsize=(6, 3))
        agents = ['MCTS Agent', 'Random Baseline']
        win_rates = [eval_metrics['win_rate_mcts'], eval_metrics['win_rate_random']]
        bars = ax.bar(agents, win_rates, color=['#4CAF50', '#FF9800'])
        ax.set_ylabel("Win Rate (%)")
        ax.set_ylim(0, 100)
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, yval + 2, f"{yval:.1f}%", ha='center', fontweight='bold')
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    st.subheader("3. Procedural Level Auto-Tuner")
    st.write("Automatically tunes level obstacle density and color counts until an **Optimal Balanced** difficulty (40% - 70% win rate) is reached.")
    
    target_tier = st.selectbox("Select Target Difficulty Tier", ["Optimal (Balanced)", "Easy", "Hard / Unplayable"])
    
    if st.button("🤖 Auto-Tune Level Parameters"):
        generator = ProceduralLevelGenerator(grid_size=(grid_rows, grid_cols))
        evaluator = LevelDifficultyEvaluator(mcts_simulations=mcts_sims)
        
        with st.spinner("Iteratively tuning procedural level parameters..."):
            tuned_res = evaluator.auto_tune_level(generator, target_category=target_tier, max_iterations=5)
            
        st.session_state["level_config"] = tuned_res["level_config"]
        st.success(f"Tuning Complete in {tuned_res['tuning_iterations']} iterations! Reached Tier: **{tuned_res['difficulty_category']}**")
        st.write(f"**Tuned Win Rate:** {tuned_res['win_rate_mcts']:.1f}%")
        render_board(tuned_res["level_config"]["grid"], title="Tuned Balanced Level Layout")
