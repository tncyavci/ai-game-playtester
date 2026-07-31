# Autonomous Game Playtester & AI Level Balancer (`ai-game-playtester`)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-Custom_Env-green.svg)](https://gymnasium.farama.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, production-grade **Autonomous Game Playtesting & AI Level Balancing Platform** designed specifically for hyper-casual and puzzle mobile game engineering workflows (e.g. Rollic / Zynga / Take-Two style titles like *Color Block Jam*, *Crowd Express*, *Timeline Up*).

This platform leverages **Monte Carlo Tree Search (MCTS)** with Upper Confidence Bounds (UCB1) rollouts, a custom **Gymnasium** grid puzzle environment, procedural content generation (PCG), and a **Streamlit** interactive visualization dashboard to predict level solvability, detect bottleneck states, and auto-tune difficulty curves.

---

## 🕹️ Architecture & System Design

```
+-----------------------------------------------------------------------------------+
|                        Procedural Level Generator & Tuner                         |
|             (Configurable Grid Sizes, Colors, Obstacle Density & Moves)           |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------+-----------------------------------------+
|                  Custom Gymnasium Environment (puzzle_env.py)                      |
|                  - State: 2D Grid Matrix (Colors & Obstacles)                    |
|                  - Action Space: Adjacent Tile Swaps & Match Cascades             |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------+-----------------------------------------+
|                  MCTS & Baseline Playtesting Agents (agents/)                     |
|                  1. Selection (UCB1 Exploration/Exploitation)                    |
|                  2. Expansion (Valid Action Branching)                            |
|                  3. Simulation (Random Rollout Depth)                             |
|                  4. Backpropagation (Win/Score Value Propagation)                  |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------+-----------------------------------------+
|                  Streamlit Interactive Analytics Dashboard                        |
|                  - Replay Animation & Move Logs                                   |
|                  - Difficulty Metrics (MCTS Win Rate vs Random Baseline)          |
|                  - Bottleneck & Solvability Classification (Easy/Balanced/Hard)   |
+-----------------------------------------------------------------------------------+
```

---

## ✨ Key Features

1. **Custom Gymnasium Environment (`envs/puzzle_env.py`)**:
   - Follows standard `gymnasium.Env` specifications with `reset()`, `step(action)`, observation matrices, and reward function rewards.
   - Handles tile cascading, gravity drops, and match clears.
2. **Monte Carlo Tree Search Agent (`agents/mcts_agent.py`)**:
   - 4-stage search algorithm (Selection via UCB1, Expansion, Simulation Rollouts, Backpropagation).
   - Computes theoretical level solvability, optimal move paths, and deadlock rates.
3. **Procedural Level Generator & Auto-Tuner (`generator/level_generator.py`)**:
   - Automatically categorizes levels into difficulty tiers:
     - 🟢 **Easy**: Win Rate $\ge 90\%$
     - 🟡 **Optimal (Balanced)**: Win Rate $40\% - 70\%$
     - 🔴 **Hard / Unplayable**: Win Rate $< 10\%$
   - Auto-tunes obstacle density and color counts to hit target difficulty budgets.
4. **Streamlit Replay & Analytics Dashboard (`dashboard/app.py`)**:
   - Interactive web interface for running live playtests, stepping through animated move replays, and viewing difficulty heatmaps.

---

## 🚀 Quickstart Guide

### 1. Installation

```bash
git clone https://github.com/tncyavci/ai-game-playtester.git
cd ai-game-playtester
pip install -r requirements.txt
```

### 2. Run Automated Unit Tests

```bash
pytest
```

### 3. Run CLI Batch Playtesting Simulation

```bash
python main.py --levels 3 --episodes 5 --mcts-sims 40
```

### 4. Launch Streamlit Web Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 📊 Benchmark Evaluation Example

| Level ID | Obstacle Density | MCTS Win Rate | Random Baseline | Difficulty Tier |
| :--- | :--- | :--- | :--- | :--- |
| Level 1 | 0.05 | 100.0% | 40.0% | 🟢 Easy |
| Level 2 | 0.10 | 60.0% | 10.0% | 🟡 Optimal (Balanced) |
| Level 3 | 0.25 | 0.0% | 0.0% | 🔴 Hard / Unplayable |

---

## 📄 License

Distributed under the MIT License.
