# Reinforcement Learning GridWorld with Webots

A beginner-friendly reinforcement learning project that compares **Q-Learning**, **SARSA**, and **First-Visit Monte Carlo Control** on a custom 5x5 GridWorld environment, then demonstrates the learned behavior inside a Webots simulation.

## Project Goal

The goal of this project is to understand and compare core tabular reinforcement learning algorithms in a controlled environment.  
The agent starts at the top-left cell, avoids obstacles, and learns a policy to reach the goal state efficiently.

## Environment

- Grid size: `5 x 5`
- Start state: `(0, 0)`
- Goal state: `(4, 4)`
- Obstacles: `(1, 1)`, `(2, 2)`, `(3, 1)`
- Actions: up, down, left, right
- Reward design:
  - Goal: `+10`
  - Normal movement: `-0.1`
  - Wall or obstacle hit: `-1`

## Algorithms Implemented

- Q-Learning
- SARSA
- First-Visit Monte Carlo Control
- Epsilon-greedy exploration
- Q-table training and policy extraction
- Algorithm comparison using training time, success rate, steps, and reward

## Key Results

All three algorithms learned a valid path to the goal.

| Algorithm | Success Rate | Average Steps to Goal | Average Reward |
|---|---:|---:|---:|
| Q-Learning | 100% | 8 | 9.3 |
| SARSA | 100% | 8 | 9.3 |
| First-Visit Monte Carlo | 100% | 8 | 9.3 |

## Repository Structure

```text
.
├── rl_gridworld_training.ipynb
├── src/
│   └── webots_rl_controller.py
├── webots_project/
│   ├── controllers/
│   └── worlds/
├── reports/
│   └── reinforcement_learning_gridworld_report.pdf
├── requirements.txt
└── README.md
```

## How to Run the Notebook

```bash
pip install -r requirements.txt
jupyter notebook rl_gridworld_training.ipynb
```

## How to Run the Webots Simulation

1. Open Webots.
2. Open the world file inside:
   ```text
   webots_project/worlds/Final_Project_RL.wbt
   ```
3. Run the simulation.
4. The controller trains and demonstrates the learned policy.

## What I Learned

- Difference between on-policy and off-policy learning.
- How epsilon-greedy exploration affects learning.
- How Monte Carlo updates differ from TD learning.
- How to connect reinforcement learning logic with a simulator.

## Notes

This is an academic entry-level project focused on learning and demonstrating reinforcement learning fundamentals.  
It is not intended to be a production robotics system.
