# Reinforcement Learning GridWorld with Webots

A reinforcement learning project that compares **Q-Learning**, **SARSA**, and **First-Visit Monte Carlo Control** in a custom 5x5 GridWorld environment, then demonstrates the learned behavior inside a Webots simulation.

## Project Goal

The goal of this project is to understand and compare core tabular reinforcement learning algorithms in a controlled environment.

The agent starts from the top-left cell, avoids obstacles, and learns a policy to reach the goal state efficiently.

## Environment

* Grid size: `5 x 5`
* Start state: `(0, 0)`
* Goal state: `(4, 4)`
* Obstacles: `(1, 1)`, `(2, 2)`, `(3, 1)`
* Actions: up, down, left, right

## Reward Design

* Goal reached: `+10`
* Normal movement: `-0.1`
* Wall or obstacle hit: `-1`

## Algorithms Implemented

* Q-Learning
* SARSA
* First-Visit Monte Carlo Control
* Epsilon-greedy exploration
* Q-table training
* Policy extraction
* Algorithm comparison using training time, success rate, steps, and reward

## Key Results

All three algorithms learned a valid path to the goal in the tested GridWorld environment.

| Algorithm               | Success Rate | Average Steps to Goal | Average Reward |
| ----------------------- | -----------: | --------------------: | -------------: |
| Q-Learning              |         100% |                     8 |            9.3 |
| SARSA                   |         100% |                     8 |            9.3 |
| First-Visit Monte Carlo |         100% |                     8 |            9.3 |

## Repository Structure

```text
.
├── rl_gridworld_webots.ipynb
├── webots_project/
│   ├── controllers/
│   │   └── Final_Project_RL/
│   │       └── Final_Project_RL.py
│   └── worlds/
│       └── Final_Project_RL.wbt
├── project_report.pdf
├── project_notes.txt
├── .gitignore
└── README.md
```

## How to Run the Notebook

1. Open the notebook file:

```text
rl_gridworld_webots.ipynb
```

2. Run the notebook cells in order.

3. Review the training process, algorithm comparison, Q-table updates, and learned policy.

## How to Run the Webots Simulation

1. Open Webots.
2. Open the world file:

```text
webots_project/worlds/Final_Project_RL.wbt
```

3. Run the simulation.
4. The controller inside the project folder demonstrates the reinforcement learning behavior.

## Project Report

The full project report is included in:

```text
project_report.pdf
```

## What I Learned

* How Q-Learning learns using an off-policy update.
* How SARSA learns using an on-policy update.
* How First-Visit Monte Carlo differs from temporal-difference learning.
* How epsilon-greedy exploration affects learning.
* How to compare reinforcement learning algorithms using practical metrics.
* How to connect reinforcement learning logic with a Webots simulation.

## Tools and Technologies

* Python
* Jupyter Notebook
* NumPy
* Matplotlib
* Webots
* Reinforcement Learning

## Notes

This is an academic entry-level project focused on reinforcement learning fundamentals, algorithm comparison, and simulation-based demonstration.

It is not intended to be a production robotics system.
