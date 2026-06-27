from controller import Supervisor
import random
import time

# ============================================================
# Webots RL Grid Controller
# Runs Q-Learning, SARSA, and First-Visit Monte Carlo automatically
# ============================================================

SEED = 42
random.seed(SEED)

# The same seed and hyperparameters used in the notebook are reused here.
# This keeps the Webots console results consistent with the notebook results.
# Different optimal paths can exist in GridWorld, so deterministic seeding avoids confusion during grading.

GRID_SIZE = 5
START = (0, 0)
GOAL = (4, 4)
OBSTACLES = {(1, 1), (2, 2), (3, 1)}

ACTIONS = {
    0: (-1, 0),  # UP
    1: (1, 0),   # DOWN
    2: (0, -1),  # LEFT
    3: (0, 1)    # RIGHT
}

ACTION_NAMES = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT"
}

N_STATES = GRID_SIZE * GRID_SIZE
N_ACTIONS = 4

CELL_SIZE = 0.8


# ============================================================
# Environment Functions
# ============================================================

class GridWorld:
    def __init__(self):
        self.agent_pos = START

    def reset(self):
        self.agent_pos = START
        return self.state_id(self.agent_pos)

    def state_id(self, position):
        row, col = position
        return row * GRID_SIZE + col

    def step(self, action):
        row, col = self.agent_pos
        dr, dc = ACTIONS[action]

        next_pos = (row + dr, col + dc)

        outside_grid = (
            next_pos[0] < 0 or next_pos[0] >= GRID_SIZE or
            next_pos[1] < 0 or next_pos[1] >= GRID_SIZE
        )

        hit_obstacle = next_pos in OBSTACLES

        if outside_grid or hit_obstacle:
            next_pos = self.agent_pos
            reward = -1.0
        elif next_pos == GOAL:
            reward = 10.0
        else:
            reward = -0.1

        self.agent_pos = next_pos
        done = self.agent_pos == GOAL

        return self.state_id(self.agent_pos), reward, done


def make_q_table():
    return [[0.0 for _ in range(N_ACTIONS)] for _ in range(N_STATES)]


def best_action(Q, state):
    values = Q[state]
    best_value = max(values)
    return values.index(best_value)


def epsilon_greedy(Q, state, epsilon):
    if random.random() < epsilon:
        return random.randint(0, N_ACTIONS - 1)
    return best_action(Q, state)


def decay_epsilon(epsilon, min_epsilon=0.02, decay_rate=0.997):
    return max(min_epsilon, epsilon * decay_rate)


# ============================================================
# Q-Learning Algorithm: Off-policy TD Control
# ============================================================

def train_q_learning(episodes=3000, alpha=0.15, gamma=0.95, epsilon=1.0, max_steps=100):
    env = GridWorld()
    Q = make_q_table()

    start_time = time.time()

    for episode in range(episodes):
        state = env.reset()
        done = False
        steps = 0

        while not done and steps < max_steps:
            action = epsilon_greedy(Q, state, epsilon)
            next_state, reward, done = env.step(action)

            old_value = Q[state][action]
            next_max = max(Q[next_state])

            Q[state][action] = old_value + alpha * (
                reward + gamma * next_max - old_value
            )

            state = next_state
            steps += 1

        epsilon = decay_epsilon(epsilon)

    training_time = time.time() - start_time
    return Q, training_time


# ============================================================
# SARSA Algorithm: On-policy TD Control
# ============================================================

def train_sarsa(episodes=3000, alpha=0.15, gamma=0.95, epsilon=1.0, max_steps=100):
    env = GridWorld()
    Q = make_q_table()

    start_time = time.time()

    for episode in range(episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon)

        done = False
        steps = 0

        while not done and steps < max_steps:
            next_state, reward, done = env.step(action)
            next_action = epsilon_greedy(Q, next_state, epsilon)

            old_value = Q[state][action]
            next_value = Q[next_state][next_action]

            Q[state][action] = old_value + alpha * (
                reward + gamma * next_value - old_value
            )

            state = next_state
            action = next_action
            steps += 1

        epsilon = decay_epsilon(epsilon)

    training_time = time.time() - start_time
    return Q, training_time


# ============================================================
# First-Visit Monte Carlo Control Algorithm
# ============================================================

def train_monte_carlo(episodes=5000, gamma=0.95, epsilon=1.0, max_steps=100):
    """
    First-Visit Monte Carlo Control.

    The algorithm generates complete episodes, calculates the return G,
    then updates Q(s,a) using the average return for the first visit of
    each state-action pair in that episode.
    """
    env = GridWorld()
    Q = make_q_table()
    returns_sum = {}
    returns_count = {}

    start_time = time.time()

    for episode_index in range(episodes):
        state = env.reset()
        done = False
        steps = 0
        episode = []

        while not done and steps < max_steps:
            action = epsilon_greedy(Q, state, epsilon)
            next_state, reward, done = env.step(action)

            episode.append((state, action, reward))

            state = next_state
            steps += 1

        # First-Visit Monte Carlo must check the first occurrence in the
        # original episode order, not in the reversed return-calculation order.
        # First, calculate a return value G_t for every time step.
        G = 0.0
        returns = []

        for state, action, reward in reversed(episode):
            G = reward + gamma * G
            returns.insert(0, G)

        visited_state_actions = set()

        for index, (state, action, reward) in enumerate(episode):
            state_action = (state, action)

            if state_action not in visited_state_actions:
                visited_state_actions.add(state_action)
                G = returns[index]

                returns_sum[state_action] = returns_sum.get(state_action, 0.0) + G
                returns_count[state_action] = returns_count.get(state_action, 0) + 1

                Q[state][action] = returns_sum[state_action] / returns_count[state_action]

        epsilon = decay_epsilon(epsilon)

    training_time = time.time() - start_time
    return Q, training_time


# ============================================================
# Webots Movement Helpers
# ============================================================

def grid_to_webots(row, col):
    offset = (GRID_SIZE - 1) * CELL_SIZE / 2
    x = col * CELL_SIZE - offset
    z = offset - row * CELL_SIZE
    y = 0.12
    return [x, y, z]


def animate_policy(robot, translation_field, Q, algorithm_name, timestep):
    env = GridWorld()

    state = env.reset()
    row, col = env.agent_pos
    translation_field.setSFVec3f(grid_to_webots(row, col))

    for _ in range(10):
        robot.step(timestep)

    print("\n" + "=" * 60)
    print(f"Starting Webots RL animation using {algorithm_name}")
    print("=" * 60)
    print("Start:", START)
    print("Goal:", GOAL)
    print("Obstacles:", sorted(list(OBSTACLES)))

    done = False
    steps = 0
    total_reward = 0.0
    max_animation_steps = 30
    visited_positions = []

    execution_start_time = time.perf_counter()

    while robot.step(timestep) != -1 and not done and steps < max_animation_steps:
        action = best_action(Q, state)
        next_state, reward, done = env.step(action)

        row, col = env.agent_pos
        visited_positions.append(env.agent_pos)
        translation_field.setSFVec3f(grid_to_webots(row, col))

        steps += 1
        total_reward += reward

        print(
            f"{algorithm_name} | "
            f"Step {steps:02d} | "
            f"Action={ACTION_NAMES[action]:5s} | "
            f"Reward={reward:5.1f} | "
            f"Position={env.agent_pos}"
        )

        state = next_state

        # Slow down animation so it can be seen in Webots
        for _ in range(12):
            robot.step(timestep)

    execution_time_to_goal = time.perf_counter() - execution_start_time

    print(f"{algorithm_name} reached goal:", done)
    print(f"{algorithm_name} total animation steps:", steps)
    print(f"{algorithm_name} total reward:", round(total_reward, 2))
    print(f"{algorithm_name} execution time to goal: {execution_time_to_goal:.6f} seconds")
    print(f"{algorithm_name} visited positions:", visited_positions)

    # Pause between algorithms
    for _ in range(40):
        robot.step(timestep)

    return done, steps, total_reward, execution_time_to_goal


# ============================================================
# Main Webots Program
# ============================================================

def main():
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())

    self_node = robot.getSelf()
    translation_field = self_node.getField("translation")

    print("=" * 60)
    print("Training three algorithms inside Webots controller")
    print("Algorithms: Q-Learning, SARSA, First-Visit Monte Carlo")
    print("=" * 60)

    # Reset the random seed before each algorithm.
    # This matches the notebook behavior and makes the final greedy paths reproducible.
    random.seed(SEED)
    q_learning_Q, q_learning_time = train_q_learning()

    random.seed(SEED)
    sarsa_Q, sarsa_time = train_sarsa()

    random.seed(SEED)
    monte_carlo_Q, monte_carlo_time = train_monte_carlo()

    print("Q-Learning training completed.")
    print("SARSA training completed.")
    print("Monte Carlo training completed.")
    print(f"Q-Learning training time: {q_learning_time:.4f} seconds")
    print(f"SARSA training time: {sarsa_time:.4f} seconds")
    print(f"Monte Carlo training time: {monte_carlo_time:.4f} seconds")

    q_done, q_steps, q_reward, q_exec_time = animate_policy(
        robot,
        translation_field,
        q_learning_Q,
        "Q-Learning",
        timestep
    )

    s_done, s_steps, s_reward, s_exec_time = animate_policy(
        robot,
        translation_field,
        sarsa_Q,
        "SARSA",
        timestep
    )

    mc_done, mc_steps, mc_reward, mc_exec_time = animate_policy(
        robot,
        translation_field,
        monte_carlo_Q,
        "Monte Carlo",
        timestep
    )

    print("\n" + "=" * 60)
    print("Final Webots Comparison")
    print("=" * 60)
    print(f"{'Algorithm':<15} {'Reached Goal':<15} {'Steps':<10} {'Total Reward':<15} {'Execution Time':<18} {'Training Time'}")
    print("-" * 105)
    print(f"{'Q-Learning':<15} {str(q_done):<15} {q_steps:<10} {round(q_reward, 2):<15} {q_exec_time:.6f}s{'':<9} {q_learning_time:.4f}s")
    print(f"{'SARSA':<15} {str(s_done):<15} {s_steps:<10} {round(s_reward, 2):<15} {s_exec_time:.6f}s{'':<9} {sarsa_time:.4f}s")
    print(f"{'Monte Carlo':<15} {str(mc_done):<15} {mc_steps:<10} {round(mc_reward, 2):<15} {mc_exec_time:.6f}s{'':<9} {monte_carlo_time:.4f}s")

    print("\nAll three algorithms finished.")
    print("You can take a screenshot of this console for the report.")

    # Keep simulation running after finishing
    while robot.step(timestep) != -1:
        pass


if __name__ == "__main__":
    main()
