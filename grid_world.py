"""10 x 10 grid-world environment for the robot navigation project.

The API follows the familiar Gym style so that Q-Learning / DQN agents can
be plugged in later without changes:

    state = env.reset()
    state, reward, done, info = env.step(action)

Coordinates are (row, col); row 0 is the top row.
"""
import numpy as np

from environment.obstacle_generator import (
    EMPTY, OBSTACLE, generate_obstacles, is_reachable, shortest_path_length,
)

# --- Actions ---------------------------------------------------------------
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = {UP: "Up", DOWN: "Down", LEFT: "Left", RIGHT: "Right"}
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
N_ACTIONS = 4

# --- Reward system (starting values from the project brief; tune freely) ----
DEFAULT_REWARDS = {
    "goal": 100.0,       # reaches destination
    "closer": 2.0,       # valid move that reduces Manhattan distance to goal
    "step": -1.0,        # any other valid move
    "obstacle": -10.0,   # tries to enter an obstacle (robot stays put)
    "boundary": -10.0,   # tries to leave the grid (robot stays put)
    "timeout": -20.0,    # exceeds maximum steps (added to that step's reward)
}

# Events reported in info["event"]
EV_MOVED, EV_CLOSER = "moved", "closer"
EV_OBSTACLE, EV_BOUNDARY = "obstacle", "boundary"
EV_GOAL, EV_TIMEOUT = "goal", "timeout"


class GridWorld:
    def __init__(self, size=10, obstacle_density=0.2, max_steps=100,
                 rewards=None, random_start=False, random_goal=False,
                 seed=None):
        """
        Args:
            size:             grid is size x size.
            obstacle_density: fraction of cells that are obstacles.
            max_steps:        episode is cut off after this many steps.
            rewards:          dict overriding entries of DEFAULT_REWARDS.
            random_start:     pick a new start cell every reset.
            random_goal:      pick a new destination every reset.
            seed:             seed for reproducible layouts.
        """
        self.size = size
        self.obstacle_density = obstacle_density
        self.max_steps = max_steps
        self.rewards = dict(DEFAULT_REWARDS)
        if rewards:
            self.rewards.update(rewards)
        self.random_start = random_start
        self.random_goal = random_goal
        self.rng = np.random.default_rng(seed)

        self.grid = None
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.robot = self.start
        self.steps = 0
        self.total_reward = 0.0
        self.collisions = 0          # obstacle + boundary attempts this episode
        self.done = False
        self.path = []               # cells visited this episode
        self.reset(new_layout=True)

    # ------------------------------------------------------------------ API
    @property
    def n_actions(self):
        return N_ACTIONS

    @property
    def state_dim(self):
        # robot (2) + goal (2) + flattened obstacle map
        return 4 + self.size * self.size

    def reset(self, new_layout=False):
        """Start a new episode. Set new_layout=True for a fresh random map."""
        if new_layout or self.grid is None:
            self._build_layout()
        elif self.random_start or self.random_goal:
            self._place_start_goal_on_current_layout()

        self.robot = self.start
        self.steps = 0
        self.total_reward = 0.0
        self.collisions = 0
        self.done = False
        self.path = [self.robot]
        return self.get_state()

    def new_layout(self):
        """Generate new random obstacles and reset the episode."""
        return self.reset(new_layout=True)

    def set_layout(self, grid, start, goal):
        """Use a hand-made layout (e.g. for fixed test maps)."""
        grid = np.array(grid, dtype=np.int8)
        if grid.shape != (self.size, self.size):
            raise ValueError("grid shape does not match env size")
        if not is_reachable(grid, tuple(start), tuple(goal)):
            raise ValueError("goal is not reachable from start")
        self.grid, self.start, self.goal = grid, tuple(start), tuple(goal)
        return self.reset()

    def step(self, action):
        """Apply one action. Returns (state, reward, done, info)."""
        if self.done:
            raise RuntimeError("Episode finished; call reset().")
        if action not in ACTION_DELTAS:
            raise ValueError(f"Invalid action {action!r}")

        dr, dc = ACTION_DELTAS[action]
        r, c = self.robot
        nr, nc = r + dr, c + dc
        self.steps += 1

        if not (0 <= nr < self.size and 0 <= nc < self.size):
            # Boundary: robot stays in place
            reward, event = self.rewards["boundary"], EV_BOUNDARY
            self.collisions += 1
        elif self.grid[nr, nc] == OBSTACLE:
            # Collision: robot stays in place, episode continues
            reward, event = self.rewards["obstacle"], EV_OBSTACLE
            self.collisions += 1
        else:
            old_dist = self._manhattan(self.robot, self.goal)
            self.robot = (nr, nc)
            self.path.append(self.robot)
            if self.robot == self.goal:
                reward, event = self.rewards["goal"], EV_GOAL
                self.done = True
            elif self._manhattan(self.robot, self.goal) < old_dist:
                reward, event = self.rewards["closer"], EV_CLOSER
            else:
                reward, event = self.rewards["step"], EV_MOVED

        if not self.done and self.steps >= self.max_steps:
            reward += self.rewards["timeout"]
            event = EV_TIMEOUT
            self.done = True

        self.total_reward += reward
        info = {
            "event": event,
            "steps": self.steps,
            "collisions": self.collisions,
            "total_reward": self.total_reward,
            "success": self.robot == self.goal,
        }
        return self.get_state(), reward, self.done, info

    def get_state(self):
        """Vector for the neural network:
        [robot_row, robot_col, goal_row, goal_col] (scaled to 0-1)
        followed by the flattened obstacle map (0 empty / 1 obstacle)."""
        scale = max(self.size - 1, 1)
        coords = np.array([*self.robot, *self.goal], dtype=np.float32) / scale
        return np.concatenate([coords, self.grid.flatten().astype(np.float32)])

    def shortest_path_length(self):
        """Optimal number of moves from the start (None if unreachable)."""
        return shortest_path_length(self.grid, self.start, self.goal)

    def render_text(self):
        """Quick ASCII view for debugging: R robot, G goal, # obstacle."""
        rows = []
        for r in range(self.size):
            row = ""
            for c in range(self.size):
                if (r, c) == self.robot:
                    row += "R "
                elif (r, c) == self.goal:
                    row += "G "
                elif self.grid[r, c] == OBSTACLE:
                    row += "# "
                else:
                    row += ". "
            rows.append(row.rstrip())
        return "\n".join(rows)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _manhattan(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _pick_start_goal(self, free_cells):
        """Pick start/goal according to the random_* flags."""
        n = self.size
        start = (0, 0) if not self.random_start else None
        goal = (n - 1, n - 1) if not self.random_goal else None
        if start is None:
            start = free_cells[self.rng.integers(len(free_cells))]
        if goal is None:
            candidates = [cell for cell in free_cells if cell != start]
            goal = candidates[self.rng.integers(len(candidates))]
        if start == goal:  # only possible when exactly one is fixed
            candidates = [cell for cell in free_cells if cell != goal]
            start = candidates[self.rng.integers(len(candidates))]
        return start, goal

    def _build_layout(self):
        all_cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        self.start, self.goal = self._pick_start_goal(all_cells)
        self.grid = generate_obstacles(
            self.size, self.obstacle_density, self.start, self.goal, self.rng)

    def _place_start_goal_on_current_layout(self):
        free = [(r, c) for r in range(self.size) for c in range(self.size)
                if self.grid[r, c] == EMPTY]
        for _ in range(200):
            start, goal = self._pick_start_goal(free)
            if self.grid[start] == EMPTY and self.grid[goal] == EMPTY \
                    and is_reachable(self.grid, start, goal):
                self.start, self.goal = start, goal
                return
        self._build_layout()  # fall back to a fresh solvable layout
