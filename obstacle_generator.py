"""Random obstacle generation for the grid world.

Grid convention: a NumPy array of shape (size, size), dtype int8.
    0 = empty cell
    1 = obstacle
Positions are (row, col) tuples; row 0 is the top of the screen.
"""
from collections import deque

import numpy as np

EMPTY = 0
OBSTACLE = 1

_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def shortest_path_length(grid, start, goal):
    """Breadth-first search. Returns number of moves from start to goal,
    or None if the goal cannot be reached."""
    size = grid.shape[0]
    if grid[start] == OBSTACLE or grid[goal] == OBSTACLE:
        return None
    if start == goal:
        return 0
    seen = {start}
    queue = deque([(start, 0)])
    while queue:
        (r, c), dist = queue.popleft()
        for dr, dc in _NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and (nr, nc) not in seen \
                    and grid[nr, nc] != OBSTACLE:
                if (nr, nc) == goal:
                    return dist + 1
                seen.add((nr, nc))
                queue.append(((nr, nc), dist + 1))
    return None


def is_reachable(grid, start, goal):
    return shortest_path_length(grid, start, goal) is not None


def generate_obstacles(size, density, start, goal, rng=None, max_tries=1000):
    """Create a random obstacle layout.

    Args:
        size:     grid width/height.
        density:  fraction of cells that become obstacles (0.0 - 0.5).
        start:    (row, col) of the robot; never blocked.
        goal:     (row, col) of the destination; never blocked.
        rng:      optional numpy Generator for reproducibility.
        max_tries: attempts before giving up on finding a solvable layout.

    The layout is guaranteed to have at least one path from start to goal,
    so every episode is solvable.
    """
    if not 0.0 <= density <= 0.5:
        raise ValueError("density must be between 0.0 and 0.5")
    if rng is None:
        rng = np.random.default_rng()

    free_cells = [(r, c) for r in range(size) for c in range(size)
                  if (r, c) != tuple(start) and (r, c) != tuple(goal)]
    n_obstacles = min(int(round(density * size * size)), len(free_cells))

    for _ in range(max_tries):
        grid = np.zeros((size, size), dtype=np.int8)
        chosen = rng.choice(len(free_cells), size=n_obstacles, replace=False)
        for idx in chosen:
            grid[free_cells[idx]] = OBSTACLE
        if is_reachable(grid, tuple(start), tuple(goal)):
            return grid
    raise RuntimeError(
        f"Could not generate a solvable layout with density={density} "
        f"after {max_tries} tries; try a lower density.")
