"""Tests for the grid-world environment. Run from the RobotNavigation folder:

    python tests/test_environment.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.grid_world import (  # noqa: E402
    DEFAULT_REWARDS as R, DOWN, GridWorld, LEFT, RIGHT, UP,
)
from environment.obstacle_generator import (  # noqa: E402
    generate_obstacles, is_reachable, shortest_path_length,
)


def empty_env(size=10, **kw):
    env = GridWorld(size=size, **kw)
    env.set_layout(np.zeros((size, size)), (0, 0), (size - 1, size - 1))
    return env


def test_basic_move():
    env = empty_env()
    _, r, done, info = env.step(RIGHT)  # (0,0)->(0,1): closer to (9,9)
    assert env.robot == (0, 1) and r == R["closer"] and not done
    _, r, _, info = env.step(DOWN)
    assert env.robot == (1, 1) and r == R["closer"] and info["event"] == "closer"
    _, r, _, info = env.step(UP)  # moving away from the goal: plain step cost
    assert env.robot == (0, 1) and r == R["step"] and info["event"] == "moved"


def test_boundary():
    env = empty_env()
    _, r, done, info = env.step(UP)
    assert env.robot == (0, 0) and r == R["boundary"] and not done
    assert info["event"] == "boundary" and env.collisions == 1
    env.step(LEFT)
    assert env.collisions == 2


def test_obstacle():
    env = empty_env()
    grid = np.zeros((10, 10)); grid[0, 1] = 1
    env.set_layout(grid, (0, 0), (9, 9))
    _, r, done, info = env.step(RIGHT)
    assert env.robot == (0, 0) and r == R["obstacle"] and not done
    assert info["event"] == "obstacle"


def test_goal():
    env = empty_env(size=3)
    for a in (RIGHT, RIGHT, DOWN):
        env.step(a)
    _, r, done, info = env.step(DOWN)
    assert done and r == R["goal"] and info["success"]


def test_timeout():
    env = empty_env(max_steps=5)
    for _ in range(4):
        env.step(UP)
    _, r, done, info = env.step(UP)
    assert done and info["event"] == "timeout"
    assert r == R["boundary"] + R["timeout"] and not info["success"]


def test_step_after_done_raises():
    env = empty_env(max_steps=1)
    env.step(UP)
    try:
        env.step(UP)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_state_vector():
    env = GridWorld(seed=1)
    s = env.get_state()
    assert s.shape == (env.state_dim,) == (104,)
    assert s.dtype == np.float32 and s.min() >= 0 and s.max() <= 1


def test_obstacles_always_solvable():
    rng = np.random.default_rng(0)
    for density in (0.1, 0.2, 0.3, 0.4):
        for _ in range(50):
            g = generate_obstacles(10, density, (0, 0), (9, 9), rng)
            assert g[0, 0] == 0 and g[9, 9] == 0
            assert g.sum() == round(density * 100)
            assert is_reachable(g, (0, 0), (9, 9))


def test_seed_reproducible():
    a, b = GridWorld(seed=7), GridWorld(seed=7)
    assert (a.grid == b.grid).all()
    a.new_layout(); b.new_layout()
    assert (a.grid == b.grid).all()


def test_random_start_goal():
    env = GridWorld(seed=3, random_start=True, random_goal=True)
    for _ in range(100):
        env.reset(new_layout=bool(_ % 5 == 0))
        assert env.start != env.goal
        assert env.grid[env.start] == 0 and env.grid[env.goal] == 0
        assert is_reachable(env.grid, env.start, env.goal)


def test_shortest_path():
    assert shortest_path_length(np.zeros((10, 10)), (0, 0), (9, 9)) == 18
    wall = np.zeros((3, 3)); wall[:, 1] = 1
    assert shortest_path_length(wall, (0, 0), (0, 2)) is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
