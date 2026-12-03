# Robot Navigation – Environment (Grid World + Pygame)

The virtual world the DQN robot will live in.

## Setup
```
pip install -r requirements.txt
python main.py
```
Options: `--seed 42`, `--density 0.3`, `--random-start`, `--random-goal`, `--max-steps 150`.

Controls: arrows/WASD move · Space random autopilot · R restart · G new obstacles · +/- speed · Esc quit.

Tests: `python tests/test_environment.py`

## API for the agent teammates
```python
from environment.grid_world import GridWorld
env = GridWorld(size=10, obstacle_density=0.2, max_steps=100, seed=0)
state = env.reset()                      # env.reset(new_layout=True) for a fresh map
state, reward, done, info = env.step(3)  # 0 up, 1 down, 2 left, 3 right
```
- `env.state_dim` = 104 (robot x/y, goal x/y scaled 0–1, then 100 flattened obstacle cells).
- `env.n_actions` = 4.
- `info`: `event` (moved/closer/obstacle/boundary/goal/timeout), `steps`, `collisions`, `total_reward`, `success`.
- `env.shortest_path_length()` gives the optimal move count (handy for metrics / A* comparison).
- Coordinates are `(row, col)`, row 0 at the top.

## Rewards (edit in `DEFAULT_REWARDS` or pass `rewards={...}`)
| Situation | Reward |
|---|---|
| Reaches destination | +100 |
| Valid move closer (Manhattan) | +2 |
| Other valid move | -1 |
| Hits obstacle (stays put, episode continues) | -10 |
| Leaves grid (stays put, episode continues) | -10 |
| Exceeds max steps | -20 (added to that step) |

Obstacle layouts are random but always guaranteed solvable (BFS check).
