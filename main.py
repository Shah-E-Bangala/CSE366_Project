"""Run the robot navigation simulation.

    python main.py                 # play manually / watch a random agent
    python main.py --seed 42       # reproducible obstacle layout
    python main.py --density 0.3   # more obstacles
    python main.py --screenshot out.png   # render one frame and exit

Controls: arrows/WASD move, SPACE random autopilot, R restart,
          G new obstacles, +/- autopilot speed, ESC quit.
"""
import argparse
import os
import random

from environment.grid_world import GridWorld, N_ACTIONS
from visualization.simulation import Simulation


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--size", type=int, default=10, help="grid size (default 10)")
    p.add_argument("--density", type=float, default=0.2,
                   help="obstacle density 0-0.5 (default 0.2)")
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--random-start", action="store_true")
    p.add_argument("--random-goal", action="store_true")
    p.add_argument("--screenshot", metavar="PATH",
                   help="save a rendered frame to PATH and exit")
    return p.parse_args()


def main():
    args = parse_args()
    if args.screenshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    env = GridWorld(size=args.size, obstacle_density=args.density,
                    max_steps=args.max_steps, seed=args.seed,
                    random_start=args.random_start, random_goal=args.random_goal)
    sim = Simulation(env)
    info, last_reward = {}, None

    if args.screenshot:
        # Take a few random steps so the trail and panel are populated
        random.seed(args.seed)
        for _ in range(12):
            if env.done:
                break
            _, last_reward, _, info = env.step(random.randrange(N_ACTIONS))
        sim.draw(info, last_reward)
        sim.save_screenshot(args.screenshot)
        sim.close()
        return

    autopilot, autopilot_fps = False, 8
    running = True
    while running:
        for ev in sim.process_events():
            kind = ev[0]
            if kind == "quit":
                running = False
            elif kind == "action" and not autopilot and not env.done:
                _, last_reward, _, info = env.step(ev[1])
            elif kind == "reset":
                env.reset(); sim.episode += 1
                info, last_reward = {}, None
            elif kind == "new_layout":
                env.new_layout(); sim.episode += 1
                info, last_reward = {}, None
            elif kind == "toggle_autopilot":
                autopilot = not autopilot
            elif kind == "faster":
                autopilot_fps = min(60, autopilot_fps + 2)
            elif kind == "slower":
                autopilot_fps = max(1, autopilot_fps - 2)

        if autopilot:
            if env.done:  # start the next episode automatically
                env.reset(); sim.episode += 1
                info, last_reward = {}, None
            else:
                _, last_reward, _, info = env.step(random.randrange(N_ACTIONS))

        sim.draw(info, last_reward, autopilot, fps=autopilot_fps if autopilot else 30)

    sim.close()


if __name__ == "__main__":
    main()
