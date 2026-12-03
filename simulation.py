"""Pygame visualization for the grid world.

Usable on its own (manual / random play via main.py) and later by the
training and evaluation code:

    sim = Simulation(env)
    sim.draw(info)          # draw one frame
    sim.process_events()    # returns list of UI events
"""
import os

import pygame

from environment.grid_world import ACTION_NAMES, DOWN, LEFT, RIGHT, UP
from environment.obstacle_generator import OBSTACLE

# --- Colours ---------------------------------------------------------------
BG = (18, 20, 26)
PANEL_BG = (28, 31, 40)
GRID_LINE = (52, 56, 68)
EMPTY_COL = (236, 238, 242)
OBSTACLE_COL = (92, 99, 116)
OBSTACLE_EDGE = (60, 65, 80)
ROBOT_COL = (34, 170, 90)
ROBOT_EDGE = (18, 110, 58)
GOAL_COL = (40, 100, 235)
TRAIL_COL = (190, 228, 205)
TEXT = (230, 233, 240)
MUTED = (150, 156, 172)
GOOD = (90, 210, 130)
BAD = (240, 100, 100)

EVENT_TEXT = {
    "moved": ("Moved", TEXT),
    "closer": ("Moved closer", GOOD),
    "obstacle": ("Hit obstacle!", BAD),
    "boundary": ("Hit boundary!", BAD),
    "goal": ("Reached destination!", GOOD),
    "timeout": ("Out of steps", BAD),
    None: ("-", MUTED),
}

KEY_TO_ACTION = {
    pygame.K_UP: UP, pygame.K_w: UP,
    pygame.K_DOWN: DOWN, pygame.K_s: DOWN,
    pygame.K_LEFT: LEFT, pygame.K_a: LEFT,
    pygame.K_RIGHT: RIGHT, pygame.K_d: RIGHT,
}


class Simulation:
    def __init__(self, env, cell=60, panel_width=290, title="Robot Navigation"):
        pygame.init()
        pygame.font.init()
        self.env = env
        self.cell = cell
        self.board = env.size * cell
        self.panel_width = panel_width
        self.screen = pygame.display.set_mode((self.board + panel_width, self.board))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 18)
        self.font_small = pygame.font.SysFont("arial", 15)
        self.font_big = pygame.font.SysFont("arial", 22, bold=True)
        self.episode = 1

    # ----------------------------------------------------------- drawing
    def draw(self, info=None, last_reward=None, autopilot=False, fps=None):
        info = info or {}
        self.screen.fill(BG)
        self._draw_board()
        self._draw_panel(info, last_reward, autopilot)
        pygame.display.flip()
        if fps:
            self.clock.tick(fps)

    def _rect(self, cell):
        r, c = cell
        return pygame.Rect(c * self.cell, r * self.cell, self.cell, self.cell)

    def _draw_board(self):
        env, pad = self.env, 3
        for r in range(env.size):
            for c in range(env.size):
                rect = self._rect((r, c))
                inner = rect.inflate(-pad * 2, -pad * 2)
                if env.grid[r, c] == OBSTACLE:
                    pygame.draw.rect(self.screen, OBSTACLE_COL, inner, border_radius=6)
                    pygame.draw.rect(self.screen, OBSTACLE_EDGE, inner, 2, border_radius=6)
                else:
                    pygame.draw.rect(self.screen, EMPTY_COL, inner, border_radius=6)

        # Trail of visited cells
        for cell in env.path[:-1]:
            if cell not in (env.start, env.goal):
                pygame.draw.rect(self.screen, TRAIL_COL,
                                 self._rect(cell).inflate(-pad * 2 - 14, -pad * 2 - 14),
                                 border_radius=6)

        self._draw_goal(env.goal)
        self._draw_robot(env.robot)

        # Start marker (small ring)
        if env.robot != env.start:
            pygame.draw.circle(self.screen, ROBOT_COL,
                               self._rect(env.start).center, self.cell // 6, 2)

    def _draw_goal(self, cell):
        cx, cy = self._rect(cell).center
        rect = self._rect(cell).inflate(-6, -6)
        pygame.draw.rect(self.screen, GOAL_COL, rect, border_radius=6)
        for radius, colour in ((0.30, (255, 255, 255)), (0.20, (220, 50, 50)),
                               (0.10, (255, 255, 255))):
            pygame.draw.circle(self.screen, colour, (cx, cy), int(self.cell * radius))

    def _draw_robot(self, cell):
        rect = self._rect(cell).inflate(-14, -14)
        pygame.draw.rect(self.screen, ROBOT_COL, rect, border_radius=10)
        pygame.draw.rect(self.screen, ROBOT_EDGE, rect, 3, border_radius=10)
        eye_y = rect.y + rect.height * 0.38
        for dx in (0.3, 0.7):
            ex = rect.x + rect.width * dx
            pygame.draw.circle(self.screen, (255, 255, 255), (ex, eye_y), 6)
            pygame.draw.circle(self.screen, (20, 30, 40), (ex, eye_y), 3)
        pygame.draw.line(self.screen, ROBOT_EDGE,
                         (rect.centerx, rect.y), (rect.centerx, rect.y - 4), 3)

    def _draw_panel(self, info, last_reward, autopilot):
        env = self.env
        x0 = self.board
        pygame.draw.rect(self.screen, PANEL_BG, (x0, 0, self.panel_width, self.board))
        x, y = x0 + 18, 16

        def line(text, font=None, colour=TEXT, gap=26):
            nonlocal y
            self.screen.blit((font or self.font).render(text, True, colour), (x, y))
            y += gap

        line("Robot Navigation", self.font_big, gap=34)
        line(f"Episode:  {self.episode}")
        line(f"Steps:  {env.steps} / {env.max_steps}")
        line(f"Total reward:  {env.total_reward:.0f}")
        line(f"Collision attempts:  {env.collisions}")
        label, colour = EVENT_TEXT.get(info.get("event"), EVENT_TEXT[None])
        line(f"Last event:  {label}", colour=colour)
        if last_reward is not None:
            line(f"Last reward:  {last_reward:+.0f}",
                 colour=GOOD if last_reward > 0 else BAD)
        else:
            line("Last reward:  -", colour=MUTED)
        line(f"Robot: {env.robot}   Goal: {env.goal}", self.font_small, MUTED)
        line(f"Mode:  {'Random autopilot' if autopilot else 'Manual'}",
             colour=GOOD if autopilot else TEXT, gap=34)

        if env.done:
            msg = "SUCCESS" if env.robot == env.goal else "EPISODE ENDED"
            line(msg, self.font_big, GOOD if env.robot == env.goal else BAD)
            line("Press R to retry", self.font_small, MUTED, gap=30)
        else:
            y += 30

        line("Controls", self.font, MUTED, gap=24)
        for text in ("Arrows / WASD  move robot",
                     "Space   toggle random autopilot",
                     "R   restart (same map)",
                     "G   generate new obstacles",
                     "+ / -   autopilot speed",
                     "Esc   quit"):
            line(text, self.font_small, MUTED, gap=21)

    # ------------------------------------------------------------ events
    def process_events(self):
        """Returns a list of tuples: ('quit',), ('action', a), ('reset',),
        ('new_layout',), ('toggle_autopilot',), ('faster',), ('slower',)."""
        events = []
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                events.append(("quit",))
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    events.append(("quit",))
                elif e.key in KEY_TO_ACTION:
                    events.append(("action", KEY_TO_ACTION[e.key]))
                elif e.key == pygame.K_r:
                    events.append(("reset",))
                elif e.key == pygame.K_g:
                    events.append(("new_layout",))
                elif e.key == pygame.K_SPACE:
                    events.append(("toggle_autopilot",))
                elif e.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    events.append(("faster",))
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    events.append(("slower",))
        return events

    def save_screenshot(self, path):
        pygame.image.save(self.screen, path)

    def close(self):
        pygame.quit()
