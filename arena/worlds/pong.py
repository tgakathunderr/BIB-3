"""W2: a real, moving game of single-paddle Pong.

The paddle sits on the left wall. Sensors report raw positions and
velocities only, never the ball-to-paddle distance. +1 for each return,
-1 and episode end on a miss. Episodes are capped so a perfect player
cannot run forever.
"""
from __future__ import annotations

import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

PADDLE_HALF = 0.12
PADDLE_SPEED = 0.06
BALL_SPEED = 0.045
MAX_STEPS = 600


class PongWorld(World):
    name = "pong"
    kind = "control"
    nerves = NerveSpec(size=5)  # ball_x, ball_y, ball_vx, ball_vy, paddle_y
    motor = MotorSpec(size=3)  # down, stay, up

    def reset(self) -> np.ndarray:
        self.t = 0
        self.paddle = 0.0
        self.bx = float(self.rng.uniform(0.3, 0.9))
        self.by = float(self.rng.uniform(-0.9, 0.9))
        angle = self.rng.uniform(-0.8, 0.8)
        self.vx = -BALL_SPEED * np.cos(angle)
        self.vy = BALL_SPEED * np.sin(angle)
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.array([self.bx, self.by, self.vx / BALL_SPEED,
                         self.vy / BALL_SPEED, self.paddle], dtype=np.float32)

    def step(self, action: Action) -> StepResult:
        self.t += 1
        self.paddle = float(np.clip(self.paddle + (int(action) - 1) * PADDLE_SPEED, -1.0, 1.0))
        self.bx += self.vx
        self.by += self.vy
        if abs(self.by) > 1.0:
            self.by = float(np.sign(self.by) * 2.0 - self.by)
            self.vy = -self.vy
        if self.bx >= 1.0:
            self.bx = 2.0 - self.bx
            self.vx = -self.vx
        reward, terminal = 0.0, False
        if self.bx <= 0.0:
            if abs(self.by - self.paddle) <= PADDLE_HALF:
                reward = 1.0
                self.bx = -self.bx
                angle = self.rng.uniform(-0.8, 0.8)
                self.vx = BALL_SPEED * np.cos(angle)
                self.vy = BALL_SPEED * np.sin(angle)
            else:
                reward, terminal = -1.0, True
        truncated = not terminal and self.t >= MAX_STEPS
        return self._obs(), reward, terminal, truncated
