"""DQN following CleanRL's dqn.py (Huang et al. 2022): replay buffer, target
network, linear epsilon schedule, Adam, MSE TD loss. A proper rival: it
learns from every transition, including zero-reward ones."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arena.baselines.common import BaseSocket
from arena.protocol import Action, MotorSpec, NerveSpec


@dataclass(frozen=True)
class DQNConfig:
    lr: float = 2.5e-4
    gamma: float = 0.99
    buffer: int = 50_000
    batch: int = 128
    learning_starts: int = 1_000
    train_every: int = 4
    target_every: int = 500
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 25_000
    hidden: int = 128


def mlp(inp: int, out: int, hidden: int, act: type = nn.ReLU) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), act(), nn.Linear(hidden, hidden), act(),
                         nn.Linear(hidden, out))


CORE = 2  # the hidden-to-hidden layer of ``mlp``


class DQNSocket(BaseSocket):
    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int, cfg: DQNConfig,
                 core: Optional[Tuple[nn.Module, nn.Module]] = None) -> None:
        super().__init__(nerves, motor, seed)
        torch.manual_seed(seed)
        self.cfg = cfg
        self.q = mlp(nerves.size, motor.size, cfg.hidden)
        self.target = mlp(nerves.size, motor.size, cfg.hidden)
        if core is not None:
            self.q[CORE], self.target[CORE] = core
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        n = nerves.size
        self.obs_buf = np.zeros((cfg.buffer, n), np.float32)
        self.next_buf = np.zeros((cfg.buffer, n), np.float32)
        self.act_buf = np.zeros(cfg.buffer, np.int64)
        self.rew_buf = np.zeros(cfg.buffer, np.float32)
        self.done_buf = np.zeros(cfg.buffer, np.float32)
        self.size = 0
        self.steps = 0

    def _epsilon(self) -> float:
        frac = min(1.0, self.steps / self.cfg.eps_decay_steps)
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def _policy(self, obs: np.ndarray, learn: bool) -> Action:
        if learn and self.rng.random() < self._epsilon():
            return int(self.rng.integers(self.motor.size))
        with torch.no_grad():
            return int(self.q(torch.from_numpy(obs)).argmax().item())

    def _learn(self, obs, action, reward, next_obs, terminal, episode_over) -> None:
        i = self.size % self.cfg.buffer
        self.obs_buf[i], self.next_buf[i] = obs, next_obs
        self.act_buf[i], self.rew_buf[i] = int(action), reward
        self.done_buf[i] = float(terminal)
        self.size += 1
        self.steps += 1
        if self.steps < self.cfg.learning_starts:
            return
        if self.steps % self.cfg.train_every == 0:
            self._update()
        if self.steps % self.cfg.target_every == 0:
            self.target.load_state_dict(self.q.state_dict())

    def _update(self) -> None:
        idx = self.rng.integers(0, min(self.size, self.cfg.buffer), self.cfg.batch)
        obs = torch.from_numpy(self.obs_buf[idx])
        nxt = torch.from_numpy(self.next_buf[idx])
        act = torch.from_numpy(self.act_buf[idx])
        rew = torch.from_numpy(self.rew_buf[idx])
        done = torch.from_numpy(self.done_buf[idx])
        with torch.no_grad():
            target = rew + self.cfg.gamma * self.target(nxt).max(1).values * (1.0 - done)
        pred = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        loss = F.mse_loss(pred, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()


class DQNAgent:
    name = "dqn"

    def __init__(self, cfg: DQNConfig = DQNConfig(), shared: bool = False) -> None:
        """``shared`` keeps one middle layer across worlds, like the brain's core."""
        self.cfg = cfg
        self.shared = shared
        self.core: Optional[Tuple[nn.Module, nn.Module]] = None

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> DQNSocket:
        sock = DQNSocket(nerves, motor, seed, self.cfg, self.core)
        if self.shared:
            self.core = (sock.q[CORE], sock.target[CORE])
        return sock
