"""A plain online MLP: semi-gradient Q-learning, one SGD step per transition,
no replay and no target network. It is the like-for-like rival for a brain
that also learns from each moment once."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from arena.baselines.common import BaseSocket, RunningNorm
from arena.baselines.dqn import CORE, mlp
from arena.protocol import Action, MotorSpec, NerveSpec


@dataclass(frozen=True)
class MLPConfig:
    lr: float = 0.003
    momentum: float = 0.9
    gamma: float = 0.99
    epsilon: float = 0.1
    hidden: int = 128


class MLPSocket(BaseSocket):
    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int, cfg: MLPConfig,
                 core: Optional[torch.nn.Module] = None) -> None:
        super().__init__(nerves, motor, seed)
        torch.manual_seed(seed)
        self.cfg = cfg
        self.norm = RunningNorm(nerves.size)
        self.q = mlp(nerves.size, motor.size, cfg.hidden)
        if core is not None:
            self.q[CORE] = core
        self.opt = torch.optim.SGD(self.q.parameters(), lr=cfg.lr, momentum=cfg.momentum)

    def _policy(self, obs: np.ndarray, learn: bool) -> Action:
        if learn:
            self.norm.update(obs)
            if self.rng.random() < self.cfg.epsilon:
                return int(self.rng.integers(self.motor.size))
        with torch.no_grad():
            return int(self.q(torch.from_numpy(self.norm(obs))).argmax().item())

    def _learn(self, obs, action, reward, next_obs, terminal, episode_over) -> None:
        with torch.no_grad():
            future = self.q(torch.from_numpy(self.norm(next_obs))).max()
            target = reward + (0.0 if terminal else self.cfg.gamma * float(future))
        value = self.q(torch.from_numpy(self.norm(obs)))[int(action)]
        loss = F.mse_loss(value, torch.tensor(target, dtype=value.dtype))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()


class MLPAgent:
    name = "mlp"

    def __init__(self, cfg: MLPConfig = MLPConfig(), shared: bool = False) -> None:
        """``shared`` keeps one middle layer across worlds, like the brain's core."""
        self.cfg = cfg
        self.shared = shared
        self.core: Optional[torch.nn.Module] = None

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> MLPSocket:
        sock = MLPSocket(nerves, motor, seed, self.cfg, self.core)
        if self.shared:
            self.core = sock.q[CORE]
        return sock
