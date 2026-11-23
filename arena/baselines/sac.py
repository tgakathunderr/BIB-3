"""Soft actor-critic following CleanRL's sac_continuous_action.py (Haarnoja et
al. 2018): twin Q networks with targets, a squashed Gaussian policy, an entropy
weight tuned to a target, replay, Adam. The specialist for continuous control.
Movements it sends lie in [-1, 1] on every dimension."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arena.baselines.common import BaseSocket
from arena.baselines.dqn import mlp
from arena.protocol import Action, MotorSpec, NerveSpec

LOG_STD = (-5.0, 2.0)


@dataclass(frozen=True)
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    batch: int = 256
    buffer: int = 100_000
    learning_starts: int = 5_000
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    policy_every: int = 2
    hidden: int = 256


class Actor(nn.Module):
    def __init__(self, inp: int, out: int, hidden: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mean, self.log_std = nn.Linear(hidden, out), nn.Linear(hidden, out)

    def forward(self, x: torch.Tensor):
        h = self.body(x)
        low, high = LOG_STD
        log_std = low + 0.5 * (high - low) * (torch.tanh(self.log_std(h)) + 1)
        return self.mean(h), log_std

    def sample(self, x: torch.Tensor):
        mean, log_std = self(x)
        normal = torch.distributions.Normal(mean, log_std.exp())
        raw = normal.rsample()
        action = torch.tanh(raw)
        log_prob = (normal.log_prob(raw) - torch.log(1 - action.pow(2) + 1e-6)).sum(1, keepdim=True)
        return action, log_prob, torch.tanh(mean)


class SACSocket(BaseSocket):
    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int, cfg: SACConfig) -> None:
        super().__init__(nerves, motor, seed)
        torch.manual_seed(seed)
        self.cfg = cfg
        n, m = nerves.size, motor.size
        self.actor = Actor(n, m, cfg.hidden)
        self.qs = [mlp(n + m, 1, cfg.hidden) for _ in range(2)]
        self.targets = [mlp(n + m, 1, cfg.hidden) for _ in range(2)]
        for q, t in zip(self.qs, self.targets):
            t.load_state_dict(q.state_dict())
        self.q_opt = torch.optim.Adam([p for q in self.qs for p in q.parameters()], lr=cfg.q_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.policy_lr)
        self.target_entropy = -float(m)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.q_lr)
        self.obs_buf = np.zeros((cfg.buffer, n), np.float32)
        self.next_buf = np.zeros((cfg.buffer, n), np.float32)
        self.act_buf = np.zeros((cfg.buffer, m), np.float32)
        self.rew_buf = np.zeros(cfg.buffer, np.float32)
        self.done_buf = np.zeros(cfg.buffer, np.float32)
        self.size = 0
        self.steps = 0

    def _policy(self, obs: np.ndarray, learn: bool) -> Action:
        if learn and self.steps < self.cfg.learning_starts:
            return self.rng.uniform(-1.0, 1.0, self.motor.size)
        with torch.no_grad():
            sampled, _, mean = self.actor.sample(torch.as_tensor(obs)[None])
        return (sampled if learn else mean)[0].numpy().astype(np.float64)

    def _learn(self, obs: np.ndarray, action: Action, reward: float,
               next_obs: np.ndarray, terminal: bool, episode_over: bool) -> None:
        i = self.steps % self.cfg.buffer
        self.obs_buf[i], self.next_buf[i] = obs, next_obs
        self.act_buf[i], self.rew_buf[i], self.done_buf[i] = action, reward, float(terminal)
        self.size = min(self.size + 1, self.cfg.buffer)
        self.steps += 1
        if self.steps >= self.cfg.learning_starts:
            self._update()

    def _q(self, nets, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], 1)
        return [q(x) for q in nets]

    def _update(self) -> None:
        cfg = self.cfg
        idx = self.rng.integers(0, self.size, cfg.batch)
        obs, nxt = torch.as_tensor(self.obs_buf[idx]), torch.as_tensor(self.next_buf[idx])
        act = torch.as_tensor(self.act_buf[idx])
        rew = torch.as_tensor(self.rew_buf[idx])[:, None]
        done = torch.as_tensor(self.done_buf[idx])[:, None]
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            next_act, next_logp, _ = self.actor.sample(nxt)
            soft = torch.min(*self._q(self.targets, nxt, next_act)) - alpha * next_logp
            target = rew + cfg.gamma * (1 - done) * soft
        q_loss = sum(F.mse_loss(q, target) for q in self._q(self.qs, obs, act))
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()
        if self.steps % cfg.policy_every == 0:
            for _ in range(cfg.policy_every):  # CleanRL's delayed updates, made up for
                new_act, logp, _ = self.actor.sample(obs)
                actor_loss = (alpha * logp - torch.min(*self._q(self.qs, obs, new_act))).mean()
                self.actor_opt.zero_grad()
                actor_loss.backward()
                self.actor_opt.step()
                with torch.no_grad():
                    _, logp, _ = self.actor.sample(obs)
                alpha_loss = (-self.log_alpha.exp() * (logp + self.target_entropy)).mean()
                self.alpha_opt.zero_grad()
                alpha_loss.backward()
                self.alpha_opt.step()
                alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            for q, t in zip(self.qs, self.targets):
                for p, tp in zip(q.parameters(), t.parameters()):
                    tp.mul_(1 - cfg.tau).add_(cfg.tau * p)


class SACAgent:
    name = "sac"

    def __init__(self, cfg: SACConfig = SACConfig()) -> None:
        self.cfg = cfg

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> SACSocket:
        if motor.kind != "continuous":
            raise ValueError("soft actor-critic here drives continuous motors only")
        return SACSocket(nerves, motor, seed, self.cfg)
