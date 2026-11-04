"""PPO following CleanRL's ppo.py: GAE, clipped surrogate, value loss,
entropy bonus, minibatch epochs, advantage normalisation, grad clipping and
linear learning-rate annealing (without it PPO oscillates late in training).
Single environment stream; a time-out bootstraps from the critic."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn

from arena.baselines.common import BaseSocket
from arena.baselines.dqn import mlp
from arena.protocol import Action, MotorSpec, NerveSpec


@dataclass(frozen=True)
class PPOConfig:
    lr: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    rollout: int = 512
    epochs: int = 4
    minibatches: int = 4
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    # CleanRL anneals to zero over the whole run. Every Arena budget is at most
    # this long, so the rival gets the same schedule without being told the task.
    anneal_steps: int = 500_000  # 0 turns annealing off


class PPOSocket(BaseSocket):
    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int, cfg: PPOConfig) -> None:
        super().__init__(nerves, motor, seed)
        torch.manual_seed(seed)
        self.cfg = cfg
        self.actor = mlp(nerves.size, motor.size, cfg.hidden, nn.Tanh)
        self.critic = mlp(nerves.size, 1, cfg.hidden, nn.Tanh)
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(params, lr=cfg.lr, eps=1e-5)
        self.obs: List[np.ndarray] = []
        self.acts: List[int] = []
        self.logps: List[float] = []
        self.vals: List[float] = []
        self.rews: List[float] = []
        self.dones: List[float] = []
        self._pending_logp = 0.0
        self._pending_val = 0.0
        self.steps = 0

    def _value(self, obs: np.ndarray) -> float:
        with torch.no_grad():
            return float(self.critic(torch.from_numpy(obs)).item())

    def _policy(self, obs: np.ndarray, learn: bool) -> Action:
        with torch.no_grad():
            logits = self.actor(torch.from_numpy(obs))
        if not learn:
            return int(logits.argmax().item())
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        self._pending_logp = float(dist.log_prob(action).item())
        self._pending_val = self._value(obs)
        return int(action.item())

    def _learn(self, obs, action, reward, next_obs, terminal, episode_over) -> None:
        if episode_over and not terminal:
            reward += self.cfg.gamma * self._value(next_obs)  # time-out bootstrap
        self.obs.append(obs)
        self.acts.append(int(action))
        self.logps.append(self._pending_logp)
        self.vals.append(self._pending_val)
        self.rews.append(float(reward))
        self.dones.append(float(episode_over))
        self.steps += 1
        if len(self.obs) >= self.cfg.rollout:
            last = 0.0 if episode_over else self._value(next_obs)
            self._update(last)

    def _update(self, last_value: float) -> None:
        cfg = self.cfg
        if cfg.anneal_steps:
            frac = max(0.0, 1.0 - (self.steps - cfg.rollout) / cfg.anneal_steps)
            for group in self.opt.param_groups:
                group["lr"] = frac * cfg.lr
        n = len(self.obs)
        adv = np.zeros(n, np.float32)
        gae, next_val = 0.0, last_value
        for t in reversed(range(n)):
            nonterminal = 1.0 - self.dones[t]
            delta = self.rews[t] + cfg.gamma * next_val * nonterminal - self.vals[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * nonterminal * gae
            adv[t] = gae
            next_val = self.vals[t]
        ret = adv + np.asarray(self.vals, np.float32)
        obs = torch.from_numpy(np.asarray(self.obs, np.float32))
        acts = torch.as_tensor(self.acts)
        old_logp = torch.as_tensor(self.logps, dtype=torch.float32)
        adv_t, ret_t = torch.from_numpy(adv), torch.from_numpy(ret)
        mb = max(1, n // cfg.minibatches)
        for _ in range(cfg.epochs):
            for idx in torch.from_numpy(self.rng.permutation(n)).split(mb):
                self._minibatch(obs[idx], acts[idx], old_logp[idx], adv_t[idx], ret_t[idx])
        for buf in (self.obs, self.acts, self.logps, self.vals, self.rews, self.dones):
            buf.clear()

    def _minibatch(self, obs, acts, old_logp, adv, ret) -> None:
        cfg = self.cfg
        dist = torch.distributions.Categorical(logits=self.actor(obs))
        ratio = (dist.log_prob(acts) - old_logp).exp()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv
        pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
        v_loss = 0.5 * ((self.critic(obs).squeeze(-1) - ret) ** 2).mean()
        loss = pg + cfg.vf_coef * v_loss - cfg.ent_coef * dist.entropy().mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()),
                                 cfg.max_grad_norm)
        self.opt.step()


class PPOAgent:
    name = "ppo"

    def __init__(self, cfg: PPOConfig = PPOConfig()) -> None:
        self.cfg = cfg

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> PPOSocket:
        return PPOSocket(nerves, motor, seed, self.cfg)
