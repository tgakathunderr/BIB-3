"""The brain: wiring only. One tick = sense, feel, learn, choose."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from bib3.basal_ganglia import BasalGanglia, GangliaConfig, policy
from bib3.cortex.pc import Activity, Core, PredictiveCortex
from bib3.curiosity import BlindNovelty, Novelty
from bib3.drives import Drives
from bib3.forecast import Forecast, ForecastConfig
from bib3.memory import MemoryConfig, WorkingMemory
from bib3.socket import SensoryNorm


@dataclass(frozen=True)
class BrainConfig:
    hidden: Tuple[int, ...] = (128, 128)
    ganglia: GangliaConfig = field(default_factory=GangliaConfig)
    blind_curiosity: bool = False  # control: random signal in place of novelty
    memory: int = 4  # recent inputs the forecast can see; lesion: 1
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    held: MemoryConfig = field(default_factory=MemoryConfig)


class Brain:
    """One brain plugged into one body."""

    def __init__(self, nerves, motor, seed: int, cfg: BrainConfig,
                 cores: Optional[Tuple[Core, Core]] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.norm = SensoryNorm(nerves.size)
        self.drives = Drives(nerves.intero)
        # A frozen cortex could never grow input wiring, so that lesion keeps random wiring.
        empty = not cfg.ganglia.frozen_cortex
        acting, valuing = cores or (None, None)
        self.categorical = nerves.kind == "categorical"
        self.working = WorkingMemory(nerves.size, seed, cfg.held)
        mind = nerves.size + cfg.held.width
        self.actor = PredictiveCortex(mind, cfg.hidden, motor.size, self.rng,
                                      empty_input=empty, core=acting)
        self.critic = PredictiveCortex(mind, cfg.hidden, 1, self.rng, empty_input=empty,
                                       core=valuing)
        self.ganglia = BasalGanglia(self.actor, self.critic, cfg.ganglia)
        self.novelty = (BlindNovelty if cfg.blind_curiosity else Novelty)(nerves.size, seed)
        self.foresight = Forecast(nerves.size, cfg.memory, seed, cfg.forecast, self.categorical,
                                  cfg.held.width)
        self.before: Optional[Tuple[Activity, Activity]] = None
        self.action = 0

    def _scaled(self, obs: np.ndarray, learn: bool) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        if learn:
            self.norm.observe(x)
        return self.norm(x)

    def _choose(self, logits: np.ndarray, learn: bool) -> int:
        if not learn:
            return int(logits.argmax())
        return int(self.rng.choice(len(logits), p=policy(logits)))

    def act(self, obs: np.ndarray, reward: float, learn: bool) -> int:
        felt = reward + self.drives.feel(obs)
        x = self._scaled(obs, learn)
        sensed = np.asarray(obs, dtype=np.float64) if self.categorical else x
        held = self.working.sense(sensed)
        self.foresight.sense(sensed, learn, held)
        novel = self.novelty(x) if learn else 0.0
        mind = np.concatenate([x, held])
        if learn and self.before is not None:
            value = float(self.critic.sweep(mind).output[0])
            self.ganglia.reinforce(self.before, self.action, felt, value, False, False, novel)
        acted, valued = self.actor.sweep(mind), self.critic.sweep(mind)
        self.action = self._choose(acted.output, learn)
        self.before = (acted, valued)
        return self.action

    def end(self, obs: Optional[np.ndarray], reward: float, terminal: bool, learn: bool) -> None:
        felt = reward + self.drives.feel(obs)
        if learn and self.before is not None:
            value, novel = 0.0, 0.0
            if obs is not None and not terminal:
                x = self._scaled(obs, learn)
                mind = np.concatenate([x, self.working.state])
                value, novel = float(self.critic.sweep(mind).output[0]), self.novelty(x)
            self.ganglia.reinforce(self.before, self.action, felt, value, terminal, True, novel)
        self.before = None
        self.drives.rest()
        self.foresight.rest()

    def predict(self) -> np.ndarray:
        guess = self.foresight.expected()
        return guess if self.categorical else self.norm.restore(guess)


class BIB:
    """One brain. Each ``plug`` grows nerves and muscles for that body and joins
    them to the same core, so learning in one body carries to the others."""

    name = "bib3"

    def __init__(self, cfg: BrainConfig = BrainConfig()) -> None:
        self.cfg = cfg
        self.cores: Optional[Tuple[Core, Core]] = None

    def plug(self, nerves, motor, seed: int) -> Brain:
        body = Brain(nerves, motor, seed, self.cfg, self.cores)
        self.cores = (body.actor.core, body.critic.core)
        return body
