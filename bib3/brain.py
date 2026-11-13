"""The brain: wiring only. One tick = sense, feel, learn, choose."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

import numpy as np

from bib3.basal_ganglia import BasalGanglia, GangliaConfig
from bib3.cortex.pc import Activity, Core, PredictiveCortex
from bib3.curiosity import BlindNovelty, Novelty
from bib3.drives import Drives
from bib3.forecast import Forecast, ForecastConfig
from bib3.hippocampus import Hippocampus
from bib3.memory import MemoryConfig, WorkingMemory
from bib3.motor import Move, motor_for
from bib3.socket import SensoryNorm


LESSON_SEED = 17
DREAM_SEED = 29


@dataclass(frozen=True)
class BrainConfig:
    hidden: Tuple[int, ...] = (128, 128)
    ganglia: GangliaConfig = field(default_factory=GangliaConfig)
    blind_curiosity: bool = False  # control: random signal in place of novelty
    memory: int = 4  # recent inputs the forecast can see; lesion: 1
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    held: MemoryConfig = field(default_factory=MemoryConfig)
    habit: float = 3.0  # how strongly remembered lessons speak to action; lesion: 0
    lessons: int = 131_072  # lessons kept; older ones give way, so stale advice passes
    sleep: int = 0  # waking ticks before the brain sleeps at the next pause; off until sleep earns its place
    dreams: int = 200  # lessons replayed in one sleep


class Brain:
    """One brain plugged into one body."""

    def __init__(self, nerves, motor, seed: int, cfg: BrainConfig,
                 cores: Optional[Tuple[Core, Core, Core]] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.norm = SensoryNorm(nerves.size)
        self.drives = Drives(nerves.intero)
        # A frozen cortex could never grow input wiring, so that lesion keeps random wiring.
        empty = not cfg.ganglia.frozen_cortex
        acting, valuing, guessing = cores or (None, None, None)
        self.categorical = nerves.kind == "categorical"
        self.working = WorkingMemory(nerves.size, seed, cfg.held)
        self.actor = PredictiveCortex(nerves.size, cfg.hidden, motor.size, self.rng,
                                      empty_input=empty, core=acting, aside=cfg.held.width)
        self.critic = PredictiveCortex(nerves.size, cfg.hidden, 1, self.rng, empty_input=empty,
                                       core=valuing, aside=cfg.held.width)
        self.motor = motor_for(motor.kind)
        self.ganglia = BasalGanglia(self.actor, self.critic, cfg.ganglia, self.motor)
        self.novelty = (BlindNovelty if cfg.blind_curiosity else Novelty)(seed)
        self.foresight = Forecast(nerves.size, cfg.memory, seed, cfg.forecast, self.categorical,
                                  cfg.held.width, guessing)
        # What dopamine taught in each moment, kept so that one experience can guide the next
        # similar one at once, long before the cortex has slowly learned it.
        self.habit = cfg.habit
        self.lessons = Hippocampus(nerves.size + 1, motor.size, seed + LESSON_SEED,
                                   replace(cfg.forecast.episodes, slots=cfg.lessons),
                                   replayable=True)
        self.cfg = cfg
        self.dreamer = np.random.default_rng(seed + DREAM_SEED)
        self.awake = 0  # ticks of learning since the last sleep
        self.slept = 0
        self.cue = np.zeros(nerves.size + 1)
        self.before: Optional[Tuple[Activity, Activity]] = None
        self.action = 0

    def _scaled(self, obs: np.ndarray, learn: bool) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        if learn:
            self.norm.observe(x)
        return self.norm(x)

    def _value(self, x: np.ndarray) -> float:
        return float(self.critic.sweep(x, self.working.reading).output[0])

    def _reinforce(self, felt: float, value: float, terminal: bool, over: bool,
                   novel: float) -> None:
        dopamine = self.ganglia.reinforce(self.before, self.action, felt, value, terminal, over,
                                          novel)
        self.awake += 1
        if self.habit:
            lesson = dopamine * self.motor.credit(self.before[0].output, self.action)
            self.lessons.store(self.cue, lesson, lasting=True)

    def _intend(self, x: np.ndarray, held: np.ndarray) -> Activity:
        """What the cortex wants to do, plus what similar moments taught."""
        acted = self.actor.sweep(x, held)
        self.cue = np.append(x, 1.0)  # the constant lets strength of sensation count, not only its pattern
        if self.habit:
            acted.output = acted.output + self.habit * self.lessons.advise(self.cue)
        return acted

    def act(self, obs: np.ndarray, reward: float, learn: bool) -> Move:
        felt = reward + self.drives.feel(obs)
        x = self._scaled(obs, learn)
        sensed = np.asarray(obs, dtype=np.float64) if self.categorical else x
        held = self.working.sense(sensed)
        novel = self.novelty(self.foresight.miss(sensed)) if learn else 0.0
        self.foresight.sense(sensed, learn, self.working.state)
        if learn and self.before is not None:
            self._reinforce(felt, self._value(x), False, False, novel)
        acted, valued = self._intend(x, held), self.critic.sweep(x, held)
        self.action = self.motor.choose(acted.output, learn, self.rng)
        self.before = (acted, valued)
        return self.action

    def end(self, obs: Optional[np.ndarray], reward: float, terminal: bool, learn: bool) -> None:
        felt = reward + self.drives.feel(obs)
        if learn and self.before is not None:
            value, novel = 0.0, 0.0
            if obs is not None and not terminal:
                x = self._scaled(obs, learn)
                sensed = np.asarray(obs, dtype=np.float64) if self.categorical else x
                value, novel = self._value(x), self.novelty(self.foresight.miss(sensed))
            self._reinforce(felt, value, terminal, True, novel)
        self.before = None
        self.drives.rest()
        self.foresight.rest()
        if learn and self.cfg.sleep and self.awake >= self.cfg.sleep:
            self.sleep()

    def sleep(self) -> None:
        """Consolidation. Remembered lessons are lived again and taught to the cortex, which
        learns them slowly. A memory hands over only what the cortex took: it fades by the
        share of its advice the cortex now gives by itself, so what the brain does in that
        moment stays the same while the knowledge changes hands."""
        quiet = np.zeros_like(self.working.reading)
        for _ in range(min(self.cfg.dreams, self.lessons.lasting.filled())):
            slot, scene = self.lessons.dream(self.dreamer)
            spoken = self.habit * self.lessons.advise(scene)
            before = self.actor.sweep(scene[:-1], quiet)
            self.ganglia.consolidate(before, spoken)
            moved = self.actor.sweep(scene[:-1], quiet).output - before.output
            taken = float(moved @ spoken) / (float(spoken @ spoken) + 1e-12)
            self.lessons.fade(slot, 1.0 - min(max(taken, 0.0), 1.0))
        self.awake = 0
        self.slept += 1

    def predict(self) -> np.ndarray:
        guess = self.foresight.expected()
        return guess if self.categorical else self.norm.restore(guess)


class BIB:
    """One brain. Each ``plug`` grows nerves and muscles for that body and joins
    them to the same core, so learning in one body carries to the others."""

    name = "bib3"

    def __init__(self, cfg: BrainConfig = BrainConfig()) -> None:
        self.cfg = cfg
        self.cores: Optional[Tuple[Core, Core, Core]] = None

    def plug(self, nerves, motor, seed: int) -> Brain:
        body = Brain(nerves, motor, seed, self.cfg, self.cores)
        self.cores = (body.actor.core, body.critic.core, body.foresight.cortex.core)
        return body
