"""Rival agents. Each is a fair, standard implementation, never a weakened one."""
from __future__ import annotations

from typing import Callable, Dict

from arena.baselines.common import RandomAgent
from arena.baselines.dqn import DQNAgent
from arena.baselines.drive import DriveAgent
from arena.baselines.memory import KNNAgent, LookupAgent
from arena.baselines.mlp import MLPAgent
from arena.baselines.ppo import PPOAgent
from arena.baselines.sac import SACAgent
from arena.baselines.sequence import SeqConfig, SequenceAgent
from arena.protocol import Agent

BASELINES: Dict[str, Callable[[], Agent]] = {
    "random": RandomAgent,
    "lookup": LookupAgent,
    "knn_episodic": KNNAgent,
    "mlp": MLPAgent,
    "dqn": DQNAgent,
    "ppo": PPOAgent,
    "sac": SACAgent,
    "dqn+drive": lambda: DriveAgent(DQNAgent()),
    "ppo+drive": lambda: DriveAgent(PPOAgent()),
    "lookup+drive": lambda: DriveAgent(LookupAgent()),
    "knn_episodic+drive": lambda: DriveAgent(KNNAgent()),
    "gru": lambda: SequenceAgent(SeqConfig(arch="gru")),
    "transformer": lambda: SequenceAgent(SeqConfig(arch="transformer")),
}

__all__ = ["BASELINES"]
