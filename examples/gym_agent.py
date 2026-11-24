"""Put a brain in any Gymnasium environment with a discrete or box action space.

    pip install gymnasium
    python examples/gym_agent.py CartPole-v1 50000

The brain is told only how many numbers it senses and how many actions it has.
Continuous movements come out between -1 and 1 and are scaled to the box's range.
"""
import sys

import gymnasium as gym
import numpy as np

from bib3.easy import Agent


def main() -> None:
    env = gym.make(sys.argv[1] if len(sys.argv) > 1 else "CartPole-v1")
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 50_000
    senses = int(np.prod(env.observation_space.shape))
    continuous = isinstance(env.action_space, gym.spaces.Box)
    actions = int(np.prod(env.action_space.shape)) if continuous else int(env.action_space.n)
    agent = Agent(senses, actions, continuous=continuous)
    obs, _ = env.reset(seed=0)
    reward, total, returns = 0.0, 0.0, []
    for _ in range(steps):
        action = agent.act(obs, reward)
        if continuous:
            low, high = env.action_space.low, env.action_space.high
            action = low + (np.clip(action, -1.0, 1.0) + 1.0) * (high - low) / 2.0
        obs, reward, terminal, truncated, _ = env.step(action)
        total += reward
        if terminal or truncated:
            agent.end(obs, reward, final=terminal)
            returns.append(total)
            if len(returns) % 20 == 0:
                print(f"episode {len(returns):>4}: mean return of the last 20 = {np.mean(returns[-20:]):.1f}")
            (obs, _), reward, total = env.reset(), 0.0, 0.0


if __name__ == "__main__":
    main()
