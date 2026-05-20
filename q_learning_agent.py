from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_actions: int = 4,
        alpha: float = 0.15,
        gamma: float = 0.97,
        epsilon: float = 1.0,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.9995,
        seed: int | None = None,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q: dict[tuple[int, int], float] = {}

    def _q(self, state: int, action: int) -> float:
        return self.q.get((state, action), 0.0)

    def _max_q(self, state: int) -> float:
        return max(self._q(state, a) for a in range(self.n_actions))

    def state_from_env(self, env) -> int:
        return env.state_index()

    def choose_action(self, state: int, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        values = [self._q(state, a) for a in range(self.n_actions)]
        return int(np.argmax(values))

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool):
        current = self._q(state, action)
        best_next = 0.0 if done else self._max_q(next_state)
        target = reward + self.gamma * best_next
        key = (state, action)
        self.q[key] = current + self.alpha * (target - current)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    @property
    def n_known_states(self) -> int:
        return len({s for s, _ in self.q})

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_actions": self.n_actions,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "q": dict(self.q),
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path, seed: int | None = None) -> QLearningAgent:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        agent = cls(
            n_actions=payload["n_actions"],
            alpha=payload["alpha"],
            gamma=payload["gamma"],
            epsilon=payload["epsilon"],
            epsilon_min=payload["epsilon_min"],
            epsilon_decay=payload["epsilon_decay"],
            seed=seed,
        )
        agent.q = dict(payload["q"])
        return agent
