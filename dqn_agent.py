from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from random import Random
from typing import Deque

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:
    raise ImportError(
        "PyTorch nie jest zainstalowany. Uruchom: uv pip install torch --index-url https://download.pytorch.org/whl/cu128"
    ) from e


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool


class QNetwork(nn.Module):
    def __init__(self, obs_shape: tuple[int, int, int], n_actions: int = 4):
        super().__init__()
        h, w, c = obs_shape
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        flat = 64 * h * w
        self.head = nn.Sequential(
            nn.Linear(flat, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )
        self._obs_shape = obs_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 1, 2)
        x = self.conv(x)
        x = x.flatten(start_dim=1)
        return self.head(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def push(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int, rng: Random) -> list[Transition]:
        return rng.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        n_actions: int = 4,
        device: str | torch.device = "cpu",
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        batch_size: int = 64,
        buffer_capacity: int = 50_000,
        target_sync: int = 500,
        seed: int | None = None,
    ):
        self.device = torch.device(device)
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_sync = target_sync
        self._step_count = 0

        self.policy_net = QNetwork(obs_shape, n_actions).to(self.device)
        self.target_net = QNetwork(obs_shape, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(buffer_capacity)
        self.rng = Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def _obs_tensor(self, obs: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        return t

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        with torch.no_grad():
            q = self.policy_net(self._obs_tensor(obs))
            return int(q.argmax(dim=1).item())

    def remember(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.replay.push(Transition(obs, action, reward, next_obs, done))

    def learn(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None

        batch = self.replay.sample(self.batch_size, self.rng)
        obs = torch.from_numpy(np.stack([t.obs for t in batch])).float().to(self.device)
        actions = torch.tensor([t.action for t in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=self.device)
        next_obs = torch.from_numpy(np.stack([t.next_obs for t in batch])).float().to(
            self.device
        )
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32, device=self.device)

        q_values = self.policy_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim=1)[0]
            target = rewards + self.gamma * next_q * (1.0 - dones)

        loss = F.mse_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._step_count += 1
        if self._step_count % self.target_sync == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy_state": self.policy_net.state_dict(),
                "target_state": self.target_net.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "obs_shape": self.policy_net._obs_shape,
                "n_actions": self.n_actions,
                "gamma": self.gamma,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cpu") -> DQNAgent:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        agent = cls(
            obs_shape=tuple(ckpt["obs_shape"]),
            n_actions=ckpt["n_actions"],
            device=device,
            gamma=ckpt["gamma"],
            epsilon=ckpt["epsilon"],
            epsilon_min=ckpt["epsilon_min"],
            epsilon_decay=ckpt["epsilon_decay"],
        )
        agent.policy_net.load_state_dict(ckpt["policy_state"])
        agent.target_net.load_state_dict(ckpt["target_state"])
        agent.optimizer.load_state_dict(ckpt["optimizer_state"])
        return agent
