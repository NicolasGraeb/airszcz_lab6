from __future__ import annotations

from collections import deque
from enum import IntEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Tile(IntEnum):
    EMPTY = 0
    WALL = 1
    TRAP = 2
    LAVA = 3
    KEY = 4
    DOOR = 5
    GOAL = 6


class DungeonEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"], "render_fps": 8}
    _layout_cache: dict[int, dict] = {}

    def __init__(
        self,
        size: int = 10,
        max_steps: int = 250,
        n_traps: int = 10,
        n_lava: int = 4,
        n_walls: int = 28,
        render_mode: str | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        self.size = size
        self.max_steps = max_steps
        self.n_traps = n_traps
        self.n_lava = n_lava
        self.n_walls = n_walls
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(size, size, 5), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)
        self.grid = np.zeros((size, size), dtype=np.int8)
        self.agent_pos = (0, 0)
        self.key_pos: tuple[int, int] | None = None
        self.door_pos: tuple[int, int] | None = None
        self.goal_pos: tuple[int, int] | None = None
        self.has_key = False
        self.door_open = False
        self.steps = 0
        self.enemy_pos = (0, 0)
        self.enemy_patrol: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (0, 0))
        self._enemy_patrol_idx = 0
        self._enemy_move_counter = 0
        self.map_id = 0

    @classmethod
    def prebuild_maps(cls, n_maps: int = 40, base_seed: int = 42, **env_kwargs) -> None:
        for mid in range(n_maps):
            if mid in cls._layout_cache:
                continue
            tmp = cls(seed=base_seed + mid, **env_kwargs)
            tmp.reset(seed=base_seed + mid)
            cls._layout_cache[mid] = {
                "grid": tmp.grid.copy(),
                "agent_pos": tmp.agent_pos,
                "key_pos": tmp.key_pos,
                "door_pos": tmp.door_pos,
                "goal_pos": tmp.goal_pos,
                "enemy_pos": tmp.enemy_pos,
                "enemy_patrol": tmp.enemy_patrol,
            }

    def _load_layout(self, map_id: int) -> None:
        if map_id not in self._layout_cache:
            self.prebuild_maps(n_maps=map_id + 1, base_seed=42)
        layout = self._layout_cache[map_id]
        self.grid = layout["grid"].copy()
        self.agent_pos = layout["agent_pos"]
        self.key_pos = layout["key_pos"]
        self.door_pos = layout["door_pos"]
        self.goal_pos = layout["goal_pos"]
        self.enemy_pos = layout["enemy_pos"]
        self.enemy_patrol = layout["enemy_patrol"]
        self.has_key = False
        self.door_open = False

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size

    def _passable(self, r: int, c: int) -> bool:
        if not self._in_bounds(r, c):
            return False
        t = self.grid[r, c]
        if t == Tile.WALL:
            return False
        if t == Tile.DOOR and not self.door_open:
            return False
        return True

    def _random_cell(self, forbidden: set[tuple[int, int]]) -> tuple[int, int]:
        while True:
            r = int(self._rng.integers(0, self.size))
            c = int(self._rng.integers(0, self.size))
            if (r, c) not in forbidden:
                return (r, c)

    def _bfs_path_exists(self, start: tuple[int, int], targets: list[tuple[int, int]]) -> bool:
        q = deque([start])
        seen = {start}
        target_set = set(targets)
        while q:
            pos = q.popleft()
            if pos in target_set:
                return True
            r, c = pos
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in seen:
                    continue
                if self._passable(nr, nc) or (
                    self.door_open and self.grid[nr, nc] == Tile.DOOR
                ):
                    seen.add((nr, nc))
                    q.append((nr, nc))
                elif (
                    not self.door_open
                    and self._in_bounds(nr, nc)
                    and self.grid[nr, nc] == Tile.DOOR
                ):
                    continue
                elif self._in_bounds(nr, nc) and self.grid[nr, nc] != Tile.WALL:
                    if self.grid[nr, nc] == Tile.DOOR:
                        continue
                    if self.grid[nr, nc] != Tile.LAVA:
                        seen.add((nr, nc))
                        q.append((nr, nc))
        return False

    def _generate_map(self):
        for attempt in range(80):
            self.grid.fill(Tile.EMPTY)
            self.has_key = False
            self.door_open = False

            forbidden: set[tuple[int, int]] = set()
            self.agent_pos = self._random_cell(forbidden)
            forbidden.add(self.agent_pos)

            for _ in range(self.n_walls):
                cell = self._random_cell(forbidden)
                self.grid[cell] = Tile.WALL
                forbidden.add(cell)

            for _ in range(self.n_traps):
                cell = self._random_cell(forbidden)
                self.grid[cell] = Tile.TRAP
                forbidden.add(cell)

            for _ in range(self.n_lava):
                cell = self._random_cell(forbidden)
                self.grid[cell] = Tile.LAVA
                forbidden.add(cell)

            self.key_pos = self._random_cell(forbidden)
            self.grid[self.key_pos] = Tile.KEY
            forbidden.add(self.key_pos)

            self.door_pos = self._random_cell(forbidden)
            self.grid[self.door_pos] = Tile.DOOR
            forbidden.add(self.door_pos)

            self.goal_pos = self._random_cell(forbidden)
            self.grid[self.goal_pos] = Tile.GOAL
            forbidden.add(self.goal_pos)

            ep = self._random_cell(forbidden)
            forbidden.add(ep)
            p1 = self._random_cell(forbidden)
            p2 = self._random_cell(forbidden)
            self.enemy_pos = ep
            self.enemy_patrol = (p1, p2)

            if self._validate_layout():
                return
        raise RuntimeError("Nie udało się wygenerować poprawnej mapy lochu.")

    def _validate_layout(self) -> bool:
        if not self._reachable(self.agent_pos, self.key_pos):
            return False
        saved = (self.has_key, self.door_open)
        self.has_key = True
        self.door_open = True
        ok = self._reachable(self.key_pos, self.door_pos) and self._reachable(
            self.door_pos, self.goal_pos
        )
        self.has_key, self.door_open = saved
        return ok

    def _reachable(self, start: tuple[int, int], goal: tuple[int, int]) -> bool:
        q = deque([start])
        seen = {start}
        while q:
            pos = q.popleft()
            if pos == goal:
                return True
            r, c = pos
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in seen:
                    continue
                if not self._in_bounds(nr, nc):
                    continue
                t = self.grid[nr, nc]
                if t == Tile.WALL or t == Tile.LAVA:
                    continue
                if t == Tile.DOOR and not self.door_open:
                    continue
                seen.add((nr, nc))
                q.append((nr, nc))
        return False

    def _target_pos(self) -> tuple[int, int]:
        if not self.has_key:
            return self.key_pos  # type: ignore
        if not self.door_open:
            return self.door_pos  # type: ignore
        return self.goal_pos  # type: ignore

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros((self.size, self.size, 5), dtype=np.float32)
        ar, ac = self.agent_pos
        obs[ar, ac, 0] = 1.0
        tr, tc = self._target_pos()
        obs[tr, tc, 1] = 1.0
        for r in range(self.size):
            for c in range(self.size):
                t = self.grid[r, c]
                if t in (Tile.TRAP, Tile.LAVA):
                    obs[r, c, 2] = 1.0
                if t == Tile.WALL:
                    obs[r, c, 3] = 1.0
                if t == Tile.DOOR and not self.door_open:
                    obs[r, c, 4] = 1.0
        er, ec = self.enemy_pos
        obs[er, ec, 2] = max(obs[er, ec, 2], 0.8)
        return obs

    def state_features(self) -> tuple:
        ar, ac = self.agent_pos
        tr, tc = self._target_pos()
        dr = int(np.clip(tr - ar, -1, 1)) + 1
        dc = int(np.clip(tc - ac, -1, 1)) + 1
        dist = min(abs(tr - ar) + abs(tc - ac), 9)
        er, ec = self.enemy_pos
        edist = min(abs(er - ar) + abs(ec - ac), 5)
        neigh = []
        for nr, nc in [(ar - 1, ac), (ar + 1, ac), (ar, ac - 1), (ar, ac + 1)]:
            if not self._in_bounds(nr, nc):
                neigh.append(3)
            else:
                t = self.grid[nr, nc]
                if t == Tile.WALL or (t == Tile.DOOR and not self.door_open):
                    neigh.append(2)
                elif t in (Tile.LAVA, Tile.TRAP):
                    neigh.append(1)
                else:
                    neigh.append(0)
        return (
            self.map_id,
            int(self.has_key),
            int(self.door_open),
            dr,
            dc,
            dist,
            edist,
            tuple(neigh),
        )

    def state_index(self) -> int:
        mid, hk, do, dr, dc, dist, edist, neigh = self.state_features()
        idx = mid
        idx = idx * 2 + hk
        idx = idx * 2 + do
        idx = idx * 3 + dr
        idx = idx * 3 + dc
        idx = idx * 10 + dist
        idx = idx * 6 + edist
        for n in neigh:
            idx = idx * 4 + n
        return idx

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        opts = options or {}
        if "map_id" in opts:
            self.map_id = int(opts["map_id"])
        elif seed is not None:
            self.map_id = int(seed - 42) % 40
        else:
            self.map_id = 0

        if self.map_id in self._layout_cache:
            self._load_layout(self.map_id)
        else:
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            self._generate_map()
            self._layout_cache[self.map_id] = {
                "grid": self.grid.copy(),
                "agent_pos": self.agent_pos,
                "key_pos": self.key_pos,
                "door_pos": self.door_pos,
                "goal_pos": self.goal_pos,
                "enemy_pos": self.enemy_pos,
                "enemy_patrol": self.enemy_patrol,
            }

        self.steps = 0
        self._enemy_patrol_idx = 0
        self._enemy_move_counter = 0
        return self._get_obs(), {}

    def _apply_action(self, pos: tuple[int, int], action: int) -> tuple[int, int]:
        r, c = pos
        if action == 0:
            r = max(0, r - 1)
        elif action == 1:
            r = min(self.size - 1, r + 1)
        elif action == 2:
            c = max(0, c - 1)
        elif action == 3:
            c = min(self.size - 1, c + 1)
        nr, nc = r, c
        if self._passable(nr, nc):
            return (nr, nc)
        return pos

    def _move_enemy(self):
        self._enemy_move_counter += 1
        if self._enemy_move_counter % 2 != 0:
            return

        target = self.enemy_patrol[self._enemy_patrol_idx]
        if self.enemy_pos == target:
            self._enemy_patrol_idx = 1 - self._enemy_patrol_idx
            target = self.enemy_patrol[self._enemy_patrol_idx]
        er, ec = self.enemy_pos
        tr, tc = target
        action = 0 if tr < er else (1 if tr > er else (2 if tc < ec else 3))
        self.enemy_pos = self._apply_action(self.enemy_pos, action)

    def step(self, action: int):
        self.steps += 1
        reward = -0.2
        terminated = False
        truncated = False

        new_pos = self._apply_action(self.agent_pos, action)
        r, c = new_pos
        tile = self.grid[r, c]

        if tile == Tile.LAVA:
            reward = -25.0
            terminated = True
        elif tile == Tile.TRAP:
            reward = -6.0
            self.agent_pos = new_pos
        elif tile == Tile.KEY and not self.has_key:
            self.has_key = True
            self.grid[r, c] = Tile.EMPTY
            reward = 8.0
            self.agent_pos = new_pos
        elif tile == Tile.DOOR and self.has_key and not self.door_open:
            self.door_open = True
            self.grid[r, c] = Tile.EMPTY
            reward = 5.0
            self.agent_pos = new_pos
        elif tile == Tile.GOAL and self.door_open:
            reward = 50.0
            terminated = True
            self.agent_pos = new_pos
        else:
            tr, tc = self._target_pos()
            old_d = abs(self.agent_pos[0] - tr) + abs(self.agent_pos[1] - tc)
            self.agent_pos = new_pos
            new_d = abs(r - tr) + abs(c - tc)
            if new_d < old_d:
                reward += 0.3

        if self.enemy_pos == self.agent_pos:
            reward = -20.0
            terminated = True

        self._move_enemy()
        if self.enemy_pos == self.agent_pos and not terminated:
            reward = -20.0
            terminated = True

        if self.steps >= self.max_steps:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, {}

    def render(self):
        symbols = {
            Tile.EMPTY: ".",
            Tile.WALL: "#",
            Tile.TRAP: "^",
            Tile.LAVA: "~",
            Tile.KEY: "K",
            Tile.DOOR: "D",
            Tile.GOAL: "G",
        }
        grid = [[symbols.get(self.grid[r, c], "?") for c in range(self.size)] for r in range(self.size)]
        ar, ac = self.agent_pos
        grid[ar][ac] = "A"
        er, ec = self.enemy_pos
        if grid[er][ec] == ".":
            grid[er][ec] = "E"
        else:
            grid[er][ec] = "!"
        lines = [
            f"key={self.has_key} door_open={self.door_open} steps={self.steps}",
            *[" ".join(row) for row in grid],
        ]
        text = "\n".join(lines)
        if self.render_mode == "human":
            print(text)
        return text
