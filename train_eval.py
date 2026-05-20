from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dungeon_env import DungeonEnv
from q_learning_agent import QLearningAgent

DEFAULT_CHECKPOINT = Path("results/q_checkpoint.pkl")
DEFAULT_METRICS = Path("results/metrics.json")


def print_usage() -> None:
    print(
        """
Lab 6 — Q-learning (CPU). Trening NIE uruchamia się automatycznie.

  uv run python train_eval.py              # pomoc + zapis/odczyt checkpointu
  uv run python train_eval.py --demo       # szybki test: 200 epizodów
  uv run python train_eval.py --train 8000 # pełny trening (samodzielnie)
  uv run python train_eval.py --eval-only  # ewaluacja zapisanego agenta

Checkpoint: results/q_checkpoint.pkl
"""
    )


def train(
    episodes: int = 8000,
    seed: int = 42,
    n_training_maps: int = 40,
) -> tuple[QLearningAgent, list[float]]:
    env = DungeonEnv(seed=seed)
    DungeonEnv.prebuild_maps(n_maps=n_training_maps, base_seed=seed)
    agent = QLearningAgent(
        alpha=0.2,
        gamma=0.98,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9997,
        seed=seed,
    )

    episode_rewards: list[float] = []

    for ep in range(episodes):
        map_id = ep % n_training_maps
        env.reset(options={"map_id": map_id})
        state = agent.state_from_env(env)
        total_reward = 0.0
        done = False

        while not done:
            action = agent.choose_action(state, training=True)
            _, reward, terminated, truncated, _ = env.step(action)
            next_state = agent.state_from_env(env)
            done = terminated or truncated
            agent.learn(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

    return agent, episode_rewards


def evaluate_q_agent(agent, episodes: int = 100, seed: int = 999) -> dict:
    env = DungeonEnv(seed=seed)
    DungeonEnv.prebuild_maps(n_maps=40, base_seed=42)
    rewards: list[float] = []
    successes = 0
    for ep in range(episodes):
        obs, _ = env.reset(options={"map_id": ep % 40})
        total = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.choose_action(obs, training=False)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
        rewards.append(total)
        if terminated and total > 30:
            successes += 1
    return {
        "mean_reward": float(np.mean(rewards)),
        "success_rate": successes / episodes,
        "episode_rewards": rewards,
    }


def evaluate(
    agent: QLearningAgent,
    episodes: int = 100,
    seed: int = 999,
    render_first: bool = False,
) -> dict:
    env = DungeonEnv(seed=seed)
    DungeonEnv.prebuild_maps(n_maps=40, base_seed=42)
    rewards: list[float] = []
    steps_list: list[int] = []
    successes = 0

    for ep in range(episodes):
        env.reset(options={"map_id": ep % 40})
        if render_first and ep == 0:
            env.render_mode = "human"
            print("\n--- Przykładowa mapa testowa ---")
            print(env.render())

        state = agent.state_from_env(env)
        total_reward = 0.0
        steps = 0
        terminated = truncated = False

        while not (terminated or truncated):
            action = agent.choose_action(state, training=False)
            _, reward, terminated, truncated, _ = env.step(action)
            state = agent.state_from_env(env)
            total_reward += reward
            steps += 1

        rewards.append(total_reward)
        steps_list.append(steps)
        if terminated and total_reward > 30:
            successes += 1

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_steps": float(np.mean(steps_list)),
        "success_rate": successes / episodes,
        "episode_rewards": rewards,
    }


def save_metrics(results: dict, train_tail: list[float] | None = None) -> Path:
    out_dir = DEFAULT_METRICS.parent
    out_dir.mkdir(exist_ok=True)
    summary = {k: v for k, v in results.items() if k != "episode_rewards"}
    if train_tail:
        summary["last_100_train_rewards_mean"] = float(np.mean(train_tail[-100:]))
    with DEFAULT_METRICS.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return DEFAULT_METRICS


def run_demo(episodes: int = 200) -> None:
    print(f"Demo Q-learning: {episodes} epizodów...")
    agent, train_rewards = train(episodes=episodes, seed=42)
    agent.save(DEFAULT_CHECKPOINT)
    results = evaluate(agent, episodes=50, seed=999)
    path = save_metrics(results, train_rewards)
    print(f"  znane_stany_q: {agent.n_known_states}")
    print(f"  checkpoint: {DEFAULT_CHECKPOINT}")
    print(f"  metryki: {path}")


def run_train(episodes: int) -> None:
    print(f"Trening Q-learning: {episodes} epizodów...")
    agent, train_rewards = train(episodes=episodes, seed=42)
    agent.save(DEFAULT_CHECKPOINT)
    results = evaluate(agent, episodes=100, seed=999)
    path = save_metrics(results, train_rewards)
    print(f"  znane_stany_q: {agent.n_known_states}")
    print(f"  checkpoint: {DEFAULT_CHECKPOINT}")
    print(f"  metryki: {path}")
    for key, val in {k: v for k, v in results.items() if k != "episode_rewards"}.items():
        print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")


def run_eval_only() -> None:
    if not DEFAULT_CHECKPOINT.exists():
        print(f"Brak checkpointu: {DEFAULT_CHECKPOINT}")
        print("Uruchom najpierw: uv run python train_eval.py --train 8000")
        sys.exit(1)
    agent = QLearningAgent.load(DEFAULT_CHECKPOINT)
    results = evaluate(agent, episodes=100, seed=999, render_first=True)
    path = save_metrics(results)
    print(f"Załadowano: {DEFAULT_CHECKPOINT} (stany Q: {agent.n_known_states})")
    for key, val in {k: v for k, v in results.items() if k != "episode_rewards"}.items():
        print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")
    print(f"Zapisano: {path}")


def default_main() -> None:
    print_usage()
    DEFAULT_CHECKPOINT.parent.mkdir(exist_ok=True)
    if DEFAULT_CHECKPOINT.exists():
        agent = QLearningAgent.load(DEFAULT_CHECKPOINT)
        print(f"Znaleziono checkpoint: {DEFAULT_CHECKPOINT}")
        print(f"  znane_stany_q: {agent.n_known_states}")
        print("Ewaluacja: uv run python train_eval.py --eval-only")
    else:
        agent = QLearningAgent(seed=42)
        agent.save(DEFAULT_CHECKPOINT)
        print(f"Zapisano niewytrenowanego agenta: {DEFAULT_CHECKPOINT}")
        print("Trening: uv run python train_eval.py --train 8000")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Q-learning w DungeonEnv — trening tylko na wyraźne żądanie."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Szybki sanity check: 200 epizodów treningu + krótka ewaluacja",
    )
    parser.add_argument(
        "--train",
        type=int,
        metavar="EPISODES",
        help="Pełny trening (np. 8000–15000 epizodów); zapisuje checkpoint",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Ewaluacja istniejącego checkpointu (bez treningu)",
    )
    args = parser.parse_args(argv)

    if args.demo:
        run_demo()
    elif args.train is not None:
        run_train(args.train)
    elif args.eval_only:
        run_eval_only()
    else:
        default_main()


if __name__ == "__main__":
    main()
