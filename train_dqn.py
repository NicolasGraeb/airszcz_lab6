from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dungeon_env import DungeonEnv

DEFAULT_CHECKPOINT = Path("results/dqn_checkpoint.pt")
DEFAULT_METRICS = Path("results/dqn_metrics.json")


def train_dqn(
    episodes: int,
    device: str,
    seed: int = 42,
    n_maps: int = 40,
    learn_every: int = 4,
) -> tuple[object, list[float], list[float]]:
    try:
        from dqn_agent import DQNAgent
    except ImportError:
        print(
            "Zainstaluj PyTorch (CUDA 12.8): "
            "uv pip install torch --index-url https://download.pytorch.org/whl/cu128"
        )
        sys.exit(1)

    env = DungeonEnv(seed=seed)
    DungeonEnv.prebuild_maps(n_maps=n_maps, base_seed=seed)
    obs, _ = env.reset(options={"map_id": 0})
    agent = DQNAgent(
        obs_shape=obs.shape,
        device=device,
        seed=seed,
    )

    episode_rewards: list[float] = []
    losses: list[float] = []

    for ep in range(episodes):
        map_id = ep % n_maps
        obs, _ = env.reset(options={"map_id": map_id})
        total_reward = 0.0
        done = False
        step = 0

        while not done:
            action = agent.select_action(obs, training=True)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.remember(obs, action, reward, next_obs, done)
            if step % learn_every == 0:
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
            obs = next_obs
            total_reward += reward
            step += 1

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        if (ep + 1) % max(1, episodes // 10) == 0:
            tail = np.mean(episode_rewards[-50:]) if len(episode_rewards) >= 50 else np.mean(
                episode_rewards
            )
            print(f"  ep {ep + 1}/{episodes}  eps={agent.epsilon:.3f}  avg50={tail:.2f}")

    return agent, episode_rewards, losses


def evaluate_dqn(agent, episodes: int = 100) -> dict:
    env = DungeonEnv(seed=999)
    DungeonEnv.prebuild_maps(n_maps=40, base_seed=42)
    rewards: list[float] = []
    successes = 0

    for ep in range(episodes):
        obs, _ = env.reset(options={"map_id": ep % 40})
        total_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action = agent.select_action(obs, training=False)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

        rewards.append(total_reward)
        if terminated and total_reward > 30:
            successes += 1

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": successes / episodes,
        "episode_rewards": rewards,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Trening DQN w DungeonEnv (GPU/CPU).")
    parser.add_argument("--episodes", type=int, default=5000, help="Liczba epizodów")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Urządzenie PyTorch: cuda, cpu",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=100,
        help="Epizody ewaluacji po treningu",
    )
    args = parser.parse_args(argv)

    try:
        import torch
    except ImportError:
        print(
            "PyTorch nie jest zainstalowany. Uruchom: "
            "uv pip install torch --index-url https://download.pytorch.org/whl/cu128"
        )
        sys.exit(1)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA niedostępna — przełączam na cpu.")
        device = "cpu"
    else:
        device = args.device

    print(f"Trening DQN: {args.episodes} epizodów na {device}")
    agent, train_rewards, losses = train_dqn(
        episodes=args.episodes,
        device=device,
        seed=args.seed,
    )

    DEFAULT_CHECKPOINT.parent.mkdir(exist_ok=True)
    agent.save(str(DEFAULT_CHECKPOINT))

    results = evaluate_dqn(agent, episodes=args.eval_episodes)
    summary = {k: v for k, v in results.items() if k != "episode_rewards"}
    summary["episodes_trained"] = args.episodes
    summary["device"] = device
    summary["last_50_train_reward_mean"] = float(np.mean(train_rewards[-50:]))
    if losses:
        summary["mean_loss"] = float(np.mean(losses[-500:]))

    with DEFAULT_METRICS.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Checkpoint: {DEFAULT_CHECKPOINT}")
    print(f"Metryki: {DEFAULT_METRICS}")
    for key, val in summary.items():
        print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")


if __name__ == "__main__":
    main()
