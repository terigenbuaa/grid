from __future__ import annotations

import argparse
import os
from dataclasses import asdict

import numpy as np

from .config import EnvConfig, FeatureConfig, TrainConfig
from .env import make_env
from .policy import LinearDispatchPolicy


def evaluate_candidate(env, policy: LinearDispatchPolicy, max_steps: int, episodes: int, seed: int) -> float:
    total_reward = 0.0
    for ep in range(episodes):
        env.seed(seed + ep)
        obs = env.reset()
        done = False
        steps = 0
        while not done and steps < max_steps:
            action = policy.act(obs, env.action_space)
            obs, reward, done, _info = env.step(action)
            total_reward += reward
            steps += 1
    return total_reward / episodes


def train(cfg: TrainConfig, env_cfg: EnvConfig, feat_cfg: FeatureConfig):
    np.random.seed(cfg.seed)
    env = make_env(env_cfg.env_name, test=env_cfg.test, seed=env_cfg.seed)
    obs = env.reset()

    n_gen = env.n_gen
    n_features = obs.load_p.size + obs.prod_p.size + obs.rho.size

    policy = LinearDispatchPolicy(n_gen=n_gen, n_features=n_features, feature_cfg=feat_cfg)
    param_dim = policy.get_params().size

    mean = np.zeros(param_dim, dtype=np.float32)
    sigma = np.ones(param_dim, dtype=np.float32) * cfg.init_sigma

    elite_count = max(1, int(cfg.population * cfg.elite_frac))

    best_score = -np.inf
    best_params = mean.copy()

    for iteration in range(cfg.iterations):
        candidates = np.random.randn(cfg.population, param_dim).astype(np.float32) * sigma + mean
        scores = np.zeros(cfg.population, dtype=np.float32)

        for i in range(cfg.population):
            policy.set_params(candidates[i])
            scores[i] = evaluate_candidate(
                env,
                policy,
                max_steps=cfg.max_steps,
                episodes=cfg.episodes_per_candidate,
                seed=cfg.seed + iteration * 100 + i,
            )

        elite_idx = np.argsort(scores)[-elite_count:]
        elite = candidates[elite_idx]
        mean = elite.mean(axis=0)
        sigma = elite.std(axis=0) + 1e-6

        if scores[elite_idx[-1]] > best_score:
            best_score = float(scores[elite_idx[-1]])
            best_params = candidates[elite_idx[-1]].copy()

        print(
            f"Iter {iteration+1}/{cfg.iterations} - best {best_score:.3f} - "
            f"mean {scores.mean():.3f} - elite {scores[elite_idx].mean():.3f}"
        )

    os.makedirs(os.path.dirname(cfg.artifact_path), exist_ok=True)
    np.savez(
        cfg.artifact_path,
        params=best_params,
        env_config=asdict(env_cfg),
        feature_config=asdict(feat_cfg),
        train_config=asdict(cfg),
    )
    print(f"Saved model to {cfg.artifact_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a linear redispatch agent with CEM")
    parser.add_argument("--iterations", type=int, default=TrainConfig.iterations)
    parser.add_argument("--population", type=int, default=TrainConfig.population)
    parser.add_argument("--elite-frac", type=float, default=TrainConfig.elite_frac)
    parser.add_argument("--init-sigma", type=float, default=TrainConfig.init_sigma)
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--episodes", type=int, default=TrainConfig.episodes_per_candidate)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--artifact", type=str, default=TrainConfig.artifact_path)
    parser.add_argument("--env-name", type=str, default=EnvConfig.env_name)
    parser.add_argument("--test", action="store_true", help="Use development/test environment")
    return parser.parse_args()


def main():
    args = parse_args()
    env_cfg = EnvConfig(env_name=args.env_name, test=args.test, seed=args.seed)
    feat_cfg = FeatureConfig()
    train_cfg = TrainConfig(
        iterations=args.iterations,
        population=args.population,
        elite_frac=args.elite_frac,
        init_sigma=args.init_sigma,
        max_steps=args.max_steps,
        episodes_per_candidate=args.episodes,
        seed=args.seed,
        artifact_path=args.artifact,
    )
    train(train_cfg, env_cfg, feat_cfg)


if __name__ == "__main__":
    main()
