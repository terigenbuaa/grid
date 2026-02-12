from __future__ import annotations

import argparse
import numpy as np

from .config import EnvConfig, FeatureConfig, EvalConfig
from .env import make_env
from .policy import LinearDispatchPolicy


def evaluate(cfg: EvalConfig, env_cfg: EnvConfig, feat_cfg: FeatureConfig):
    env = make_env(env_cfg.env_name, test=True, seed=env_cfg.seed)
    obs = env.reset()
    print(f"env max_episode_duration: {env.max_episode_duration}")
    print(f"eval max_steps: {cfg.max_steps}")

    n_gen = env.n_gen
    n_features = obs.load_p.size + obs.prod_p.size + obs.rho.size

    policy = LinearDispatchPolicy(n_gen=n_gen, n_features=n_features, feature_cfg=feat_cfg)
    data = np.load(cfg.artifact_path, allow_pickle=True)
    policy.set_params(data["params"])

    scores = []
    steps_list = []
    limit_list = []
    for ep in range(cfg.episodes):
        env.seed(cfg.seed + ep)
        obs = env.reset()
        episode_limit = getattr(obs, "max_step", None)
        if episode_limit is None:
            episode_limit = env.max_episode_duration
        episode_limit = min(cfg.max_steps, int(episode_limit))
        done = False
        total_reward = 0.0
        steps = 0
        while not done and steps < cfg.max_steps:
            action = policy.act(obs, env.action_space)
            obs, reward, done, _info = env.step(action)
            total_reward += reward
            steps += 1
        scores.append(total_reward)
        steps_list.append(steps)
        limit_list.append(episode_limit)
        survival_rate = steps / episode_limit if episode_limit > 0 else 0.0
        print(
            f"Episode {ep+1}/{cfg.episodes} reward: {total_reward:.3f} "
            f"steps: {steps} limit: {episode_limit} survival: {survival_rate:.2%}"
        )

    print(
        f"Average reward: {float(np.mean(scores)):.3f} "
        f"avg steps: {float(np.mean(steps_list)):.1f} "
        f"avg limit: {float(np.mean(limit_list)):.1f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained redispatch agent")
    parser.add_argument("--episodes", type=int, default=EvalConfig.episodes)
    parser.add_argument("--max-steps", type=int, default=EvalConfig.max_steps)
    parser.add_argument("--seed", type=int, default=EvalConfig.seed)
    parser.add_argument("--artifact", type=str, default=EvalConfig.artifact_path)
    parser.add_argument("--env-name", type=str, default=EnvConfig.env_name)
    return parser.parse_args()


def main():
    args = parse_args()
    env_cfg = EnvConfig(env_name=args.env_name, test=True, seed=args.seed)
    feat_cfg = FeatureConfig()
    eval_cfg = EvalConfig(
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        artifact_path=args.artifact,
    )
    evaluate(eval_cfg, env_cfg, feat_cfg)


if __name__ == "__main__":
    main()
