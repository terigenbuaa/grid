from __future__ import annotations

import numpy as np

from .config import FeatureConfig
from .features import build_features


class LinearDispatchPolicy:
    def __init__(self, n_gen: int, n_features: int, feature_cfg: FeatureConfig):
        self.n_gen = n_gen
        self.n_features = n_features
        self.feature_cfg = feature_cfg
        self.weights = np.zeros((n_gen, n_features), dtype=np.float32)
        self.bias = np.zeros(n_gen, dtype=np.float32)

    def set_params(self, flat: np.ndarray):
        expected = self.n_gen * self.n_features + self.n_gen
        if flat.size != expected:
            raise ValueError(f"Expected {expected} params, got {flat.size}")
        w_end = self.n_gen * self.n_features
        self.weights = flat[:w_end].reshape(self.n_gen, self.n_features).astype(np.float32)
        self.bias = flat[w_end:].astype(np.float32)

    def get_params(self) -> np.ndarray:
        return np.concatenate([self.weights.reshape(-1), self.bias]).astype(np.float32)

    def act(self, obs, action_space) -> object:
        feats = build_features(obs, self.feature_cfg)
        # Compute in float64 to reduce overflow risk, then sanitize.
        # Grid2Op / pandapower can leave FP exception flags set; suppress spurious warnings here.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            raw = self.weights.astype(np.float64) @ feats.astype(np.float64) + self.bias.astype(np.float64)
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # Apply redispatch bounds
        max_up = obs.gen_max_ramp_up
        max_down = obs.gen_max_ramp_down
        redispatch = np.clip(raw, -max_down, max_up)

        # Respect redispatchable mask
        if hasattr(obs, "gen_redispatchable"):
            mask = obs.gen_redispatchable.astype(bool)
            redispatch = redispatch * mask

        return action_space({"redispatch": redispatch})
