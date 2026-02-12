import numpy as np
from .config import FeatureConfig


def build_features(obs, cfg: FeatureConfig) -> np.ndarray:
    # Concatenate key operational signals (loads, generation, line loading)
    load_p = obs.load_p / cfg.load_scale
    prod_p = obs.prod_p / cfg.prod_scale
    rho = obs.rho / cfg.rho_scale
    feats = np.concatenate([load_p, prod_p, rho]).astype(np.float32)
    # Guard against non-finite values to keep the policy stable
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats
