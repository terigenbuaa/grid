from dataclasses import dataclass


@dataclass
class EnvConfig:
    env_name: str = "rte_case14_redisp" # "l2rpn_case14_sandbox"# "rte_case118_example"
    test: bool = False
    seed: int = 0


@dataclass
class FeatureConfig:
    # Simple feature scaling to keep values in a reasonable range
    load_scale: float = 100.0
    prod_scale: float = 100.0
    rho_scale: float = 1.5


@dataclass
class TrainConfig:
    iterations: int = 25
    population: int = 24
    elite_frac: float = 0.2
    init_sigma: float = 0.5
    max_steps: int = 288
    episodes_per_candidate: int = 1
    seed: int = 0
    artifact_path: str = "artifacts/dispatch_cem.npz"


@dataclass
class EvalConfig:
    episodes: int = 5
    max_steps: int = 288
    seed: int = 1
    artifact_path: str = "artifacts/dispatch_cem.npz"
