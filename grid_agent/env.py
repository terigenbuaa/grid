import grid2op


def make_env(env_name: str, test: bool, seed: int):
    env = grid2op.make(env_name, test=test)
    env.seed(seed)
    return env
