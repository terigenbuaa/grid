import grid2op


def _normalize_list(value):
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.keys())
    if isinstance(value, (list, tuple)):
        return list(value)
    return [str(value)]


def main():
    print("Local environments:")
    local_fn = getattr(grid2op, "list_available_local_env", None)
    if callable(local_fn):
        try:
            local_envs = _normalize_list(local_fn())
        except Exception as exc:  # pragma: no cover - diagnostic helper
            local_envs = []
            print(f"  error: {exc}")
    else:
        local_envs = []
    for name in local_envs:
        print(f"  {name}")
    if not local_envs:
        print("  (none)")

    print("Remote environments:")
    remote_fn = getattr(grid2op, "list_available_remote_env", None)
    if callable(remote_fn):
        try:
            remote_envs = _normalize_list(remote_fn())
        except Exception as exc:  # pragma: no cover - diagnostic helper
            remote_envs = []
            print(f"  error: {exc}")
    else:
        remote_envs = []
    for name in remote_envs:
        print(f"  {name}")
    if not remote_envs:
        print("  (none)")


if __name__ == "__main__":
    main()
