"""Run the paired, preconfigured main series with dependency-aware scheduling."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

from .dynamics import Config
from .run import run


def start_job(seed, radius, strategy, episodes, root):
    name = f"s{seed}-{strategy}"
    start = int(strategy == "donor")
    replay = None
    if strategy in {"replay", "shuffled"}:
        source = "donor" if strategy == "replay" else "adaptive"
        replay = root / f"s{seed}-{source}"
    config = Config(seed, radius, strategy="adaptive" if start else strategy, start=start)
    run(config, episodes, root / name, replay=replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", required=True, type=float)
    parser.add_argument("--first-seed", type=int, default=201)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results/main"))
    parser.add_argument("--controls", choices=("primary", "all"), default="all")
    args = parser.parse_args()
    seeds = list(range(args.first_seed, args.first_seed + args.pairs))
    strategies = ["adaptive", "random"]
    if args.controls == "all":
        strategies += ["donor", "frozen", "progress", "error"]
    queue = deque((seed, strategy) for strategy in strategies for seed in seeds)
    active = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while queue or active:
            while queue and len(active) < args.workers:
                seed, strategy = queue.popleft()
                future = pool.submit(start_job, seed, args.radius, strategy, args.episodes, args.output)
                active[future] = seed, strategy
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                seed, strategy = active.pop(future)
                future.result()
                if args.controls == "all" and strategy in {"adaptive", "donor"}:
                    queue.append((seed, "shuffled" if strategy == "adaptive" else "replay"))


if __name__ == "__main__":
    main()
