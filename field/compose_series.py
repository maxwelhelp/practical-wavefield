"""Run composition controls at equal real-tick budgets for paired primitive seeds."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from .compose import run_composition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primitive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--ticks", type=int, default=640000)
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    queue = deque((seed, strategy) for seed in range(args.first_seed, args.first_seed + args.pairs)
                  for strategy in ("hierarchy", "flat"))
    active = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while queue or active:
            while queue and len(active) < args.workers:
                seed, strategy = queue.popleft()
                primitive = args.primitive_root / (f"r1.3-s{seed}" if args.pilot else f"s{seed}-adaptive")
                primitive /= f"segment-{args.episodes:07}/state.pkl"
                output = args.output / f"s{seed}-{strategy}"
                hierarchy = None
                if strategy == "dictionary":
                    hierarchy = args.output / f"s{seed}-hierarchy" / f"segment-{args.ticks:07}/state.pkl"
                future = pool.submit(run_composition, primitive, strategy, args.ticks, output, hierarchy)
                active[future] = seed, strategy
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                seed, strategy = active.pop(future)
                future.result()
                if strategy == "hierarchy":
                    queue.append((seed, "dictionary"))


if __name__ == "__main__":
    main()
