"""Less-is-more Variable Neighborhood Search (LIM-VNS)."""

from __future__ import annotations

import argparse
import math

from vns import (
    N, T, Assignment, SearchResult, SearchRun, build_arg_parser,
    calculate_slot_loads, decode_solution, run_experiments as run_search,
)


SHAKE_MAX = 5
LOCAL_SEARCH_MAX_TRIALS = 50
MAX_NO_IMPROVE = 10
MAX_STAGNATION = 60
RESTART_TRIALS = 1000


def random_initial_solution(run: SearchRun) -> Assignment:
    """Return the first complete feasible assignment."""
    while True:
        assignment = [0] * N
        jobs = list(range(N))
        run.rng.shuffle(jobs)
        for index in jobs:
            slots = list(range(1, T + 1))
            run.rng.shuffle(slots)
            for slot in slots:
                assignment[index] = slot
                run.check_time()
                if calculate_slot_loads(decode_solution(assignment, partial=True)) is not None:
                    break
            else:
                break
        else:
            return assignment


def shake_insert(run: SearchRun, assignment: Assignment, strength: int) -> Assignment:
    candidate = assignment[:]
    for _ in range(strength):
        index = run.rng.randrange(N)
        choices = [slot for slot in range(1, T + 1) if slot != candidate[index]]
        if choices:
            candidate[index] = run.rng.choice(choices)
    return candidate


def local_search(run: SearchRun, assignment: Assignment, cost: float) -> tuple[Assignment, float]:
    rng = run.rng
    failures = 0
    while failures < MAX_NO_IMPROVE:
        for _ in range(LOCAL_SEARCH_MAX_TRIALS):
            candidate = assignment[:]
            if rng.random() < 0.5 and len(set(assignment)) > 1:
                first, second = rng.sample(range(N), 2)
                if assignment[first] == assignment[second]:
                    continue
                candidate[first], candidate[second] = assignment[second], assignment[first]
            else:
                index = rng.randrange(N)
                slots = [slot for slot in range(1, T + 1) if slot != assignment[index]]
                if not slots:
                    return assignment, cost
                candidate[index] = rng.choice(slots)
            value = run.cost(candidate)
            if value < cost:
                assignment, cost = candidate, value
                failures = 0
                break
        else:
            failures += 1
    return assignment, cost


def simplified_vns(
    initial_assignment: Assignment | None,
    time_limit: float,
    *,
    seed: int = 1,
) -> SearchResult:
    run = SearchRun(time_limit, seed)
    try:
        if initial_assignment is None:
            initial_assignment = random_initial_solution(run)
        current = initial_assignment[:]
        cost = run.cost(current)
        if not math.isfinite(cost):
            raise ValueError("Infeasible initial assignment.")
        strength, stagnation = 1, 0
        while True:
            previous = run.best_cost
            candidate = shake_insert(run, current, strength)
            candidate, value = local_search(run, candidate, run.cost(candidate))
            if value < cost:
                current, cost = candidate, value
            if cost < previous:
                strength, stagnation = 1, 0
            else:
                strength = strength % SHAKE_MAX + 1
                stagnation += 1
            if stagnation >= MAX_STAGNATION:
                stagnation = 0
                for _ in range(RESTART_TRIALS):
                    candidate = [run.rng.randint(1, T) for _ in range(N)]
                    value = run.cost(candidate)
                    if math.isfinite(value):
                        current, cost = local_search(run, candidate, value)
                        strength = 1
                        break
    except TimeoutError:
        return run.result()


def run_experiments(args: argparse.Namespace) -> None:
    run_search(args, simplified_vns)


def main() -> None:
    run_experiments(build_arg_parser(__doc__).parse_args())


if __name__ == "__main__":
    main()
