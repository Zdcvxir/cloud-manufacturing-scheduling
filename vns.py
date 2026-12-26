"""Variable Neighborhood Search (VNS) for serial-batch scheduling."""

from __future__ import annotations

import argparse
import math
import random
from time import perf_counter
from typing import Callable, Iterator

import config
from config import N, T, CP_l, L_l, a, c, d_c, k, lam, p_j, seta, tao_l, u, w


INFEASIBLE_COST = math.inf
EPS = 1e-8
FAILURE_FACTOR = k * lam
BLOCK_LEN = math.ceil(0.1 * N)
POSITION_FACTORS = tuple(position**a for position in range(1, N + 1))
JOB_ORDER = tuple(sorted(range(1, N + 1), key=lambda job: p_j[job - 1], reverse=True))

Schedule = dict[int, list[int]]
Assignment = list[int]
SearchResult = tuple[Assignment, float, list[int]]


def build_initial_solution() -> Schedule:
    """Algorithm 3. Test each slot at zero starting age."""
    schedule = {}
    position = 0
    for slot, capacity in enumerate(L_l, 1):
        jobs = []
        load = 0.0
        while position < N:
            job = JOB_ORDER[position]
            trial = load + p_j[job - 1] * POSITION_FACTORS[position]
            if len(jobs) % c == 0:
                trial += seta
            if trial + d_c * (FAILURE_FACTOR * trial) > capacity + EPS:
                break
            jobs.append(job)
            load = trial
            position += 1
        if jobs:
            schedule[slot] = jobs
        if position == N:
            return schedule
    raise RuntimeError("Algorithm 3 could not construct a complete schedule.")


def encode_solution(slot_jobs: Schedule) -> Assignment:
    assignment = [0] * N
    for slot, jobs in slot_jobs.items():
        if not 1 <= slot <= T:
            raise ValueError("Invalid slot.")
        for job in jobs:
            if not 1 <= job <= N or assignment[job - 1]:
                raise ValueError("Invalid or repeated job.")
            assignment[job - 1] = slot
    return assignment


def decode_solution(assignment: Assignment, *, partial: bool = False) -> Schedule:
    if len(assignment) != N:
        raise ValueError("Expected one slot per job.")
    schedule = {}
    for job in JOB_ORDER:
        slot = assignment[job - 1]
        if partial and slot == 0:
            continue
        if not 1 <= slot <= T:
            raise ValueError("Invalid or incomplete assignment.")
        if slot in schedule:
            schedule[slot].append(job)
        else:
            schedule[slot] = [job]
    return {slot: schedule[slot] for slot in sorted(schedule)}


def calculate_slot_loads(schedule: Schedule) -> list[tuple[int, float]] | None:
    position = 0
    loads = []
    for slot, jobs in schedule.items():
        load = ((len(jobs) + c - 1) // c) * seta
        for job in jobs:
            load += p_j[job - 1] * POSITION_FACTORS[position]
            position += 1
        if load + d_c * (FAILURE_FACTOR * load) > L_l[slot - 1] + EPS:
            return None
        loads.append((slot, load))
    return loads


def optimize_maintenance(loads: list[tuple[int, float]]) -> tuple[float, list[int]]:
    """Algorithm 2. Extend each interval without PM until a slot exceeds capacity."""
    count = len(loads)
    best_cost = [0.0] + [math.inf] * count
    predecessor = [-1] * (count + 1)
    base_cost = sum(tao_l[slot - 1] * load + CP_l[slot - 1] for slot, load in loads)

    for start in range(count):
        if best_cost[start] == math.inf:
            continue
        age = repair_cost = 0.0
        for index in range(start, count):
            slot, load = loads[index]
            age += load
            failures = FAILURE_FACTOR * age
            if load + d_c * failures > L_l[slot - 1] + EPS:
                break
            repair_cost += w * failures
            end = index + 1
            cost = best_cost[start] + repair_cost + (u if end < count else 0.0)
            if cost < best_cost[end]:
                best_cost[end] = cost
                predecessor[end] = start

    if best_cost[count] == math.inf:
        return INFEASIBLE_COST, []
    maintenance_slots = []
    end = count
    while end > 0:
        end = predecessor[end]
        if end > 0:
            maintenance_slots.append(loads[end - 1][0])
    return base_cost + best_cost[count], maintenance_slots[::-1]


def evaluate_assignment(assignment: Assignment, *, partial: bool = False) -> tuple[float, list[int]]:
    loads = calculate_slot_loads(decode_solution(assignment, partial=partial))
    if loads is None:
        return INFEASIBLE_COST, []
    return optimize_maintenance(loads)


def evaluate_schedule(schedule: Schedule) -> tuple[float, list[int]]:
    return evaluate_assignment(encode_solution(schedule))


class SearchRun:
    """Keep the best complete assignment, even if time expires during a move."""

    def __init__(self, time_limit: float, seed: int | None):
        self.deadline = perf_counter() + time_limit
        self.rng = random.Random(seed)
        self.best_assignment: Assignment = []
        self.best_cost = math.inf
        self.pm_slots: list[int] = []

    def check_time(self) -> None:
        if perf_counter() >= self.deadline:
            raise TimeoutError

    def cost(self, assignment: Assignment, *, partial: bool = False) -> float:
        self.check_time()
        cost, pm_slots = evaluate_assignment(assignment, partial=partial)
        if not partial and cost < self.best_cost:
            self.best_assignment = assignment[:]
            self.best_cost = cost
            self.pm_slots = pm_slots
        return cost

    def result(self) -> SearchResult:
        if not self.best_assignment:
            raise RuntimeError("No feasible solution found within the time limit.")
        return self.best_assignment, self.best_cost, self.pm_slots


def shake_n1(run: SearchRun, assignment: Assignment) -> Assignment:
    candidate = assignment[:]
    for index in run.rng.sample(range(N), min(2, N)):
        candidate[index] = run.rng.randint(1, T)
    return candidate


def shake_n2(run: SearchRun, assignment: Assignment) -> Assignment:
    candidate = assignment[:]
    size = BLOCK_LEN
    if N >= 2 * size:
        first, second = sorted(run.rng.sample(range(N - 2 * size + 2), 2))
        second += size - 1
        candidate[first:first + size] = assignment[second:second + size]
        candidate[second:second + size] = assignment[first:first + size]
    return candidate


def _reinsert_jobs(run: SearchRun, assignment: Assignment, count: int) -> Assignment:
    slots = sorted(set(assignment))
    if len(slots) < count:
        return assignment[:]
    removed = run.rng.sample(slots, count)
    indices = [job - 1 for slot in removed for job in JOB_ORDER if assignment[job - 1] == slot]
    candidate = assignment[:]
    for index in indices:
        candidate[index] = 0

    def best_insertion(index: int) -> tuple[int, float]:
        best = second = math.inf
        best_slot = 0
        for slot in range(1, T + 1):
            candidate[index] = slot
            cost = run.cost(candidate, partial=True)
            if cost < best:
                best, second, best_slot = cost, best, slot
            elif cost < second:
                second = cost
        candidate[index] = 0
        return best_slot, second - best if second < math.inf else math.inf

    if count == 1:
        run.rng.shuffle(indices)
    else:
        scores = {index: best_insertion(index) for index in indices}
        if any(slot == 0 for slot, _ in scores.values()):
            return assignment[:]
        indices.sort(key=lambda index: scores[index][1], reverse=True)
        first = indices.pop(0)
        candidate[first] = scores[first][0]
    for index in indices:
        slot, _ = best_insertion(index)
        if not slot:
            return assignment[:]
        candidate[index] = slot
    return candidate


def shake_n3(run: SearchRun, assignment: Assignment) -> Assignment:
    return _reinsert_jobs(run, assignment, 1)


def shake_n4(run: SearchRun, assignment: Assignment) -> Assignment:
    return _reinsert_jobs(run, assignment, 2)


NEIGHBORHOODS = (shake_n1, shake_n2, shake_n3, shake_n4)


def _local_moves(run: SearchRun, assignment: Assignment, move: int) -> Iterator[Assignment]:
    rng = run.rng
    index = rng.randrange(N)
    source = assignment[index]
    if move == 1:
        targets = [slot for slot in range(1, T + 1) if slot != source]
        rng.shuffle(targets)
        for target in targets:
            candidate = assignment[:]
            candidate[index] = target
            yield candidate
        return

    by_slot = {}
    for job_index, slot in enumerate(assignment):
        by_slot.setdefault(slot, []).append(job_index)
    if len(by_slot) < 2:
        return
    if move == 3:
        pairs = [slot for slot, jobs in by_slot.items() if len(jobs) >= 2]
        if not pairs:
            return
        source = rng.choice(pairs)
        index, extra = rng.sample(by_slot[source], 2)
    target = rng.choice([slot for slot in by_slot if slot != source])
    rng.shuffle(by_slot[target])
    for other in by_slot[target]:
        candidate = assignment[:]
        candidate[index], candidate[other] = target, source
        if move == 3:
            candidate[extra] = target
        yield candidate


def local_search(run: SearchRun, assignment: Assignment, cost: float) -> tuple[Assignment, float]:
    while True:
        for move in run.rng.sample([1, 2, 3], 3):
            for candidate in _local_moves(run, assignment, move):
                value = run.cost(candidate)
                if value < cost:
                    assignment, cost = candidate, value
                    break
            else:
                continue
            break
        else:
            return assignment, cost


def variable_neighborhood_search(
    initial_assignment: Assignment | None,
    time_limit: float,
    *,
    seed: int = 1,
) -> SearchResult:
    run = SearchRun(time_limit, seed)
    try:
        if initial_assignment is None:
            initial_assignment = encode_solution(build_initial_solution())
        if not math.isfinite(run.cost(initial_assignment)):
            raise ValueError("Infeasible initial assignment.")
        index = 0
        while True:
            previous = run.best_cost
            candidate = NEIGHBORHOODS[index](run, run.best_assignment)
            _, cost = local_search(run, candidate, run.cost(candidate))
            index = 0 if cost < previous else (index + 1) % len(NEIGHBORHOODS)
    except TimeoutError:
        return run.result()


def run_experiments(
    args: argparse.Namespace,
    solver: Callable[..., SearchResult] = variable_neighborhood_search,
) -> None:
    config.validate_instance()
    time_limit = args.time_limit if args.time_limit is not None else default_time_limit()
    if args.runs < 1 or not math.isfinite(time_limit) or time_limit <= 0:
        raise SystemExit("Runs and time limit must be positive.")
    costs = []
    for index in range(args.runs):
        try:
            assignment, cost, pm_slots = solver(None, time_limit, seed=args.seed + index)
        except RuntimeError as error:
            raise SystemExit(f"Run {index + 1}: {error}") from error
        if args.runs == 1:
            print_single_run_summary(decode_solution(assignment), cost, pm_slots)
            return
        print(f"Run {index + 1}: {cost:.2f}")
        costs.append(cost)

    print(f"\nBest cost:    {min(costs):.2f}")
    print(f"Average cost: {sum(costs) / len(costs):.2f}")


def print_single_run_summary(schedule: Schedule, cost: float, pm_slots: list[int]) -> None:
    print(f"Best total cost: {cost:.2f}")
    print("\n===== Best Schedule =====")
    for slot, jobs in schedule.items():
        print(f"Slot {slot}: jobs {jobs}")

    print(f"\nPM after slots: {pm_slots}")
    print(f"Slot occupancy: {len(schedule)}/{T} = {len(schedule) / T * 100:.1f}%")


def default_time_limit() -> float:
    """Use the same default time limit as the original experimental scripts."""
    return 20.0 if N >= 100 else 10.0


def build_arg_parser(description: str = __doc__) -> argparse.ArgumentParser:
    """Build the command line interface."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--runs", type=int, default=10, help="number of independent runs")
    parser.add_argument("--time-limit", type=float, default=None, help="time limit per run in seconds")
    parser.add_argument("--seed", type=int, default=1, help="first random seed")
    return parser


def main() -> None:
    run_experiments(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
