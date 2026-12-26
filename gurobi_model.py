"""MILP and C-MILP for serial-batch scheduling with maintenance."""

from __future__ import annotations

import argparse
import math
from typing import Any

import config

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = None
    GRB = None


def require_gurobi() -> None:
    if gp is None:
        raise RuntimeError("Install gurobipy and activate a Gurobi license.")


def _add_original_constraints(model, normal, factors, selected, loads, big_m):
    # (6)-(12), (19)
    positions = range(config.N)
    slots = range(config.T)
    batches = range(config.B)
    U = model.addVars(batches, slots, positions, vtype=GRB.BINARY, name="U")
    V = model.addVars(batches, slots, positions, name="V")
    Y = model.addVars(batches, slots, vtype=GRB.BINARY, name="Y")
    batch_time = model.addVars(batches, slots, name="P_bl")

    for position in positions:
        model.addConstr(U.sum("*", "*", position) == 1)
        rank = gp.quicksum(
            (slot * config.B + batch + 1) * U[batch, slot, position]
            for slot in slots for batch in batches
        )
        if position:
            model.addConstr(previous_rank <= rank)
        previous_rank = rank

    actual = [factors[position] * normal[position] for position in positions]
    for slot in slots:
        model.addConstr(Y.sum("*", slot) <= config.B * selected[slot])
        model.addConstr(loads[slot] == batch_time.sum("*", slot))
        for batch in batches:
            model.addConstr(U.sum(batch, slot, "*") <= config.c * Y[batch, slot])
            model.addConstr(
                batch_time[batch, slot] == config.seta * Y[batch, slot] + V.sum(batch, slot, "*")
            )
            for position in positions:
                assigned = U[batch, slot, position]
                duration = V[batch, slot, position]
                model.addConstr(duration <= big_m * assigned)
                model.addConstr(duration <= actual[position])
                model.addConstr(duration >= actual[position] - big_m * (1 - assigned))


def _add_compact_constraints(model, normal, factors, loads):
    # (23)-(25). Order jobs within each slot.
    positions = range(config.N)
    slots = range(config.T)
    shortest, longest = min(config.p_j), max(config.p_j)
    U = model.addVars(slots, positions, vtype=GRB.BINARY, name="U")
    V = model.addVars(slots, positions, name="V")
    batches = model.addVars(slots, vtype=GRB.INTEGER, ub=config.B, name="b")

    for position in positions:
        model.addConstr(U.sum("*", position) == 1)
        slot_number = gp.quicksum((slot + 1) * U[slot, position] for slot in slots)
        if position:
            model.addConstr(previous_slot <= slot_number)
            model.addConstr(
                normal[position] - normal[position - 1]
                <= (longest - shortest) * (slot_number - previous_slot)
            )
        previous_slot = slot_number

    # (26)-(30). Batch counts and processing times.
    for slot in slots:
        count = U.sum(slot, "*")
        model.addConstr(config.c * (batches[slot] - 1) + 1 <= count)
        model.addConstr(count <= config.c * batches[slot])
        model.addConstr(loads[slot] == config.seta * batches[slot] + V.sum(slot, "*"))
    for position in positions:
        factor = factors[position]
        model.addConstr(V.sum("*", position) == factor * normal[position])
        for slot in slots:
            model.addConstr(V[slot, position] >= shortest * factor * U[slot, position])
            model.addConstr(V[slot, position] <= longest * factor * U[slot, position])


def _add_maintenance_constraints(model, selected, pm, loads, cm, start_age, end_age, big_m):
    # (13)-(18), (20). CM uses slot capacity. PM resets age between slots.
    model.addConstr(start_age[0] == 0)
    for slot in range(config.T):
        model.addConstr(
            loads[slot] + (config.d_c / config.w) * cm[slot] <= config.L_l[slot] * selected[slot]
        )
        model.addConstr(end_age[slot] == start_age[slot] + loads[slot])
        if slot:
            model.addConstr(start_age[slot] >= end_age[slot - 1] - big_m * pm[slot - 1])
            model.addConstr(start_age[slot] <= end_age[slot - 1])
            model.addConstr(start_age[slot] <= big_m * (1 - pm[slot - 1]))
        expected_cost = config.w * (config.k * config.lam) * end_age[slot]
        model.addConstr(cm[slot] >= expected_cost - big_m * (1 - selected[slot]))
        model.addConstr(cm[slot] <= expected_cost)
        model.addConstr(cm[slot] <= big_m * selected[slot])
        if slot in pm:
            model.addConstr(pm[slot] <= selected[slot])


def build_model(
    time_limit: float | None = None,
    compact: bool = True,
    *,
    allow_large_milp: bool = False,
) -> Any:
    require_gurobi()
    config.validate_instance()
    if not compact and config.N >= 100 and not allow_large_milp:
        raise ValueError(
            "The original MILP may exhaust memory for 100 or more jobs. "
            "Use C-MILP or explicitly set --allow-large-milp."
        )
    if time_limit is None:
        time_limit = 3600.0 if config.N >= 100 else 1800.0
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError("Time limit must be finite and nonnegative.")

    # The paper used heuristic warm starts. This release uses cold starts.
    model = gp.Model("C-MILP" if compact else "MILP")
    model.Params.TimeLimit = time_limit
    model.Params.Threads = 1
    model.Params.Seed = 43
    model.Params.MIPGap = 1e-8
    model.Params.FeasibilityTol = 1e-8
    model.Params.IntFeasTol = 1e-8

    positions = jobs = range(config.N)
    slots = range(config.T)
    factors = [(position + 1) ** config.a for position in positions]
    big_m = max(
        max(config.p_j) * factors[-1],
        sum(config.L_l[:-1]),
        config.w * (config.k * config.lam) * sum(config.L_l),
    )

    x = model.addVars(jobs, positions, vtype=GRB.BINARY, name="x")
    selected = model.addVars(slots, vtype=GRB.BINARY, name="Z")
    pm = model.addVars(config.T - 1, vtype=GRB.BINARY, name="Q")
    loads = model.addVars(slots, name="P")
    cm = model.addVars(slots, name="G")
    start_age = model.addVars(slots, name="t_s")
    end_age = model.addVars(slots, name="t_e")

    # (4)-(5). One job per global position.
    for position in positions:
        model.addConstr(x.sum("*", position) == 1)
    for job in jobs:
        model.addConstr(x.sum(job, "*") == 1)
    normal = [
        gp.quicksum(config.p_j[job] * x[job, position] for job in jobs)
        for position in positions
    ]

    if compact:
        _add_compact_constraints(model, normal, factors, loads)
    else:
        _add_original_constraints(model, normal, factors, selected, loads, big_m)
    _add_maintenance_constraints(model, selected, pm, loads, cm, start_age, end_age, big_m)

    model.setObjective(
        gp.quicksum(
            config.tao_l[slot] * loads[slot] + config.CP_l[slot] * selected[slot] + cm[slot]
            for slot in slots
        ) + config.u * pm.sum(),
        GRB.MINIMIZE,
    )
    model.update()
    return model


def solve_model(
    time_limit: float | None = None,
    print_solution: bool = False,
    *,
    compact: bool = True,
    allow_large_milp: bool = False,
) -> None:
    with build_model(time_limit, compact, allow_large_milp=allow_large_milp) as model:
        model.optimize()
        print(f"Status: {model.Status}  Runtime: {model.Runtime:.2f}s")
        if model.SolCount == 0:
            print("No feasible solution found.")
            return
        print(f"Best objective value: {model.ObjVal:.6f}")
        print(f"Best bound: {model.ObjBound:.6f}")
        if print_solution:
            for variable in model.getVars():
                if abs(variable.X) > 1e-9:
                    print(f"{variable.VarName} = {variable.X}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("MILP", "C-MILP"), default="C-MILP")
    parser.add_argument("--time-limit", type=float, help="Gurobi time limit in seconds")
    parser.add_argument("--print-solution", action="store_true", help="print nonzero variables")
    parser.add_argument("--build-only", action="store_true", help="build without optimizing")
    parser.add_argument("--allow-large-milp", action="store_true", help="allow high memory use")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    compact = args.model == "C-MILP"
    try:
        if args.build_only:
            with build_model(args.time_limit, compact, allow_large_milp=args.allow_large_milp) as model:
                print(f"{model.ModelName}: {model.NumVars} variables, {model.NumConstrs} constraints.")
        else:
            solve_model(args.time_limit, args.print_solution, compact=compact,
                        allow_large_milp=args.allow_large_milp)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
