# Cloud Manufacturing Scheduling with Maintenance

This repository provides the scheduling algorithms and mathematical models for
a time-slot-based cloud manufacturing scheduling problem with serial batching,
position-dependent deterioration, corrective maintenance (CM), and preventive
maintenance (PM).

- `config.py`: benchmark instance 200-50-22 and model parameters.
- `vns.py`: Variable Neighborhood Search (VNS) and maintenance optimization.
- `lim_vns.py`: less-is-more VNS (LIM-VNS).
- `gurobi_model.py`: the original MILP and its compact reformulation (C-MILP).

## Requirements

Both heuristics use only the Python standard library. The exact models require
Gurobi and a valid license.

```bash
pip install -r requirements.txt
```

## Quick Start

Run VNS with the default settings:

```bash
python vns.py
```

Run one short test of each heuristic:

```bash
python vns.py --runs 1 --time-limit 5 --seed 1
python lim_vns.py --runs 1 --time-limit 5 --seed 1
```

Build the C-MILP without solving, or solve it with a time limit:

```bash
python gurobi_model.py --build-only
python gurobi_model.py --model C-MILP --time-limit 3600
```

For a small instance configured in `config.py`, use the original MILP:

```bash
python gurobi_model.py --model MILP --time-limit 1800
```

The original MILP can exhaust memory during construction. For 100 or more
jobs, it requires the explicit `--allow-large-milp` flag, even with
`--build-only`. Use C-MILP for the included instance.

## Command Line Options

Both VNS scripts support:

- `--runs`: number of independent runs (default 10).
- `--time-limit`: seconds per run, including initialization.
- `--seed`: first random seed (default 1). Each run increments it by one.

The default time limits for the heuristics and Gurobi are 10 and 1800 seconds
for fewer than 100 jobs, and 20 and 3600 seconds otherwise. Gurobi uses
C-MILP by default. Use `--print-solution` to inspect nonzero model variables.
The public solver starts without an initial solution. The paper used the
best heuristic solution for each instance, so time-limited results may differ.

## Configuration

The lowercase names in `config.py` follow the paper, with descriptive uppercase
aliases. To use a different instance, edit the parameters and arrays together.

- `N`, `T`, `B`: numbers of jobs, time slots and batch positions per slot (`B = N`).
- `a`, `seta`, `c`: deterioration exponent, setup time and batch capacity.
- `w`, `u`: CM cost per failure and PM cost per intervention.
- `k`, `lam`: failure parameters. The expected failure count in a selected
  slot is `k * lam` times its ending machine age.
- `d_c`: mean repair time per failure.
- `p_j`: normal job processing times.
- `tao_l`, `L_l`, `CP_l`: unit processing costs, durations and fixed costs of slots.

Processing, setup and expected CM time must fit within each selected slot.
Only processing and setup increase machine age. PM between slots resets age
and preserves the global job position.

## Outputs

Both heuristics print solution costs to the console and show the job schedule
and PM decisions for a single run.

## License

This project is released under the MIT License. See `LICENSE` for details.
