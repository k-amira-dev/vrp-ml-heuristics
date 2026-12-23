# Machine-Learning-Assisted Evolutionary Search for Vehicle Routing

Course project for **Topics in Computer Science II** (machine learning and deep learning), University of Sharjah, Spring 2025/2026. Group project.

Can a cheap learned model help a search algorithm choose which candidate solutions to evaluate? We tested this on two routing problems:

- **CVRP:** capacitated vehicle routing
- **CVRPTW:** capacitated vehicle routing with time windows

## Method

Both solvers minimise `1000 × (number of vehicles) + total distance`.

- **Baseline:** start from the best of several heuristic orderings, then repeatedly mutate (swap, reverse, insert) and keep improvements, with 2-opt local search.
- **Hybrid:** the same loop, but each iteration generates six candidates, a Random Forest surrogate ranks them, and only the top one is evaluated exactly.

Both use 300 iterations, so they make the same number of exact evaluations inside the search loop. The hybrid also builds training data for the surrogate first.

## Results

Not all results were ready when the [course report](report/VRP_report_public.pdf) was submitted. We ran the remaining instances afterwards, and the table below covers the full set. The later CVRPTW run also used an updated solver, so **use these figures rather than the report's CVRPTW figures**, which cover 33 instances with the earlier version.

| | CVRP | CVRPTW |
|---|---|---|
| Instances | 59 | 72 |
| Hybrid better | 48 | 43 |
| Baseline better | 11 | 28 |
| Ties | 0 | 1 |
| Mean change in objective (negative is better) | -0.76% | -0.10% |
| Total runtime, baseline / hybrid | 78 s / 367 s | 480 s / 2906 s |

The surrogate helps fairly consistently on CVRP. On CVRPTW the gain is small and mixed, and the hybrid takes about six times as long.

These numbers come from a single random seed. Per-instance results are in [`results/`](results).

## Running it

The problem instances and evaluator belong to the [ML4VRP competition](https://sites.google.com/view/ml4vrp) and are not included. Get the competition resources, then copy `cvrp.py` and `cvrptw.py` into their root folder, next to `evaluator.py` and `Instances/`.

```
pip install -r requirements.txt
python cvrp.py X-n101-k25
python cvrptw.py C104
```

Use `--all` instead of an instance name to run every instance.
