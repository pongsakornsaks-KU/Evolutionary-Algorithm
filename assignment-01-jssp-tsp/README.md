# Assignment 1: JSSP and TSP

## Files

| File | Content |
| --- | --- |
| `jssp.py` | Genetic Algorithm for the Job Shop Scheduling Problem |
| `tsp.py` | Simulated Annealing for the Travelling Salesman Problem |
| `jssp_note.ipynb` | Study notes notebook with the JSSP setup, SPT and Simulated Annealing |
| `tsp_note.ipynb` | Study notes notebook with the TSP setup, Nearest Neighbor and Genetic Algorithm |

## Problems

- **JSSP:** 10 jobs, 10 operations per job, 10 machines, `random.seed(42)`. The goal is to minimize the makespan.
- **TSP:** 10 random cities, `random.seed(42)`, Euclidean distance. The goal is to minimize the round-trip distance.

## How to run

Requires Python 3 with `matplotlib` and `numpy`.

```
python jssp.py
python tsp.py
```

Each script prints the result and shows a convergence plot and a schedule or route plot.

## Results

| Script | Result |
| --- | --- |
| `jssp.py` (GA, population 200, 300 generations) | makespan 96 |
| `tsp.py` (SA) | distance 264.1389, equal to the optimum found by checking all 9! routes |

## Method notes

- **JSSP encoding:** a sequence of job ids with repetition. The k-th occurrence of job j is the k-th operation of job j, so every shuffle is a feasible schedule.
- **JSSP crossover:** copy a slice from parent 1, then fill the rest from parent 2 using a per-job counter.
- **JSSP selection:** keep the best half, plus 2 elite individuals copied unchanged.
- **TSP neighbor:** 2-opt, which reverses a random segment of the route.
- **TSP acceptance:** compare with the current solution, and keep the best solution separately.
