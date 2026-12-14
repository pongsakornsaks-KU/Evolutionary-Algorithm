"""Travelling Salesman Problem (TSP) solved with Simulated Annealing.

The setup comes from tsp_note.ipynb: 10 random cities, seed 42, Euclidean distance.
The SA structure comes from the simulated annealing section of jssp_note.ipynb:
generate_neighbor, a cost function, and cooling with T *= alpha.

A route is a list of city ids, for example [4, 3, 0, 8, 7, 1, 9, 5, 6, 2].
The return to the first city is added when the distance is computed.
"""
import math
import random

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- setup
N_CITIES = 10
random.seed(42)

cities = [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(N_CITIES)]


def distance(city1, city2):
    return math.sqrt((city1[0] - city2[0]) ** 2 + (city1[1] - city2[1]) ** 2)


dist_matrix = np.array([[distance(a, b) for b in cities] for a in cities])


# ---------------------------------------------------------------- SA components
def create_individual():
    route = list(range(N_CITIES))
    random.shuffle(route)
    return route


def evaluate(route):
    """Return the total round-trip distance. Lower is better."""
    total = sum(dist_matrix[route[i]][route[i + 1]] for i in range(len(route) - 1))
    return total + dist_matrix[route[-1]][route[0]]


def generate_neighbor(route):
    """2-opt move: reverse a random segment. The result is still a valid permutation."""
    i, j = sorted(random.sample(range(len(route)), 2))
    return route[:i] + route[i:j + 1][::-1] + route[j + 1:]


def simulated_annealing(T=1000, alpha=0.995, T_min=0.01, iters_per_temp=20):
    """Return the best route, its distance, and the best distance at each temperature step."""
    route = create_individual()
    cost = evaluate(route)
    best_route, best_cost = route[:], cost
    history = []

    while T > T_min:
        for _ in range(iters_per_temp):
            neighbor = generate_neighbor(route)
            new_cost = evaluate(neighbor)
            delta = new_cost - cost  # Compare with the current solution, not the best one.
            if delta < 0 or random.random() < math.exp(-delta / T):
                route, cost = neighbor, new_cost
                if cost < best_cost:
                    best_route, best_cost = route[:], cost
        history.append(best_cost)
        T *= alpha

    return best_route + [best_route[0]], best_cost, history


# ---------------------------------------------------------------- plotting
def plot_route(route, distance_total):
    xs = [cities[c][0] for c in route]
    ys = [cities[c][1] for c in route]
    plt.figure(figsize=(6, 6))
    plt.plot(xs, ys, "-o", color="tab:blue")
    for c, (x, y) in enumerate(cities):
        plt.annotate(c, (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
    plt.title(f"Simulated Annealing route (distance = {distance_total:.2f})")
    plt.grid(True)
    plt.tight_layout()


def plot_history(history):
    plt.figure(figsize=(8, 4))
    plt.plot(history)
    plt.xlabel("temperature step")
    plt.ylabel("best distance")
    plt.title("SA convergence")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()


if __name__ == "__main__":
    best_route, best_distance, history = simulated_annealing()
    print(f"Best route: {best_route}")
    print(f"Total distance: {best_distance:.4f}")
    plot_history(history)
    plot_route(best_route, best_distance)
    plt.show()
