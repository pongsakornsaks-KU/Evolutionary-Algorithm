"""Job Shop Scheduling Problem (JSSP) solved with a Genetic Algorithm.

The setup comes from jssp_note.ipynb: 10 jobs, 10 operations per job, 10 machines, seed 42.
The GA structure comes from tsp_note.ipynb: create_individual, evaluate, select,
crossover, mutate and genetic_algorithm.

An individual is a sequence of job ids with repetition. For 3 jobs with 3 operations each:
    [0, 2, 1, 0, 1, 2, 2, 0, 1]
The k-th occurrence of job j means "the k-th operation of job j".
Any shuffle of this list is a feasible schedule, so crossover and mutation
never produce an invalid individual.
"""
import random

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------------------------------------------------------- setup
NUM_JOBS = 10
OPS_PER_JOB = 10
NUM_MACHINES = 10
random.seed(42)

jobs = []  # jobs[j][o] = (machine_id, processing_time)
for _ in range(NUM_JOBS):
    machines = list(range(NUM_MACHINES))
    random.shuffle(machines)
    jobs.append([(machines.pop(), random.randint(1, 10)) for _ in range(OPS_PER_JOB)])


# ---------------------------------------------------------------- decode / fitness
def decode_sequence(seq):
    """Turn a job sequence into a schedule [(job, op, machine, start, end), ...]."""
    job_next = [0] * NUM_JOBS          # index of the next operation of each job
    job_avail = [0] * NUM_JOBS         # time the previous operation of each job finishes
    machine_avail = [0] * NUM_MACHINES  # time each machine becomes free
    schedule = []
    for j in seq:
        op = job_next[j]
        m, d = jobs[j][op]
        start = max(machine_avail[m], job_avail[j])
        end = start + d
        machine_avail[m] = job_avail[j] = end
        job_next[j] += 1
        schedule.append((j, op, m, start, end))
    return schedule


def evaluate(individual):
    """Fitness = makespan (lower is better)."""
    return max(end for *_, end in decode_sequence(individual))


# ---------------------------------------------------------------- GA operators
def create_individual():
    seq = [j for j in range(NUM_JOBS) for _ in range(OPS_PER_JOB)]
    random.shuffle(seq)
    return seq


def select(population, fitnesses):
    """Keep the best half, as in tsp_note.ipynb."""
    ranked = sorted(zip(population, fitnesses), key=lambda x: x[1])
    return [ind for ind, _ in ranked[: len(population) // 2]]


def crossover(parent1, parent2):
    """Copy a slice from parent1, then fill the rest with genes from parent2 in order.

    Genes repeat in JSSP, so a per-job counter tracks how many copies the child
    still needs. TSP checks "not already in child" instead.
    """
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))
    child = [-1] * size
    child[start:end] = parent1[start:end]

    remaining = [OPS_PER_JOB] * NUM_JOBS
    for j in child[start:end]:
        remaining[j] -= 1

    fill = []
    for j in parent2:
        if remaining[j] > 0:
            fill.append(j)
            remaining[j] -= 1

    it = iter(fill)
    for i in range(size):
        if child[i] == -1:
            child[i] = next(it)
    return child


def mutate(individual, mutation_rate=0.1):
    """With probability mutation_rate, swap two random positions."""
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(individual)), 2)
        individual[i], individual[j] = individual[j], individual[i]
    return individual


# ---------------------------------------------------------------- GA main loop
def genetic_algorithm_jssp(pop_size=200, generations=300, mutation_rate=0.1, elite=2):
    """Return the best schedule, its makespan, and the best makespan of each generation."""
    population = [create_individual() for _ in range(pop_size)]
    history = []

    for _ in range(generations):
        fitnesses = [evaluate(ind) for ind in population]
        history.append(min(fitnesses))
        selected = select(population, fitnesses)

        # Elitism: copy the best individuals into the next generation unchanged.
        ranked = sorted(zip(population, fitnesses), key=lambda x: x[1])
        next_generation = [ind[:] for ind, _ in ranked[:elite]]

        while len(next_generation) < pop_size:
            parent1, parent2 = random.sample(selected, 2)
            child = crossover(parent1, parent2)
            next_generation.append(mutate(child, mutation_rate))

        population = next_generation

    best = min(population, key=evaluate)
    schedule = decode_sequence(best)
    makespan = max(end for *_, end in schedule)
    history.append(makespan)
    return schedule, makespan, history


# ---------------------------------------------------------------- plotting
def plot_schedule(schedule, title):
    makespan = max(e for *_, e in schedule)
    cmap = plt.get_cmap("tab10")
    _, ax = plt.subplots(figsize=(14, 5))
    for j, o, m, s, e in schedule:
        ax.barh(m, e - s, left=s, color=cmap(j), edgecolor="white", height=0.8)
        if e - s >= 2:
            ax.text((s + e) / 2, m, f"op{o}", ha="center", va="center", fontsize=7, color="white")
    ax.set_xlim(0, makespan)
    ax.set_ylim(NUM_MACHINES - 0.5, -0.5)
    ax.set_yticks(range(NUM_MACHINES))
    ax.set_xlabel("time")
    ax.set_ylabel("Machine")
    ax.set_title(f"{title} (makespan = {makespan})")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(handles=[Patch(color=cmap(j), label=f"Job {j}") for j in range(NUM_JOBS)],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=NUM_JOBS, fontsize=8)
    plt.tight_layout()


def plot_history(history):
    plt.figure(figsize=(8, 4))
    plt.plot(history)
    plt.xlabel("generation")
    plt.ylabel("best makespan")
    plt.title("GA convergence")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()


def is_valid(schedule):
    """Check that each job runs in order and no machine runs two operations at once."""
    for j in range(NUM_JOBS):
        ops = sorted((s for s in schedule if s[0] == j), key=lambda s: s[1])
        if any(ops[k][4] > ops[k + 1][3] for k in range(len(ops) - 1)):
            return False
    for m in range(NUM_MACHINES):
        ops = sorted((s for s in schedule if s[2] == m), key=lambda s: s[3])
        if any(ops[k][4] > ops[k + 1][3] for k in range(len(ops) - 1)):
            return False
    return True


if __name__ == "__main__":
    schedule, makespan, history = genetic_algorithm_jssp()
    print(f"Best makespan: {makespan}")
    print(f"Schedule valid: {is_valid(schedule)}")
    plot_history(history)
    plot_schedule(schedule, "Genetic Algorithm schedule")
    plt.show()
