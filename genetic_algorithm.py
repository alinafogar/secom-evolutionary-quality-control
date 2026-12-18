"""A small binary Genetic Algorithm for feature-mask search."""

import numpy as np


def repair_empty_mask(mask, rng):
    """Select one random feature when an operator creates an empty mask."""
    if not mask.any():
        mask[rng.integers(mask.size)] = 1
    return mask


def initialize_population(population_size, n_features, inclusion_probability, rng):
    """Create sparse binary masks and repair any empty individual."""
    population = (rng.random((population_size, n_features)) < inclusion_probability).astype(int)
    for mask in population:
        repair_empty_mask(mask, rng)
    return population


def tournament_selection(population, fitness, tournament_size, rng):
    """Return the lowest-fitness mask among a random tournament."""
    candidates = rng.integers(0, len(population), size=tournament_size)
    winner = candidates[np.argmin(fitness[candidates])]
    return population[winner].copy()


def uniform_crossover(parent_a, parent_b, rng):
    """Mix parent genes independently, with equal probability."""
    take_a = rng.random(parent_a.size) < 0.5
    return np.where(take_a, parent_a, parent_b).astype(int)


def bit_flip_mutation(mask, mutation_rate, rng):
    """Flip each bit independently with the configured probability."""
    mutated = mask.copy()
    flip = rng.random(mutated.size) < mutation_rate
    mutated[flip] = 1 - mutated[flip]
    return repair_empty_mask(mutated, rng)


def genetic_algorithm(
    fitness_function,
    n_features,
    max_evaluations,
    population_size=20,
    inclusion_probability=0.1,
    crossover_rate=0.8,
    mutation_rate=None,
    tournament_size=3,
    elitism=1,
    random_state=None,
):
    """Minimize a fitness function over non-empty binary feature masks.

    One call to ``fitness_function`` counts as one evaluation. The evaluation
    budget is enforced exactly, including an incomplete final generation.
    Returned masks and scores are complete, evaluated solutions.
    """
    if n_features < 1:
        raise ValueError("n_features must be positive")
    if max_evaluations < 1 or population_size < 1:
        raise ValueError("max_evaluations and population_size must be positive")
    if tournament_size < 1:
        raise ValueError("tournament_size must be positive")
    if elitism < 0:
        raise ValueError("elitism cannot be negative")
    if not 0 < inclusion_probability <= 1:
        raise ValueError("inclusion_probability must be in (0, 1]")
    if not 0 <= crossover_rate <= 1:
        raise ValueError("crossover_rate must be in [0, 1]")

    if mutation_rate is None:
        mutation_rate = 1.0 / n_features
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be in [0, 1]")

    rng = np.random.default_rng(random_state)
    initial_size = min(population_size, max_evaluations)
    population = initialize_population(
        initial_size, n_features, inclusion_probability, rng
    )
    fitness = []
    history = []
    best_mask = None
    best_fitness = np.inf
    evaluations = 0
    for mask in population:
        score = float(fitness_function(mask.copy()))
        fitness.append(score)
        evaluations += 1
        if score < best_fitness:
            best_mask = mask.copy()
            best_fitness = score
        history.append({"evaluations": evaluations, "best_fitness": best_fitness})
    fitness = np.asarray(fitness, dtype=float)

    while evaluations < max_evaluations:
        elite_count = min(elitism, len(population) - 1)
        elite_indices = np.argsort(fitness)[:elite_count]
        next_population = [population[i].copy() for i in elite_indices]
        next_fitness = [float(fitness[i]) for i in elite_indices]
        n_children = min(population_size - elite_count, max_evaluations - evaluations)

        for _ in range(n_children):
            parent_a = tournament_selection(population, fitness, tournament_size, rng)
            parent_b = tournament_selection(population, fitness, tournament_size, rng)
            if rng.random() < crossover_rate:
                child = uniform_crossover(parent_a, parent_b, rng)
            else:
                child = parent_a.copy()
            child = bit_flip_mutation(child, mutation_rate, rng)

            child_fitness = float(fitness_function(child.copy()))
            evaluations += 1
            next_population.append(child)
            next_fitness.append(child_fitness)

            if child_fitness < best_fitness:
                best_mask = child.copy()
                best_fitness = child_fitness
            history.append({"evaluations": evaluations, "best_fitness": best_fitness})

        population = np.asarray(next_population, dtype=int)
        fitness = np.asarray(next_fitness, dtype=float)

    return {
        "best_mask": best_mask,
        "best_fitness": best_fitness,
        "n_evaluations": evaluations,
        "history": history,
        "population": population,
        "fitness": fitness,
    }
