"""A hybrid GA-PSO optimizer for binary masks and continuous parameters."""

import numpy as np

from genetic_algorithm import (
    bit_flip_mutation,
    initialize_population,
    tournament_selection,
    uniform_crossover,
)
from pso import DEFAULT_BOUNDS


def hybrid_ga_pso(
    fitness_function,
    n_features,
    max_evaluations,
    bounds=None,
    population_size=20,
    inclusion_probability=0.1,
    crossover_rate=0.8,
    mutation_rate=None,
    tournament_size=3,
    inertia_start=0.9,
    inertia_end=0.4,
    cognitive=1.49445,
    social=1.49445,
    velocity_fraction=0.2,
    random_state=None,
):
    """Minimize a joint objective over masks and continuous positions.

    ``fitness_function(mask, position)`` receives a complete candidate. The
    default position is ``[log10(C), positive_class_weight, threshold]``.
    GA recombines masks; each offspring is assigned to a destination particle
    slot and receives that slot's PSO position, velocity, and personal memory.
    """
    if n_features < 1:
        raise ValueError("n_features must be positive")
    if max_evaluations < 1 or population_size < 1:
        raise ValueError("max_evaluations and population_size must be positive")
    if max_evaluations > 1 and population_size < 2:
        raise ValueError("population_size must be at least 2 when the budget exceeds 1")
    if tournament_size < 1:
        raise ValueError("tournament_size must be positive")
    if not 0 < inclusion_probability <= 1:
        raise ValueError("inclusion_probability must be in (0, 1]")
    if not 0 <= crossover_rate <= 1:
        raise ValueError("crossover_rate must be in [0, 1]")
    if velocity_fraction <= 0:
        raise ValueError("velocity_fraction must be positive")

    if mutation_rate is None:
        mutation_rate = 1.0 / n_features
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be in [0, 1]")

    if bounds is None:
        bounds = DEFAULT_BOUNDS
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] == 0:
        raise ValueError("bounds must have shape (n_dimensions, 2)")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("each lower bound must be smaller than its upper bound")

    rng = np.random.default_rng(random_state)
    lower = bounds[:, 0]
    upper = bounds[:, 1]
    span = upper - lower
    max_velocity = velocity_fraction * span
    n_dimensions = bounds.shape[0]
    swarm_size = min(population_size, max_evaluations)

    masks = initialize_population(
        swarm_size, n_features, inclusion_probability, rng
    )
    positions = rng.uniform(lower, upper, size=(swarm_size, n_dimensions))
    velocities = rng.uniform(-max_velocity, max_velocity,
                             size=(swarm_size, n_dimensions))

    fitness = np.empty(swarm_size, dtype=float)
    personal_best_masks = masks.copy()
    personal_best_positions = positions.copy()
    personal_best_fitness = np.empty(swarm_size, dtype=float)
    history = []
    evaluations = 0
    global_best_mask = None
    global_best_position = None
    global_best_fitness = np.inf

    for i in range(swarm_size):
        score = float(fitness_function(masks[i].copy(), positions[i].copy()))
        fitness[i] = score
        personal_best_fitness[i] = score
        evaluations += 1
        if score < global_best_fitness:
            global_best_mask = masks[i].copy()
            global_best_position = positions[i].copy()
            global_best_fitness = score
        history.append({"evaluations": evaluations,
                        "best_fitness": global_best_fitness})

    while evaluations < max_evaluations:
        # Slot zero is the elite archive entry; preserve the evaluated pair.
        masks[0] = global_best_mask
        positions[0] = global_best_position
        velocities[0] = 0.0
        fitness[0] = global_best_fitness
        personal_best_masks[0] = global_best_mask
        personal_best_positions[0] = global_best_position
        personal_best_fitness[0] = global_best_fitness

        # Parent selection sees one fixed generation, not children made moments ago.
        parent_masks = masks.copy()
        parent_fitness = fitness.copy()
        iteration_global_best = global_best_position.copy()
        progress = evaluations / max_evaluations
        inertia = inertia_start + progress * (inertia_end - inertia_start)
        n_children = min(swarm_size - 1, max_evaluations - evaluations)

        for i in range(1, n_children + 1):
            parent_a = tournament_selection(
                parent_masks, parent_fitness, tournament_size, rng
            )
            parent_b = tournament_selection(
                parent_masks, parent_fitness, tournament_size, rng
            )
            if rng.random() < crossover_rate:
                child_mask = uniform_crossover(parent_a, parent_b, rng)
            else:
                child_mask = parent_a.copy()
            child_mask = bit_flip_mutation(child_mask, mutation_rate, rng)

            r_cognitive = rng.random(n_dimensions)
            r_social = rng.random(n_dimensions)
            velocities[i] = (
                inertia * velocities[i]
                + cognitive * r_cognitive
                * (personal_best_positions[i] - positions[i])
                + social * r_social * (iteration_global_best - positions[i])
            )
            velocities[i] = np.clip(velocities[i], -max_velocity, max_velocity)
            positions[i] += velocities[i]
            outside = (positions[i] < lower) | (positions[i] > upper)
            positions[i] = np.clip(positions[i], lower, upper)
            velocities[i, outside] = 0.0

            score = float(fitness_function(child_mask.copy(), positions[i].copy()))
            evaluations += 1
            masks[i] = child_mask
            fitness[i] = score

            if score < personal_best_fitness[i]:
                personal_best_masks[i] = child_mask.copy()
                personal_best_positions[i] = positions[i].copy()
                personal_best_fitness[i] = score
            if score < global_best_fitness:
                global_best_mask = child_mask.copy()
                global_best_position = positions[i].copy()
                global_best_fitness = score
            history.append({"evaluations": evaluations,
                            "best_fitness": global_best_fitness})

    masks[0] = global_best_mask
    positions[0] = global_best_position
    velocities[0] = 0.0
    fitness[0] = global_best_fitness
    personal_best_masks[0] = global_best_mask
    personal_best_positions[0] = global_best_position
    personal_best_fitness[0] = global_best_fitness

    return {
        "best_mask": global_best_mask,
        "best_position": global_best_position,
        "best_fitness": float(global_best_fitness),
        "n_evaluations": evaluations,
        "history": history,
        "masks": masks,
        "positions": positions,
        "velocities": velocities,
        "fitness": fitness,
        "personal_best_masks": personal_best_masks,
        "personal_best_positions": personal_best_positions,
        "personal_best_fitness": personal_best_fitness,
    }
