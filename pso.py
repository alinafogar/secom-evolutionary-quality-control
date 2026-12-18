"""A compact Particle Swarm Optimization implementation for continuous search."""

import numpy as np


DEFAULT_BOUNDS = np.array([
    [-4.0, 4.0],    # log10(C)
    [1.0, 30.0],    # positive-class weight
    [0.05, 0.95],   # classification threshold
])


def particle_swarm_optimization(
    fitness_function,
    bounds=None,
    max_evaluations=200,
    n_particles=10,
    inertia_start=0.9,
    inertia_end=0.4,
    cognitive=1.49445,
    social=1.49445,
    velocity_fraction=0.2,
    random_state=None,
):
    """Minimize a continuous objective with the standard PSO update rule.

    ``fitness_function`` receives a position vector. Each call counts as one
    evaluation. Personal and global bests always store evaluated positions.
    The default position is ``[log10(C), positive_class_weight, threshold]``.
    """
    if bounds is None:
        bounds = DEFAULT_BOUNDS
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("bounds must have shape (n_dimensions, 2)")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("each lower bound must be smaller than its upper bound")
    if max_evaluations < 1 or n_particles < 1:
        raise ValueError("max_evaluations and n_particles must be positive")
    if velocity_fraction <= 0:
        raise ValueError("velocity_fraction must be positive")

    rng = np.random.default_rng(random_state)
    lower = bounds[:, 0]
    upper = bounds[:, 1]
    span = upper - lower
    max_velocity = velocity_fraction * span
    n_dimensions = bounds.shape[0]
    swarm_size = min(n_particles, max_evaluations)

    positions = rng.uniform(lower, upper, size=(swarm_size, n_dimensions))
    velocities = rng.uniform(-max_velocity, max_velocity,
                             size=(swarm_size, n_dimensions))
    personal_best_positions = positions.copy()
    personal_best_fitness = np.empty(swarm_size, dtype=float)
    history = []
    evaluations = 0
    global_best_position = None
    global_best_fitness = np.inf

    for i in range(swarm_size):
        score = float(fitness_function(positions[i].copy()))
        personal_best_fitness[i] = score
        evaluations += 1
        if score < global_best_fitness:
            global_best_position = positions[i].copy()
            global_best_fitness = score
        history.append({"evaluations": evaluations,
                        "best_fitness": global_best_fitness})

    while evaluations < max_evaluations:
        # All particles in an iteration move toward the same global-best snapshot.
        iteration_global_best = global_best_position.copy()
        progress = evaluations / max_evaluations
        inertia = inertia_start + progress * (inertia_end - inertia_start)
        n_to_move = min(swarm_size, max_evaluations - evaluations)

        for i in range(n_to_move):
            r_cognitive = rng.random(n_dimensions)
            r_social = rng.random(n_dimensions)
            velocities[i] = (
                inertia * velocities[i]
                + cognitive * r_cognitive * (personal_best_positions[i] - positions[i])
                + social * r_social * (iteration_global_best - positions[i])
            )
            velocities[i] = np.clip(velocities[i], -max_velocity, max_velocity)
            positions[i] += velocities[i]

            outside = (positions[i] < lower) | (positions[i] > upper)
            positions[i] = np.clip(positions[i], lower, upper)
            velocities[i, outside] = 0.0

            score = float(fitness_function(positions[i].copy()))
            evaluations += 1
            if score < personal_best_fitness[i]:
                personal_best_positions[i] = positions[i].copy()
                personal_best_fitness[i] = score
            if score < global_best_fitness:
                global_best_position = positions[i].copy()
                global_best_fitness = score
            history.append({"evaluations": evaluations,
                            "best_fitness": global_best_fitness})

    return {
        "best_position": global_best_position,
        "best_fitness": float(global_best_fitness),
        "n_evaluations": evaluations,
        "history": history,
        "positions": positions,
        "velocities": velocities,
        "personal_best_positions": personal_best_positions,
        "personal_best_fitness": personal_best_fitness,
    }
