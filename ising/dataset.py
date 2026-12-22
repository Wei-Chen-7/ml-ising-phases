"""Turn Monte Carlo configurations into a labeled machine-learning dataset.

Each example is a flattened L x L spin configuration; the label is the phase
(0 = ordered / ferromagnetic, 1 = disordered / paramagnetic) according to the
exact critical temperature. The phase label is only used for evaluation -- the
headline experiment (see ``ising.model``) trains *without* it near T_c.
"""

from __future__ import annotations

import numpy as np

from .montecarlo import TC_EXACT, _simulate_batch


def make_dataset(
    L: int = 16,
    temperatures=None,
    n_per_temp: int = 80,
    n_eq: int = 800,
    sample_every: int = 4,
    seed: int = 0,
):
    """Generate ``(X, y, T)`` across a temperature grid.

    ``X`` has shape ``(n_samples, L*L)`` with entries in {-1, +1}; ``y`` is the
    exact phase label; ``T`` is the temperature each sample was drawn at.
    """
    if temperatures is None:
        temperatures = np.linspace(1.0, 3.5, 26)
    temperatures = np.asarray(temperatures, dtype=float)

    seeds = [seed + j for j in range(len(temperatures))]
    configs, _, _ = _simulate_batch(L, temperatures, seeds, n_eq, n_per_temp, sample_every)

    X = configs.reshape(-1, L * L).astype(np.float64)
    T = np.repeat(temperatures, n_per_temp)
    y = (T > TC_EXACT).astype(int)
    return X, y, T
