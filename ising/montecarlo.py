"""2-D Ising model via Metropolis Monte Carlo.

The Hamiltonian (ferromagnet, no external field, in units of J = k_B = 1) is

    H = - sum_<ij> s_i s_j ,   s_i in {+1, -1}

on an L x L lattice with periodic boundary conditions. Onsager's exact result
gives a continuous phase transition at the critical temperature

    T_c = 2 / ln(1 + sqrt(2)) ~ 2.269 ,

below which the system spontaneously magnetizes. Updates use a vectorized
**checkerboard** sweep: all sites of one sublattice are independent (they are
never neighbors), so an entire color can be updated at once with NumPy.
"""

from __future__ import annotations

import numpy as np

TC_EXACT = 2.0 / np.log(1.0 + np.sqrt(2.0))  # ~ 2.2692


def _checkerboard(L: int):
    """Boolean masks for the two interpenetrating sublattices."""
    parity = (np.indices((L, L)).sum(axis=0)) % 2
    return parity == 0, parity == 1


def mc_sweep(spins: np.ndarray, T: float, rng: np.random.Generator, masks=None) -> np.ndarray:
    """One full Metropolis sweep (both sublattices), in place."""
    if masks is None:
        masks = _checkerboard(spins.shape[0])
    beta = 1.0 / T
    for mask in masks:
        neighbors = (
            np.roll(spins, 1, 0)
            + np.roll(spins, -1, 0)
            + np.roll(spins, 1, 1)
            + np.roll(spins, -1, 1)
        )
        dE = 2.0 * spins * neighbors  # cost of flipping each site
        accept = (rng.random(spins.shape) < np.exp(-beta * dE)) & mask
        spins[accept] *= -1
    return spins


def energy_per_spin(spins: np.ndarray) -> float:
    """Energy per spin; right/down neighbors count each bond exactly once."""
    bonds = spins * (np.roll(spins, 1, 0) + np.roll(spins, 1, 1))
    return float(-np.sum(bonds) / spins.size)


def magnetization_per_spin(spins: np.ndarray) -> float:
    """Net magnetization per spin in [-1, 1]."""
    return float(np.mean(spins))


def _acceptance_levels(u: np.ndarray, T: float) -> np.ndarray:
    """Largest ``h = s_i * (neighbor sum)`` that each uniform draw lets flip.

    Flipping costs ``dE = 2h`` with ``h`` in {-4, -2, 0, 2, 4}, so the Metropolis
    test ``u < exp(-dE / T)`` always passes for ``h <= 0`` and otherwise needs
    comparing with only two thresholds. Returns 0, 2 or 4 per draw (``int8``).
    """
    beta = 1.0 / T
    level = (u < np.exp(-beta * 4.0)).astype(np.int8)
    level += u < np.exp(-beta * 8.0)
    level *= 2
    return level


def _sweep_batch(padded: np.ndarray, levels: np.ndarray) -> None:
    """One Metropolis sweep of many independent lattices at once, in place.

    ``padded`` is ``(n_lattices, L+2, L+2)``: the spins plus a one-site border
    holding the periodic images. ``levels`` is ``(2, n_lattices, L, L)``, one
    :func:`_acceptance_levels` map per color (negative = other color, frozen).
    """
    spins = padded[:, 1:-1, 1:-1]
    for level in levels:
        padded[:, 0, :] = padded[:, -2, :]
        padded[:, -1, :] = padded[:, 1, :]
        padded[:, :, 0] = padded[:, :, -2]
        padded[:, :, -1] = padded[:, :, 1]
        h = padded[:, :-2, 1:-1] + padded[:, 2:, 1:-1]
        h += padded[:, 1:-1, :-2]
        h += padded[:, 1:-1, 2:]
        h *= spins
        np.negative(spins, out=spins, where=h <= level)


def _simulate_batch(L: int, temperatures, seeds, n_eq: int, n_samples: int, sample_every: int):
    """Run one independent chain per temperature, advancing them all together.

    Each chain owns a generator and consumes it in the same order as repeated
    :func:`mc_sweep` calls, so results do not depend on how chains are batched.
    Returns ``configs`` ``(n_temps, n_samples, L, L)`` plus ``abs_M`` and
    ``energy`` of shape ``(n_temps, n_samples)``.
    """
    n_temps = len(temperatures)
    rngs = [np.random.default_rng(seed) for seed in seeds]
    padded = np.empty((n_temps, L + 2, L + 2), dtype=np.int8)
    spins = padded[:, 1:-1, 1:-1]
    for t, rng in enumerate(rngs):
        spins[t] = rng.choice([-1, 1], size=(L, L))

    # Draw random numbers for a block of sweeps at a time (bounded memory).
    block = max(1, min(64, 2**17 // (2 * L * L)))
    u = np.empty((block, 2, L, L))
    levels = np.empty((block, 2, n_temps, L, L), dtype=np.int8)
    frozen = ~np.stack(_checkerboard(L))

    def sweeps(total):
        """Advance ``total`` sweeps, yielding the count after each one."""
        for start in range(0, total, block):
            n = min(block, total - start)
            for t, (T, rng) in enumerate(zip(temperatures, rngs, strict=True)):
                rng.random(out=u[:n])
                level = _acceptance_levels(u[:n], T)
                level[:, frozen] = -5  # below every possible h: never flips
                levels[:n, :, t] = level
            for i in range(n):
                _sweep_batch(padded, levels[i])
                yield start + i + 1

    for _ in sweeps(n_eq):
        pass
    configs = np.empty((n_temps, n_samples, L, L), dtype=np.int8)
    if sample_every > 0:
        for done in sweeps(n_samples * sample_every):
            if done % sample_every == 0:
                configs[:, done // sample_every - 1] = spins
    else:
        configs[:] = spins[:, None]

    N = L * L
    abs_M = np.abs(configs.sum(axis=(2, 3))) / N
    bonds = configs * (np.roll(configs, 1, 2) + np.roll(configs, 1, 3))
    energy = -bonds.sum(axis=(2, 3)) / N
    return configs, abs_M, energy


def simulate(
    L: int,
    T: float,
    n_eq: int = 1000,
    n_samples: int = 100,
    sample_every: int = 5,
    seed: int | None = None,
):
    """Equilibrate at temperature ``T`` then collect ``n_samples`` configurations.

    Returns a dict with the raw ``configs`` (shape ``(n_samples, L, L)``) and the
    per-sample ``abs_M`` and ``energy`` arrays.
    """
    configs, abs_M, energy = _simulate_batch(L, [T], [seed], n_eq, n_samples, sample_every)
    return {"T": T, "configs": configs[0], "abs_M": abs_M[0], "energy": energy[0]}


def thermodynamics(L: int, temperatures, n_eq=1000, n_samples=200, sample_every=5, seed=0):
    """Sweep temperatures and return mean observables (and their fluctuations).

    Susceptibility chi = N (<M^2> - <|M|>^2) / T and specific heat
    c = N (<E^2> - <E>^2) / T^2 both peak near T_c.
    """
    temperatures = np.asarray(temperatures, dtype=float)
    N = L * L
    out = {k: np.empty(len(temperatures)) for k in ("M", "E", "chi", "C")}
    seeds = [seed + j for j in range(len(temperatures))]
    _, abs_M, energy = _simulate_batch(L, temperatures, seeds, n_eq, n_samples, sample_every)
    for j, T in enumerate(temperatures):
        M, E = abs_M[j], energy[j]
        out["M"][j] = M.mean()
        out["E"][j] = E.mean()
        out["chi"][j] = N * M.var() / T
        out["C"][j] = N * E.var() / T**2
    out["T"] = temperatures
    return out
