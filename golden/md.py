"""Molecular dynamics driver: velocity Verlet around any forces(pos) -> (F, pe).

Reduced LJ units: sigma = epsilon = mass = k_B = 1.
"""

from collections import namedtuple

import numpy as np

from golden.cells import wrap_positions


def fcc_lattice(m, rho):
    """fcc lattice of 4*m**3 atoms at density rho. Returns (pos, L)."""
    a = (4.0 / rho) ** (1.0 / 3.0)
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    grid = np.array([[i, j, k] for i in range(m) for j in range(m) for k in range(m)], dtype=float)
    pos = (grid[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a + 0.25 * a
    return pos, m * a


def kinetic_energy(vel):
    """1/2 sum v**2 (unit mass)."""
    return 0.5 * float(np.sum(vel * vel))


def temperature(vel):
    """Temperature from 3(N-1) degrees of freedom (total momentum is fixed)."""
    n = len(vel)
    return 2.0 * kinetic_energy(vel) / (3.0 * (n - 1))


def maxwell_boltzmann(n, T, rng):
    """Random velocities with zero total momentum, scaled to temperature T exactly."""
    vel = rng.normal(0.0, np.sqrt(T), size=(n, 3))
    vel -= vel.mean(axis=0)
    vel *= np.sqrt(T / temperature(vel))
    return vel


MDResult = namedtuple("MDResult", ["pos", "vel", "ke", "pe", "etot"])


def velocity_verlet(pos, vel, L, forces, dt, n_steps, thermostat_T=None, rescale_every=10):
    """Integrate n_steps of velocity Verlet and return an MDResult.

    With thermostat_T set, velocities are rescaled every rescale_every steps; use that
    only to equilibrate. ke, pe and etot have n_steps + 1 entries."""
    pos = wrap_positions(np.array(pos, dtype=np.float64), L)
    vel = np.array(vel, dtype=np.float64)
    F, pe_atoms = forces(pos)

    ke = np.empty(n_steps + 1)
    pe = np.empty(n_steps + 1)
    ke[0], pe[0] = kinetic_energy(vel), float(np.sum(pe_atoms))

    for step in range(1, n_steps + 1):
        vel += 0.5 * dt * F
        pos = wrap_positions(pos + dt * vel, L)
        F, pe_atoms = forces(pos)
        vel += 0.5 * dt * F
        if thermostat_T is not None and step % rescale_every == 0:
            vel *= np.sqrt(thermostat_T / temperature(vel))
        ke[step], pe[step] = kinetic_energy(vel), float(np.sum(pe_atoms))

    return MDResult(pos, vel, ke, pe, ke + pe)


def energy_drift(etot, dt, n_atoms):
    """Slope of total energy per atom over time, and its largest deviation."""
    t = np.arange(len(etot)) * dt
    e = np.asarray(etot) / n_atoms
    slope = np.polyfit(t, e, 1)[0] if len(e) > 1 else 0.0
    return {"slope_per_atom": float(slope), "max_dev_per_atom": float(np.max(np.abs(e - e[0])))}
