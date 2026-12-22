"""MD driver (golden/md.py): lattice, velocities, energy conservation."""

import numpy as np

from golden.md import (
    energy_drift,
    fcc_lattice,
    maxwell_boltzmann,
    temperature,
    velocity_verlet,
)
from golden.reference import brute_force_forces


def test_fcc_lattice():
    pos, L = fcc_lattice(3, 0.8)
    assert pos.shape == (108, 3)
    assert abs(len(pos) / L**3 - 0.8) < 1e-12
    assert np.all(pos >= 0) and np.all(pos < L)
    # Nearest-neighbour distance of fcc is a / sqrt(2).
    a = (4 / 0.8) ** (1 / 3)
    d = pos[1:] - pos[0]
    d -= L * np.round(d / L)
    assert abs(np.min(np.linalg.norm(d, axis=1)) - a / np.sqrt(2)) < 1e-12


def test_maxwell_boltzmann():
    vel = maxwell_boltzmann(500, 1.3, np.random.default_rng(0))
    np.testing.assert_allclose(vel.sum(axis=0), 0.0, atol=1e-10)
    assert abs(temperature(vel) - 1.3) < 1e-12


def test_nve_energy_conservation():
    rng = np.random.default_rng(1)
    pos, L = fcc_lattice(3, 0.8)  # 108 atoms; rc = 2.5 < L/2 = 2.56
    pos += rng.uniform(-0.05, 0.05, pos.shape)
    vel = maxwell_boltzmann(len(pos), 1.0, rng)

    def forces(p):
        return brute_force_forces(p, L, 2.5)

    dt = 0.004
    run = velocity_verlet(pos, vel, L, forces, dt, 150)
    assert len(run.etot) == 151
    # Energy is exchanged between KE and PE...
    assert np.ptp(run.ke) > 10 * np.ptp(run.etot)
    # ...but the total is conserved (loose bound: shifted potential has a force jump at rc).
    d = energy_drift(run.etot, dt, len(pos))
    assert d["max_dev_per_atom"] < 5e-3
    # Momentum stays zero.
    np.testing.assert_allclose(run.vel.sum(axis=0), 0.0, atol=1e-9)
