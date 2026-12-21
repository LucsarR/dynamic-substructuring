"""Unit tests for 1D Bar and Euler-Bernoulli Beam FE assemblies."""

from __future__ import annotations

import numpy as np
import pytest

from ph_substructuring.analysis.modal import compute_natural_frequencies
from ph_substructuring.fem.bar import assemble_1d_bar, bar_element_matrices
from ph_substructuring.fem.beam import assemble_euler_bernoulli_beam, beam_element_matrices


def test_bar_element_symmetry_and_rigid_body_mode() -> None:
    """Verify element matrices are symmetric and K_e has a rigid-body nullspace [1, 1]^T."""
    M_e, K_e = bar_element_matrices(E=210e9, A=1e-4, rho=7850.0, L_e=0.5)

    assert M_e.shape == (2, 2)
    assert K_e.shape == (2, 2)
    np.testing.assert_allclose(M_e, M_e.T)
    np.testing.assert_allclose(K_e, K_e.T)

    # Rigid body translation [1, 1]^T produces zero internal elastic force
    rigid_disp = np.array([1.0, 1.0])
    np.testing.assert_allclose(K_e @ rigid_disp, np.zeros(2), atol=1e-12)

    # Total mass of element is sum of entries in M_e: rho * A * L_e
    expected_mass = 7850.0 * 1e-4 * 0.5
    assert np.isclose(np.sum(M_e), expected_mass)


def test_clamped_free_bar_analytical_frequencies() -> None:
    """Verify unreduced FE natural frequencies of a clamped-free 1D bar against PDE solution.

    For a uniform clamped-free bar of length L, the analytical natural frequencies are:
        omega_k = ((2*k - 1) * pi / (2 * L)) * sqrt(E / rho),   for k = 1, 2, 3, ...
    """
    L = 2.0
    E = 200e9
    A = 0.001
    rho = 8000.0
    n_elements = 80

    # Clamp left boundary (DOF 0)
    M, K = assemble_1d_bar(n_elements=n_elements, L=L, E=E, A=A, rho=rho, fixed_dofs=[0])
    omega_fe, _ = compute_natural_frequencies(M, K, n_modes=5)

    c_wave = np.sqrt(E / rho)
    k_idx = np.arange(1, 6)
    omega_exact = ((2 * k_idx - 1) * np.pi / (2.0 * L)) * c_wave

    # With 80 linear elements, the first 5 modes should match analytical within 0.2%
    rel_err = np.abs(omega_fe - omega_exact) / omega_exact
    assert np.all(rel_err < 2e-3)


def test_cantilever_euler_bernoulli_beam_analytical_frequencies() -> None:
    """Verify unreduced FE natural frequencies of a cantilever beam against analytical roots.

    For a clamped-free Euler-Bernoulli beam of length L, the analytical frequencies satisfy:
        cos(beta_k L) * cosh(beta_k L) = -1
        omega_k = (beta_k L)^2 * sqrt(E * I / (rho * A * L^4))
    """
    L = 1.5
    E = 210e9
    I = 8.333e-6
    rho = 7850.0
    A = 0.01
    n_elements = 40

    # Clamp left end: w_0 = 0 (DOF 0) and theta_0 = 0 (DOF 1)
    M, K = assemble_euler_bernoulli_beam(
        n_elements=n_elements, L=L, E=E, I=I, rho=rho, A=A, fixed_dofs=[0, 1]
    )
    omega_fe, _ = compute_natural_frequencies(M, K, n_modes=4)

    beta_L = np.array([1.87510407, 4.69409113, 7.85475744, 10.99554073])
    omega_exact = (beta_L**2) * np.sqrt(E * I / (rho * A * L**4))

    rel_err = np.abs(omega_fe - omega_exact) / omega_exact
    assert np.all(rel_err < 1e-5)


def test_invalid_element_parameters_raise() -> None:
    """Ensure non-positive physical constants raise ValueError."""
    with pytest.raises(ValueError):
        bar_element_matrices(E=-1.0, A=1.0, rho=1.0, L_e=1.0)
    with pytest.raises(ValueError):
        beam_element_matrices(E=1.0, I=0.0, rho=1.0, A=1.0, L_e=1.0)
