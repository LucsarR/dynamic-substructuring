"""Unit tests for the Craig-Bampton (CB) method and primal substructure coupling."""

from __future__ import annotations

import numpy as np
import pytest

from ph_substructuring.analysis.modal import (
    compute_natural_frequencies,
    relative_frequency_error,
)
from ph_substructuring.cms.craig_bampton import (
    assemble_coupled_craig_bampton,
    compute_craig_bampton_reduction,
    partition_substructure_matrices,
)
from ph_substructuring.fem.bar import assemble_1d_bar
from ph_substructuring.fem.beam import assemble_euler_bernoulli_beam


def test_partition_substructure_matrices() -> None:
    """Verify DOF partitioning into internal (i) and boundary (b) subblocks."""
    M, K = assemble_1d_bar(n_elements=4, L=1.0, E=100.0, A=1.0, rho=1.0)
    # 5 DOFs total: [0, 1, 2, 3, 4]. Suppose DOFs 0 and 4 are boundaries.
    part = partition_substructure_matrices(M, K, boundary_dofs=[0, 4])

    assert part.n_internal == 3
    assert part.n_boundary == 2
    np.testing.assert_array_equal(part.internal_dofs, np.array([1, 2, 3]))
    np.testing.assert_array_equal(part.boundary_dofs, np.array([0, 4]))

    assert part.M_ii.shape == (3, 3)
    assert part.M_ib.shape == (3, 2)
    assert part.M_bi.shape == (2, 3)
    assert part.M_bb.shape == (2, 2)

    # Check block symmetry
    np.testing.assert_allclose(part.K_ib, part.K_bi.T)
    np.testing.assert_allclose(part.M_ib, part.M_bi.T)


def test_craig_bampton_substructure_structure_and_orthogonality() -> None:
    """Verify mathematical properties of the CB reduction basis and reduced matrices.

    Specifically checks:
        1. Phi_n^T M_ii Phi_n = I (mass-orthogonality of fixed-interface modes)
        2. Phi_n^T K_ii Phi_n = diag(omega_n^2) (stiffness-orthogonality)
        3. The modal-boundary stiffness coupling block K_cb[:n_m, n_m:] is identically zero!
           (Because Phi_n^T (K_ii Psi_c + K_ib) = Phi_n^T (0) = 0).
    """
    M, K = assemble_1d_bar(n_elements=10, L=1.0, E=200e9, A=1e-3, rho=7800.0)
    # Substructure with left end clamped (eliminated) and right end as interface boundary
    M_sub = M[1:, 1:]
    K_sub = K[1:, 1:]
    boundary_dofs = [M_sub.shape[0] - 1]  # Rightmost tip DOF

    n_modes = 4
    cb = compute_craig_bampton_reduction(M_sub, K_sub, boundary_dofs=boundary_dofs, n_modes=n_modes)

    # 1. Check dimensions
    assert cb.n_modes == n_modes
    assert cb.n_boundary == 1
    assert cb.T_cb.shape == (10, n_modes + 1)
    assert cb.M_cb.shape == (n_modes + 1, n_modes + 1)
    assert cb.K_cb.shape == (n_modes + 1, n_modes + 1)

    # 2. Check modal block of M_cb is Identity: I_{n_m}
    np.testing.assert_allclose(cb.M_cb[:n_modes, :n_modes], np.eye(n_modes), atol=1e-12)

    # 3. Check modal block of K_cb is diagonal with omega_n^2
    np.testing.assert_allclose(
        cb.K_cb[:n_modes, :n_modes],
        np.diag(cb.omega_n**2),
        rtol=1e-12,
        atol=1e-12 * np.max(cb.omega_n**2),
    )

    # 4. Crucial CB property: zero elastic coupling between fixed-interface modes and constraint modes
    np.testing.assert_allclose(
        cb.K_cb[:n_modes, n_modes:],
        np.zeros((n_modes, 1)),
        atol=1e-12 * np.max(cb.omega_n**2),
    )


def test_craig_bampton_full_retention_exactness() -> None:
    """When all internal modes are retained (n_modes == n_internal), CB is an exact coordinate transform.

    Therefore, the coupled CB global eigenvalues must match the unreduced monolithic FE
    eigenvalues to machine precision.
    """
    L_total = 2.0
    E = 210e9
    A = 1e-4
    rho = 7850.0
    n_elem_per_sub = 8

    # Reference monolithic bar: 16 elements, clamped at left end (x=0), free at right end (x=L)
    M_mono, K_mono = assemble_1d_bar(
        n_elements=2 * n_elem_per_sub, L=L_total, E=E, A=A, rho=rho, fixed_dofs=[0]
    )
    omega_mono, _ = compute_natural_frequencies(M_mono, K_mono)

    # Substructure 1: Left half [0, L/2], clamped at x=0 (DOF 0 eliminated), interface at right end
    M_1, K_1 = assemble_1d_bar(
        n_elements=n_elem_per_sub, L=L_total / 2.0, E=E, A=A, rho=rho, fixed_dofs=[0]
    )
    # Substructure 1 has 8 DOFs: 0..6 are internal, 7 is the shared interface Γ
    cb_1 = compute_craig_bampton_reduction(
        M_1, K_1, boundary_dofs=[n_elem_per_sub - 1], n_modes=n_elem_per_sub - 1
    )

    # Substructure 2: Right half [L/2, L], free-floating before coupling, interface at left end (DOF 0)
    M_2, K_2 = assemble_1d_bar(
        n_elements=n_elem_per_sub, L=L_total / 2.0, E=E, A=A, rho=rho, fixed_dofs=None
    )
    # Substructure 2 has 9 DOFs: DOF 0 is the shared interface Γ, DOFs 1..8 are internal
    cb_2 = compute_craig_bampton_reduction(M_2, K_2, boundary_dofs=[0], n_modes=n_elem_per_sub)

    # Couple Substructure 1 and Substructure 2 at shared global boundary DOF 0
    M_coupled, K_coupled = assemble_coupled_craig_bampton(
        substructures=[cb_1, cb_2],
        interface_dof_maps=[[0], [0]],
    )
    omega_coupled, _ = compute_natural_frequencies(M_coupled, K_coupled)

    np.testing.assert_allclose(omega_coupled, omega_mono, rtol=1e-11)


def test_craig_bampton_reduced_beam_convergence() -> None:
    """Verify that a truncated CB model of two coupled Euler-Bernoulli beams accurately captures low modes."""
    L_total = 2.0
    E = 210e9
    I = 1e-6
    rho = 7850.0
    A = 1e-3
    n_elem_sub = 15  # 30 elements total in monolithic model

    # Monolithic cantilever beam (clamped at x=0 -> fixed_dofs=[0, 1])
    M_mono, K_mono = assemble_euler_bernoulli_beam(
        n_elements=2 * n_elem_sub, L=L_total, E=E, I=I, rho=rho, A=A, fixed_dofs=[0, 1]
    )
    omega_mono, _ = compute_natural_frequencies(M_mono, K_mono, n_modes=6)

    # Substructure 1 (clamped at left end -> fixed_dofs=[0, 1]; interface at right end -> last 2 DOFs)
    M_1, K_1 = assemble_euler_bernoulli_beam(
        n_elements=n_elem_sub, L=L_total / 2.0, E=E, I=I, rho=rho, A=A, fixed_dofs=[0, 1]
    )
    n_dof_1 = M_1.shape[0]
    cb_1 = compute_craig_bampton_reduction(
        M_1, K_1, boundary_dofs=[n_dof_1 - 2, n_dof_1 - 1], n_modes=4
    )

    # Substructure 2 (free-floating; interface at left end -> DOFs [0, 1])
    M_2, K_2 = assemble_euler_bernoulli_beam(
        n_elements=n_elem_sub, L=L_total / 2.0, E=E, I=I, rho=rho, A=A, fixed_dofs=None
    )
    cb_2 = compute_craig_bampton_reduction(M_2, K_2, boundary_dofs=[0, 1], n_modes=4)

    # Couple the 2 boundary DOFs (w_interface, theta_interface) -> global boundary DOFs [0, 1]
    M_cb, K_cb = assemble_coupled_craig_bampton(
        substructures=[cb_1, cb_2],
        interface_dof_maps=[[0, 1], [0, 1]],
    )

    # Full system has 60 DOFs; reduced system has only 4 + 4 + 2 = 10 DOFs (6x reduction!)
    assert M_mono.shape == (60, 60)
    assert M_cb.shape == (10, 10)

    omega_cb, _ = compute_natural_frequencies(M_cb, K_cb, n_modes=6)
    rel_errors = relative_frequency_error(omega_mono, omega_cb, n_compare=6)

    # First 5 natural frequencies should be accurate within 0.05% (5e-4), and 6th within 0.4% (4e-3)
    assert np.all(rel_errors[:5] < 5e-4)
    assert np.all(rel_errors < 4e-3)
    # By Rayleigh-Ritz principle, primal CB eigenvalues must approach from above (omega_cb >= omega_mono)
    assert np.all(omega_cb >= omega_mono - 1e-9)


def test_partition_validation_errors() -> None:
    """Verify input validation in partitioning and reduction functions."""
    M, K = assemble_1d_bar(n_elements=3, L=1.0, E=1.0, A=1.0, rho=1.0)

    with pytest.raises(ValueError, match="non-empty"):
        partition_substructure_matrices(M, K, boundary_dofs=[])

    with pytest.raises(ValueError, match="duplicate"):
        partition_substructure_matrices(M, K, boundary_dofs=[0, 0])

    with pytest.raises(ValueError, match="n_modes"):
        compute_craig_bampton_reduction(M, K, boundary_dofs=[0], n_modes=10)
