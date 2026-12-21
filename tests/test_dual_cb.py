"""Unit tests for the Dual Craig-Bampton (DCB) method (Rixen, 2004)."""

from __future__ import annotations

import numpy as np
import pytest

from ph_substructuring.analysis.modal import (
    compute_natural_frequencies,
    relative_frequency_error,
)
from ph_substructuring.cms.dual_cb import (
    assemble_coupled_dual_craig_bampton,
    build_signed_boolean_matrices,
    compute_dual_craig_bampton_substructure,
    compute_interface_compatibility_error,
    reconstruct_dcb_displacements,
    solve_dual_craig_bampton_modes,
)
from ph_substructuring.fem.bar import assemble_1d_bar
from ph_substructuring.fem.beam import assemble_euler_bernoulli_beam


def test_rigid_body_detection_and_residual_flexibility_identities() -> None:
    """Verify automatic rigid-body mode detection and exact algebraic identities of G_res.

    Checks for both a constrained substructure (n_rigid = 0) and a floating
    Euler-Bernoulli beam (n_rigid = 2):
        1. G_res == G_res.T (symmetry)
        2. G_res @ M @ Theta == 0 (exact M-orthogonality to rigid + kept elastic modes)
        3. G_res @ K @ G_res == G_res (exact projection idempotency on deleted subspace)
    """
    # Floating 1D bar: should detect 1 rigid-body mode (axial translation)
    M_bar, K_bar = assemble_1d_bar(n_elements=10, L=1.0, E=200e9, A=1e-3, rho=7800.0)
    dcb_bar = compute_dual_craig_bampton_substructure(M_bar, K_bar, n_modes=3)
    assert dcb_bar.n_rigid == 1
    assert dcb_bar.n_elastic_modes == 3
    assert dcb_bar.n_kept_modes == 4

    # Floating Euler-Bernoulli beam: should detect 2 rigid-body modes (translation + rotation)
    M_beam, K_beam = assemble_euler_bernoulli_beam(
        n_elements=10, L=1.0, E=210e9, I=1e-6, rho=7850.0, A=1e-3, fixed_dofs=None
    )
    dcb_beam = compute_dual_craig_bampton_substructure(M_beam, K_beam, n_modes=4)
    assert dcb_beam.n_rigid == 2
    assert dcb_beam.n_elastic_modes == 4

    # Check exact identities on the floating beam
    G = dcb_beam.G_res
    scale = float(np.linalg.norm(G, ord="fro"))
    np.testing.assert_allclose(G, G.T, atol=1e-13 * scale)

    # M-orthogonality to all kept modes Theta = [R, Phi_f]
    orth_residual = G @ M_beam @ dcb_beam.Theta
    np.testing.assert_allclose(orth_residual, np.zeros_like(orth_residual), atol=1e-12 * scale)

    # Idempotency: G_res @ K @ G_res == G_res
    np.testing.assert_allclose(G @ K_beam @ G, G, rtol=1e-10, atol=1e-11 * scale)

    # Clamped beam: should detect 0 rigid-body modes
    M_clamped, K_clamped = assemble_euler_bernoulli_beam(
        n_elements=10, L=1.0, E=210e9, I=1e-6, rho=7850.0, A=1e-3, fixed_dofs=[0, 1]
    )
    dcb_clamped = compute_dual_craig_bampton_substructure(M_clamped, K_clamped, n_modes=4)
    assert dcb_clamped.n_rigid == 0
    Gc = dcb_clamped.G_res
    np.testing.assert_allclose(
        Gc @ K_clamped @ Gc, Gc, rtol=1e-10, atol=1e-11 * float(np.linalg.norm(Gc))
    )


def test_dcb_full_retention_exactness_bar() -> None:
    """When all elastic modes are kept (G_res == 0), coupled DCB matches monolithic FE to machine precision."""
    L_total = 2.0
    E, A, rho = 210e9, 1e-4, 7850.0
    n_elem_sub = 8

    # Monolithic reference (16 elements, clamped at x = 0)
    M_mono, K_mono = assemble_1d_bar(2 * n_elem_sub, L_total, E, A, rho, fixed_dofs=[0])
    omega_mono, _ = compute_natural_frequencies(M_mono, K_mono)

    # Sub 1: clamped left end (8 DOFs, 0 rigid, 8 elastic -> keep all 8)
    M1, K1 = assemble_1d_bar(n_elem_sub, L_total / 2.0, E, A, rho, fixed_dofs=[0])
    dcb1 = compute_dual_craig_bampton_substructure(M1, K1, n_modes=M1.shape[0])

    # Sub 2: floating right half (9 DOFs, 1 rigid, 8 elastic -> keep all 8 elastic)
    M2, K2 = assemble_1d_bar(n_elem_sub, L_total / 2.0, E, A, rho, fixed_dofs=None)
    dcb2 = compute_dual_craig_bampton_substructure(M2, K2, n_modes=M2.shape[0] - 1)

    # Interface constraint: last DOF of Sub 1 == first DOF of Sub 2
    B_list = build_signed_boolean_matrices(
        [dcb1.n_dof, dcb2.n_dof],
        interface_pairs=[(0, dcb1.n_dof - 1, 1, 0)],
    )
    assembly = assemble_coupled_dual_craig_bampton([dcb1, dcb2], B_list)
    res = solve_dual_craig_bampton_modes(assembly)

    assert res.spurious_eigenvalues.size == 0
    np.testing.assert_allclose(res.omega, omega_mono, rtol=1e-11)


def test_dcb_rixen_vs_static_beam_accuracy_spurious_and_weak_compatibility() -> None:
    """Verify Rixen DCB accuracy, spurious negative eigenvalues, and weak compatibility identity.

    Checks:
        1. Rixen DCB (include_residual_mass=True) achieves high accuracy on a 2-substructure
           cantilever beam and produces exactly n_lambda = 2 spurious negative eigenvalues.
        2. Exact identity for weak interface compatibility: sum_s B^(s) u^(s) == omega^2 M_res lambda.
        3. Static DCB (include_residual_mass=False) has 0 spurious negative eigenvalues and
           exact interface compatibility (B u == 0).
    """
    L_total = 2.0
    E, I, rho, A = 210e9, 8.333e-6, 7850.0, 0.01
    n_elem_sub = 15

    # Monolithic reference (30 elements, 60 active DOFs)
    M_mono, K_mono = assemble_euler_bernoulli_beam(
        2 * n_elem_sub, L_total, E, I, rho, A, fixed_dofs=[0, 1]
    )
    omega_ref, _ = compute_natural_frequencies(M_mono, K_mono, n_modes=6)

    # Substructure 1 (clamped at x=0, 30 DOFs, 0 rigid) & Substructure 2 (floating, 32 DOFs, 2 rigid)
    M1, K1 = assemble_euler_bernoulli_beam(
        n_elem_sub, L_total / 2.0, E, I, rho, A, fixed_dofs=[0, 1]
    )
    M2, K2 = assemble_euler_bernoulli_beam(n_elem_sub, L_total / 2.0, E, I, rho, A, fixed_dofs=None)

    dcb1 = compute_dual_craig_bampton_substructure(M1, K1, n_modes=4)
    dcb2 = compute_dual_craig_bampton_substructure(M2, K2, n_modes=4)

    # Couple w and theta at the interface: (Sub 0, last 2 DOFs) == (Sub 1, first 2 DOFs)
    B_list = build_signed_boolean_matrices(
        [dcb1.n_dof, dcb2.n_dof],
        interface_pairs=[
            (0, dcb1.n_dof - 2, 1, 0),  # w continuity
            (0, dcb1.n_dof - 1, 1, 1),  # theta continuity
        ],
    )

    # --- 1. Full Rixen (2004) DCB with residual mass M_res ---
    asm_rixen = assemble_coupled_dual_craig_bampton(
        [dcb1, dcb2], B_list, include_residual_mass=True
    )
    res_rixen = solve_dual_craig_bampton_modes(asm_rixen, n_modes=6)

    # Must have exactly n_lambda = 2 spurious negative eigenvalues!
    assert res_rixen.spurious_eigenvalues.size == 2
    assert np.all(res_rixen.spurious_eigenvalues < 0.0)

    # High accuracy on the first 6 modes
    err_rixen = relative_frequency_error(omega_ref, res_rixen.omega, n_compare=6)
    assert np.all(err_rixen[:5] < 1e-4)
    assert np.all(err_rixen < 5e-4)

    # Check exact theoretical weak compatibility identity: B u == omega^2 M_res lambda
    u_subs = reconstruct_dcb_displacements(asm_rixen, res_rixen.q_modes, res_rixen.lambda_modes)
    Bu = B_list[0] @ u_subs[0] + B_list[1] @ u_subs[1]
    expected_Bu = (asm_rixen.M_res @ res_rixen.lambda_modes) * (res_rixen.omega**2)
    np.testing.assert_allclose(Bu, expected_Bu, rtol=1e-9, atol=1e-13)

    # Interface gap should be tiny for low modes and strictly non-zero
    gap_rixen = compute_interface_compatibility_error(asm_rixen, u_subs)
    assert np.all(gap_rixen[:3] < 1e-4)
    assert gap_rixen[3] < 2e-3

    # --- 2. Static DCB (MacNeal variant, M_res = 0) ---
    asm_static = assemble_coupled_dual_craig_bampton(
        [dcb1, dcb2], B_list, include_residual_mass=False
    )
    res_static = solve_dual_craig_bampton_modes(asm_static, n_modes=6)

    # Eliminating residual mass eliminates all spurious negative eigenvalues
    assert res_static.spurious_eigenvalues.size == 0

    # Interface compatibility is exact (B u == 0) in Static DCB!
    u_subs_static = reconstruct_dcb_displacements(
        asm_static, res_static.q_modes, res_static.lambda_modes
    )
    gap_static = compute_interface_compatibility_error(asm_static, u_subs_static)
    assert np.all(gap_static < 1e-12)

    # Rixen DCB (with residual inertia) should be more accurate than Static DCB on higher modes
    err_static = relative_frequency_error(omega_ref, res_static.omega, n_compare=6)
    assert np.all(err_static < 2e-2)
    assert err_rixen[5] < err_static[5]


def test_dcb_validation_errors() -> None:
    """Verify input validation in DCB reduction and boolean matrix construction."""
    M, K = assemble_1d_bar(n_elements=4, L=1.0, E=1.0, A=1.0, rho=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        compute_dual_craig_bampton_substructure(M, K, n_modes=-1)
    with pytest.raises(ValueError, match="elastic modes"):
        compute_dual_craig_bampton_substructure(M, K, n_modes=10)
    with pytest.raises(ValueError, match="at least one"):
        build_signed_boolean_matrices([5, 5], interface_pairs=[])
