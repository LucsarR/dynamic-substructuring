"""Unit tests & CB/DCB substructuring verification for Timoshenko beams, 2D trusses, and 2D frames."""

from __future__ import annotations

import numpy as np

from ph_substructuring.analysis.modal import (
    compute_natural_frequencies,
    relative_frequency_error,
)
from ph_substructuring.cms.craig_bampton import (
    assemble_coupled_craig_bampton,
    compute_craig_bampton_reduction,
)
from ph_substructuring.cms.dual_cb import (
    assemble_coupled_dual_craig_bampton,
    build_signed_boolean_matrices,
    compute_dual_craig_bampton_substructure,
    solve_dual_craig_bampton_modes,
)
from ph_substructuring.fem.beam import (
    assemble_euler_bernoulli_beam,
    assemble_timoshenko_beam,
    timoshenko_beam_element_matrices,
)
from ph_substructuring.fem.frame import (
    assemble_frame_2d,
    build_multistory_frame_2d,
    frame_element_matrices,
)
from ph_substructuring.fem.truss import (
    build_multibay_truss_2d,
    truss_element_matrices,
)


def test_timoshenko_analytical_simply_supported_and_slender_limit() -> None:
    """Verify Timoshenko beam against exact simply-supported dispersion relation and EB slender limit.

    For a simply-supported Timoshenko beam of length L with mode wavenumber k_n = n*pi/L,
    the exact analytical natural frequencies satisfy the biquadratic dispersion equation:
        (rho*I / (kappa*G*A)) * omega^4 - (1 + E*I*k_n^2/(kappa*G*A) + (I/A)*k_n^2) * omega^2
            + (E*I / (rho*A)) * k_n^4 = 0
    """
    # Thick rectangular steel beam (L/h = 5 -> strong shear & rotary inertia effects!)
    L = 1.0
    b = 0.1
    h = 0.2
    A = b * h
    I = b * h**3 / 12.0
    E = 210e9
    nu = 0.3
    G = E / (2.0 * (1.0 + nu))
    rho = 7850.0
    kappa = 5.0 / 6.0
    n_elem = 30

    # Simply-supported: w(0) = 0 (DOF 0) and w(L) = 0 (DOF 2*n_elem)
    fixed = [0, 2 * n_elem]
    M_timo, K_timo = assemble_timoshenko_beam(
        n_elem, L, E, G, I, rho, A, kappa=kappa, fixed_dofs=fixed
    )
    omega_fe, _ = compute_natural_frequencies(M_timo, K_timo, n_modes=4)

    # Exact analytical roots for modes n = 1, 2, 3, 4
    omega_exact = []
    for n in range(1, 5):
        k_n = n * np.pi / L
        a_coef = rho * I / (kappa * G * A)
        b_coef = -(1.0 + (E * I * k_n**2) / (kappa * G * A) + (I / A) * k_n**2)
        c_coef = (E * I / (rho * A)) * k_n**4
        # Smaller positive root is the flexural bending branch
        disc = np.sqrt(b_coef**2 - 4.0 * a_coef * c_coef)
        omega_sq = (-b_coef - disc) / (2.0 * a_coef)
        omega_exact.append(np.sqrt(omega_sq))
    omega_exact_arr = np.array(omega_exact)

    rel_err = relative_frequency_error(omega_exact_arr, omega_fe, n_compare=4)
    assert np.all(rel_err[:2] < 5e-4)
    assert np.all(rel_err < 5e-3)

    # Thick beam Timoshenko frequencies must be strictly softer than Euler-Bernoulli
    M_eb, K_eb = assemble_euler_bernoulli_beam(n_elem, L, E, I, rho, A, fixed_dofs=fixed)
    omega_eb, _ = compute_natural_frequencies(M_eb, K_eb, n_modes=4)
    assert np.all(omega_fe < 0.95 * omega_eb)

    # Slender beam limit (L/h = 200): Timoshenko must smoothly converge to Euler-Bernoulli (no shear locking!)
    h_thin = 0.005
    A_thin = b * h_thin
    I_thin = b * h_thin**3 / 12.0
    M_t_thin, K_t_thin = assemble_timoshenko_beam(
        20, L, E, G, I_thin, rho, A_thin, kappa=kappa, fixed_dofs=[0, 1]
    )
    M_eb_thin, K_eb_thin = assemble_euler_bernoulli_beam(
        20, L, E, I_thin, rho, A_thin, fixed_dofs=[0, 1]
    )
    w_t_thin, _ = compute_natural_frequencies(M_t_thin, K_t_thin, n_modes=3)
    w_eb_thin, _ = compute_natural_frequencies(M_eb_thin, K_eb_thin, n_modes=3)
    np.testing.assert_allclose(w_t_thin, w_eb_thin, rtol=2e-3)


def test_timoshenko_beam_cb_and_dual_cb() -> None:
    """Verify both Primal CB and Dual CB work accurately on a thick Timoshenko cantilever beam."""
    L_total = 1.6
    b, h = 0.1, 0.2
    A, I = b * h, b * h**3 / 12.0
    E, nu, rho = 210e9, 0.3, 7850.0
    G = E / (2.0 * (1.0 + nu))
    n_elem_sub = 12

    M_mono, K_mono = assemble_timoshenko_beam(
        2 * n_elem_sub, L_total, E, G, I, rho, A, fixed_dofs=[0, 1]
    )
    omega_ref, _ = compute_natural_frequencies(M_mono, K_mono, n_modes=5)

    M1, K1 = assemble_timoshenko_beam(n_elem_sub, L_total / 2.0, E, G, I, rho, A, fixed_dofs=[0, 1])
    M2, K2 = assemble_timoshenko_beam(n_elem_sub, L_total / 2.0, E, G, I, rho, A, fixed_dofs=None)

    # Primal CB (4 modes/sub + 2 interface = 10 DOFs vs 48 Full FE DOFs)
    cb1 = compute_craig_bampton_reduction(M1, K1, [M1.shape[0] - 2, M1.shape[0] - 1], n_modes=4)
    cb2 = compute_craig_bampton_reduction(M2, K2, [0, 1], n_modes=4)
    M_cb, K_cb = assemble_coupled_craig_bampton([cb1, cb2], [[0, 1], [0, 1]])
    omega_cb, _ = compute_natural_frequencies(M_cb, K_cb, n_modes=5)
    err_cb = relative_frequency_error(omega_ref, omega_cb, n_compare=5)
    assert np.all(err_cb[:3] < 1e-4)
    assert np.all(err_cb < 2e-3)

    # Dual CB (Rixen): Sub 2 is floating (2 rigid-body modes!)
    dcb1 = compute_dual_craig_bampton_substructure(M1, K1, n_modes=4)
    dcb2 = compute_dual_craig_bampton_substructure(M2, K2, n_modes=4)
    assert dcb1.n_rigid == 0
    assert dcb2.n_rigid == 2

    B_list = build_signed_boolean_matrices(
        [dcb1.n_dof, dcb2.n_dof],
        [(0, dcb1.n_dof - 2, 1, 0), (0, dcb1.n_dof - 1, 1, 1)],
    )
    asm_dcb = assemble_coupled_dual_craig_bampton([dcb1, dcb2], B_list, include_residual_mass=True)
    res_dcb = solve_dual_craig_bampton_modes(asm_dcb, n_modes=5)
    err_dcb = relative_frequency_error(omega_ref, res_dcb.omega, n_compare=5)
    assert np.all(err_dcb < 5e-4)
    assert res_dcb.spurious_eigenvalues.size == 2


def test_2d_truss_rigid_body_modes_and_cb_dcb_substructuring() -> None:
    """Verify 2D truss element invariants, 3 floating rigid-body modes, and CB/DCB coupling.

    Splits an 8-bay cantilevered 2D truss boom into two 4-bay substructures
    coupled across 2 interface nodes (4 DOFs: ux_bot, uy_bot, ux_top, uy_top).
    """
    # Element symmetry and mass conservation
    M_e, K_e = truss_element_matrices(0.0, 0.0, 0.6, 0.8, E=70e9, A=5e-4, rho=2700.0)
    np.testing.assert_allclose(M_e, M_e.T)
    np.testing.assert_allclose(K_e, K_e.T)
    assert np.isclose(np.sum(M_e[0::2, 0::2]), 2700.0 * 5e-4 * 1.0)

    # 8-bay Aluminum space truss boom
    bay_len, height = 0.8, 0.6
    E, A, rho = 70e9, 4e-4, 2700.0
    n_bays_sub = 4

    truss_mono = build_multibay_truss_2d(
        n_bays=2 * n_bays_sub,
        bay_length=bay_len,
        height=height,
        E=E,
        A=A,
        rho=rho,
        clamp_left=True,
        cross_bracing=True,
    )
    n_compare = 6
    omega_ref, _ = compute_natural_frequencies(truss_mono.M, truss_mono.K, n_modes=n_compare)

    # Substructure 1: Left 4 bays (clamped at x = 0)
    sub1 = build_multibay_truss_2d(
        n_bays=n_bays_sub,
        bay_length=bay_len,
        height=height,
        E=E,
        A=A,
        rho=rho,
        x_origin=0.0,
        clamp_left=True,
        cross_bracing=True,
        include_left_vertical=True,
    )
    # Substructure 2: Right 4 bays (floating! omit left vertical to avoid double-counting)
    sub2 = build_multibay_truss_2d(
        n_bays=n_bays_sub,
        bay_length=bay_len,
        height=height,
        E=E,
        A=A,
        rho=rho,
        x_origin=n_bays_sub * bay_len,
        clamp_left=False,
        cross_bracing=True,
        include_left_vertical=False,
    )

    # Interface nodes: right station of Sub 1 [2*n_bays_sub, 2*n_bays_sub+1] <-> left station of Sub 2 [0, 1]
    b_dofs_1 = sub1.active_dofs_for_nodes([2 * n_bays_sub, 2 * n_bays_sub + 1])
    b_dofs_2 = sub2.active_dofs_for_nodes([0, 1])
    assert len(b_dofs_1) == 4
    assert len(b_dofs_2) == 4

    # 1. Primal CB (6 internal modes/sub + 4 interface = 16 DOFs vs 32 Full FE DOFs)
    cb1 = compute_craig_bampton_reduction(sub1.M, sub1.K, b_dofs_1, n_modes=6)
    cb2 = compute_craig_bampton_reduction(sub2.M, sub2.K, b_dofs_2, n_modes=6)
    M_cb, K_cb = assemble_coupled_craig_bampton([cb1, cb2], [[0, 1, 2, 3], [0, 1, 2, 3]])
    omega_cb, _ = compute_natural_frequencies(M_cb, K_cb, n_modes=n_compare)
    err_cb = relative_frequency_error(omega_ref, omega_cb, n_compare=n_compare)
    assert np.all(err_cb < 2e-3)

    # 2. Dual CB (Rixen): Sub 2 MUST detect exactly 3 rigid-body modes in 2D!
    dcb1 = compute_dual_craig_bampton_substructure(sub1.M, sub1.K, n_modes=6)
    dcb2 = compute_dual_craig_bampton_substructure(sub2.M, sub2.K, n_modes=6)
    assert dcb1.n_rigid == 0
    assert dcb2.n_rigid == 3

    pairs = [(0, d1, 1, d2) for d1, d2 in zip(b_dofs_1, b_dofs_2, strict=True)]
    B_list = build_signed_boolean_matrices([dcb1.n_dof, dcb2.n_dof], pairs)
    asm_dcb = assemble_coupled_dual_craig_bampton([dcb1, dcb2], B_list, include_residual_mass=True)
    res_dcb = solve_dual_craig_bampton_modes(asm_dcb, n_modes=n_compare)
    err_dcb = relative_frequency_error(omega_ref, res_dcb.omega, n_compare=n_compare)

    assert np.all(err_dcb < 1e-3)
    assert res_dcb.spurious_eigenvalues.size == 4  # 4 interface Lagrange multipliers

    # 3. Full-retention exactness check for Dual CB on the 2D truss
    dcb1_full = compute_dual_craig_bampton_substructure(sub1.M, sub1.K, n_modes=sub1.n_active_dofs)
    dcb2_full = compute_dual_craig_bampton_substructure(
        sub2.M, sub2.K, n_modes=sub2.n_active_dofs - 3
    )
    asm_exact = assemble_coupled_dual_craig_bampton([dcb1_full, dcb2_full], B_list)
    res_exact = solve_dual_craig_bampton_modes(asm_exact, n_modes=n_compare)
    np.testing.assert_allclose(res_exact.omega, omega_ref, rtol=1e-10)


def test_2d_frame_rigid_body_modes_and_multistory_cb_dcb() -> None:
    """Verify 2D Timoshenko frame element invariance, 3 floating RBMs, and 4-story CB/DCB coupling."""
    E, nu, rho = 210e9, 0.3, 7850.0
    G = E / (2.0 * (1.0 + nu))
    b, h = 0.15, 0.25
    A, I = b * h, b * h**3 / 12.0

    # Single inclined frame element should have 3 rigid-body modes (zero eigenvalues)
    M_e, K_e = frame_element_matrices(
        0.0, 0.0, 1.2, 1.6, E=E, A=A, I=I, rho=rho, beam_theory="timoshenko", G=G
    )
    np.testing.assert_allclose(M_e, M_e.T)
    np.testing.assert_allclose(K_e, K_e.T)
    eigs_e = np.linalg.eigvalsh(K_e)
    assert np.sum(eigs_e < 1e-8 * np.max(eigs_e)) == 3

    # 4-story, 1-bay rigid Timoshenko frame split at Floor 2 into Lower (Stories 1-2) & Upper (Stories 3-4)
    story_h, bay_w = 3.0, 4.0
    n_elem_mem = 3
    n_compare = 6

    frame_mono, _ = build_multistory_frame_2d(
        n_stories=4,
        n_bays=1,
        story_height=story_h,
        bay_width=bay_w,
        E=E,
        A=A,
        I=I,
        rho=rho,
        n_elem_per_member=n_elem_mem,
        clamp_base=True,
        beam_theory="timoshenko",
        G=G,
    )
    omega_ref, _ = compute_natural_frequencies(frame_mono.M, frame_mono.K, n_modes=n_compare)

    # Lower substructure (Stories 1-2, clamped at ground)
    sub_low, joints_low = build_multistory_frame_2d(
        n_stories=2,
        n_bays=1,
        story_height=story_h,
        bay_width=bay_w,
        E=E,
        A=A,
        I=I,
        rho=rho,
        n_elem_per_member=n_elem_mem,
        y_origin=0.0,
        clamp_base=True,
        include_base_girders=False,
        beam_theory="timoshenko",
        G=G,
    )
    # Upper substructure (Stories 3-4, floating! No duplicate Floor 2 girder)
    sub_up, joints_up = build_multistory_frame_2d(
        n_stories=2,
        n_bays=1,
        story_height=story_h,
        bay_width=bay_w,
        E=E,
        A=A,
        I=I,
        rho=rho,
        n_elem_per_member=n_elem_mem,
        y_origin=2.0 * story_h,
        clamp_base=False,
        include_base_girders=False,
        beam_theory="timoshenko",
        G=G,
    )

    # Interface at Floor 2: 2 column joints * 3 DOFs/joint = 6 interface DOFs
    b_low = sub_low.active_dofs_for_nodes(joints_low[2])
    b_up = sub_up.active_dofs_for_nodes(joints_up[0])
    assert len(b_low) == 6
    assert len(b_up) == 6

    # 1. Primal CB (8 modes/sub + 6 interface = 22 DOFs vs 96 Full FE DOFs -> 4.4x reduction!)
    cb_low = compute_craig_bampton_reduction(sub_low.M, sub_low.K, b_low, n_modes=8)
    cb_up = compute_craig_bampton_reduction(sub_up.M, sub_up.K, b_up, n_modes=8)
    M_cb, K_cb = assemble_coupled_craig_bampton([cb_low, cb_up], [list(range(6)), list(range(6))])
    omega_cb, _ = compute_natural_frequencies(M_cb, K_cb, n_modes=n_compare)
    err_cb = relative_frequency_error(omega_ref, omega_cb, n_compare=n_compare)
    assert np.all(err_cb < 1e-3)

    # 2. Dual CB (Rixen): Upper 2-story frame MUST detect exactly 3 rigid-body modes!
    dcb_low = compute_dual_craig_bampton_substructure(sub_low.M, sub_low.K, n_modes=8)
    dcb_up = compute_dual_craig_bampton_substructure(sub_up.M, sub_up.K, n_modes=8)
    assert dcb_low.n_rigid == 0
    assert dcb_up.n_rigid == 3

    pairs = [(0, d1, 1, d2) for d1, d2 in zip(b_low, b_up, strict=True)]
    B_list = build_signed_boolean_matrices([dcb_low.n_dof, dcb_up.n_dof], pairs)
    asm_dcb = assemble_coupled_dual_craig_bampton(
        [dcb_low, dcb_up], B_list, include_residual_mass=True
    )
    res_dcb = solve_dual_craig_bampton_modes(asm_dcb, n_modes=n_compare)
    err_dcb = relative_frequency_error(omega_ref, res_dcb.omega, n_compare=n_compare)

    assert np.all(err_dcb < 2e-4)
    assert res_dcb.spurious_eigenvalues.size == 6  # 6 Lagrange multipliers at Floor 2

    # 3. Full-retention exactness check for Primal CB on the 4-story frame
    cb_low_full = compute_craig_bampton_reduction(
        sub_low.M, sub_low.K, b_low, n_modes=sub_low.n_active_dofs - 6
    )
    cb_up_full = compute_craig_bampton_reduction(
        sub_up.M, sub_up.K, b_up, n_modes=sub_up.n_active_dofs - 6
    )
    M_cb_ex, K_cb_ex = assemble_coupled_craig_bampton(
        [cb_low_full, cb_up_full], [list(range(6)), list(range(6))]
    )
    omega_cb_ex, _ = compute_natural_frequencies(M_cb_ex, K_cb_ex, n_modes=n_compare)
    np.testing.assert_allclose(omega_cb_ex, omega_ref, rtol=1e-10)


def test_frame_general_assembly_validation() -> None:
    """Verify validation checks in assemble_frame_2d and timoshenko_beam_element_matrices."""
    nodes = [(0.0, 0.0), (1.0, 0.0)]
    elems = [(0, 1)]
    model = assemble_frame_2d(nodes, elems, E=200e9, A=1e-3, I=1e-6, rho=7800.0)
    assert model.M.shape == (6, 6)
    M_t, K_t = timoshenko_beam_element_matrices(200e9, 80e9, 1e-6, 7800.0, 1e-3, 0.5)
    assert M_t.shape == (4, 4) and K_t.shape == (4, 4)
