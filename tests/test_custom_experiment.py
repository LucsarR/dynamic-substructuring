"""Custom Craig-Bampton experiments: Stepped/Bi-Material Structures and Mode Back-Projection."""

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
from ph_substructuring.fem.bar import assemble_1d_bar
from ph_substructuring.fem.beam import assemble_euler_bernoulli_beam


def test_custom_stepped_bimaterial_bar() -> None:
    """Experiment 1: Couple a thick Steel bar (Sub 1) to a thin Aluminum bar (Sub 2).

    Verifies that Craig-Bampton accurately predicts the global axial frequencies
    of a heterogeneous, stepped cross-section assembly with a 5x reduction in DOFs.
    """
    n_elem_1 = 20
    n_elem_2 = 20
    L1, E1, A1, rho1 = 1.2, 210e9, 4e-4, 7850.0  # Steel section
    L2, E2, A2, rho2 = 0.8, 70e9, 1e-4, 2700.0  # Aluminum section

    # 1. Build the exact monolithic heterogeneous bar for reference
    M1_full, K1_full = assemble_1d_bar(n_elem_1, L1, E1, A1, rho1, fixed_dofs=None)
    M2_full, K2_full = assemble_1d_bar(n_elem_2, L2, E2, A2, rho2, fixed_dofs=None)

    n_total_nodes = n_elem_1 + n_elem_2 + 1
    M_mono = np.zeros((n_total_nodes, n_total_nodes))
    K_mono = np.zeros((n_total_nodes, n_total_nodes))
    M_mono[: n_elem_1 + 1, : n_elem_1 + 1] += M1_full
    K_mono[: n_elem_1 + 1, : n_elem_1 + 1] += K1_full
    M_mono[n_elem_1:, n_elem_1:] += M2_full
    K_mono[n_elem_1:, n_elem_1:] += K2_full

    # Clamp left end (node 0)
    M_mono = M_mono[1:, 1:]
    K_mono = K_mono[1:, 1:]
    omega_ref, _ = compute_natural_frequencies(M_mono, K_mono, n_modes=5)

    # 2. Substructure 1 (Steel, clamped at left end -> fixed_dofs=[0], interface at right tip)
    M_sub1 = M1_full[1:, 1:]
    K_sub1 = K1_full[1:, 1:]
    cb_steel = compute_craig_bampton_reduction(
        M_sub1, K_sub1, boundary_dofs=[n_elem_1 - 1], n_modes=4
    )

    # 3. Substructure 2 (Aluminum, interface at left tip -> DOF 0, free at right end)
    cb_alu = compute_craig_bampton_reduction(M2_full, K2_full, boundary_dofs=[0], n_modes=4)

    # 4. Couple them at the single shared axial interface DOF [0]
    M_cb, K_cb = assemble_coupled_craig_bampton(
        substructures=[cb_steel, cb_alu],
        interface_dof_maps=[[0], [0]],
    )
    omega_cb, _ = compute_natural_frequencies(M_cb, K_cb, n_modes=5)
    rel_err = relative_frequency_error(omega_ref, omega_cb, n_compare=5)

    print("\n--- Stepped Steel-Aluminum Bar Frequencies [Hz] ---")
    for k in range(5):
        print(
            f"  Mode {k + 1}: Full FE = {omega_ref[k] / (2 * np.pi):8.2f} Hz | "
            f"CB (9 DOFs vs 40) = {omega_cb[k] / (2 * np.pi):8.2f} Hz | "
            f"Rel. Error = {rel_err[k]:.2e}"
        )

    assert M_cb.shape == (9, 9)
    assert np.all(rel_err[:4] < 2e-3)
    assert np.all(rel_err < 5e-3)


def test_mode_shape_back_projection_continuity() -> None:
    """Experiment 2: Reconstruct full physical mode shapes from reduced CB coordinates via T_cb.

    Verifies the CB back-projection u^{(s)} = T_cb^{(s)} q^{(s)}, checking that
    the reconstructed deflection and slope are continuous across the interface Gamma
    and match the monolithic FE mode shapes.
    """
    n_elem_sub = 12
    L_sub = 1.0
    E, I, rho, A = 210e9, 1e-6, 7850.0, 1e-3

    # Full monolithic beam (24 elements, clamped at x=0)
    M_mono, K_mono = assemble_euler_bernoulli_beam(
        2 * n_elem_sub, 2 * L_sub, E, I, rho, A, fixed_dofs=[0, 1]
    )
    _, modes_mono = compute_natural_frequencies(M_mono, K_mono, n_modes=3)

    # Substructures 1 and 2 with 4 modes each
    M1, K1 = assemble_euler_bernoulli_beam(n_elem_sub, L_sub, E, I, rho, A, fixed_dofs=[0, 1])
    cb1 = compute_craig_bampton_reduction(
        M1, K1, boundary_dofs=[M1.shape[0] - 2, M1.shape[0] - 1], n_modes=4
    )

    M2, K2 = assemble_euler_bernoulli_beam(n_elem_sub, L_sub, E, I, rho, A, fixed_dofs=None)
    cb2 = compute_craig_bampton_reduction(M2, K2, boundary_dofs=[0, 1], n_modes=4)

    M_cb, K_cb = assemble_coupled_craig_bampton([cb1, cb2], [[0, 1], [0, 1]])
    _, modes_cb_red = compute_natural_frequencies(M_cb, K_cb, n_modes=3)

    # Extract Substructure 1 and Substructure 2 reduced coordinates for Mode 1:
    # q_global = [q_n^(1) (4), q_n^(2) (4), u_b (2)]
    q1_red = np.concatenate([modes_cb_red[:4, 0], modes_cb_red[8:10, 0]])
    q2_red = np.concatenate([modes_cb_red[4:8, 0], modes_cb_red[8:10, 0]])

    # Back-project reduced coordinates: u_part^(s) = T_cb^(s) @ q_red^(s)
    u1_part = cb1.T_cb @ q1_red
    u2_part = cb2.T_cb @ q2_red

    # Check exact displacement and rotation continuity at the interface!
    # In partitioned ordering [u_i; u_b], the last 2 entries are always u_b:
    np.testing.assert_allclose(u1_part[-2:], u2_part[-2:], atol=1e-14)

    # Map back to original Substructure DOF indices and compare with monolithic Mode 1
    u1_phys = np.zeros_like(u1_part)
    u1_phys[cb1.partitioned.internal_dofs] = u1_part[: cb1.partitioned.n_internal]
    u1_phys[cb1.partitioned.boundary_dofs] = u1_part[cb1.partitioned.n_internal :]

    u2_phys = np.zeros_like(u2_part)
    u2_phys[cb2.partitioned.internal_dofs] = u2_part[: cb2.partitioned.n_internal]
    u2_phys[cb2.partitioned.boundary_dofs] = u2_part[cb2.partitioned.n_internal :]

    # Assemble full reconstructed vector (skipping the duplicate interface DOFs at start of Sub 2)
    u_reconstructed = np.concatenate([u1_phys, u2_phys[2:]])

    # Align arbitrary eigenvector sign and check Modal Assurance Criterion (MAC > 0.99999)
    mac = (np.dot(u_reconstructed, modes_mono[:, 0]) ** 2) / (
        np.dot(u_reconstructed, u_reconstructed) * np.dot(modes_mono[:, 0], modes_mono[:, 0])
    )
    assert mac > 0.999999
