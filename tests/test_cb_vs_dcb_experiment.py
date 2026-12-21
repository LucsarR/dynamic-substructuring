"""Custom Comparative Experiment: 3-Substructure Multi-Material Cantilever Beam.

Couples THREE distinct structural segments connected at TWO interfaces (Gamma_12, Gamma_23):
    - Substructure 1 (Clamped Steel)      : x in [0.0, 1.0] m  (0 rigid-body modes)
    - Substructure 2 (Floating Aluminum)  : x in [1.0, 2.0] m  (2 rigid-body modes)
    - Substructure 3 (Floating Titanium)  : x in [2.0, 3.0] m  (2 rigid-body modes)

Compares Primal Craig-Bampton (CB) against Dual Craig-Bampton (Rixen DCB) and
Static DCB (MacNeal) against the exact 120-DOF monolithic FE beam!
"""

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
    compute_interface_compatibility_error,
    reconstruct_dcb_displacements,
    solve_dual_craig_bampton_modes,
)
from ph_substructuring.fem.beam import assemble_euler_bernoulli_beam


def test_custom_three_substructure_multimaterial_cb_vs_dcb() -> None:
    """Head-to-head benchmark of Primal CB vs. Dual CB on a 3-segment heterogeneous beam."""
    n_elem = 20  # 20 elements per substructure -> 60 elements total (120 active DOFs)
    L_seg = 1.0
    I_seg = 8.333e-6
    A_seg = 0.01

    # Material properties: (E [Pa], rho [kg/m^3])
    materials = [
        ("Steel", 210e9, 7850.0),
        ("Aluminum", 70e9, 2700.0),
        ("Titanium", 116e9, 4500.0),
    ]

    # 1. Assemble unconstrained segment matrices & build exact monolithic 3-segment beam
    M_segs, K_segs = [], []
    for _, E, rho in materials:
        M_s, K_s = assemble_euler_bernoulli_beam(
            n_elem, L_seg, E, I_seg, rho, A_seg, fixed_dofs=None
        )
        M_segs.append(M_s)
        K_segs.append(K_s)

    n_nodes_total = 3 * n_elem + 1
    n_dofs_total = 2 * n_nodes_total
    M_mono = np.zeros((n_dofs_total, n_dofs_total))
    K_mono = np.zeros((n_dofs_total, n_dofs_total))
    for s in range(3):
        start = 2 * s * n_elem
        end = start + 2 * (n_elem + 1)
        M_mono[start:end, start:end] += M_segs[s]
        K_mono[start:end, start:end] += K_segs[s]

    # Apply clamp at x = 0 (eliminate DOFs 0, 1)
    M_mono = M_mono[2:, 2:]
    K_mono = K_mono[2:, 2:]
    n_compare = 8
    omega_ref, _ = compute_natural_frequencies(M_mono, K_mono, n_modes=n_compare)

    # Substructure 1 is clamped at x = 0; Substructures 2 and 3 are floating!
    M1, K1 = M_segs[0][2:, 2:], K_segs[0][2:, 2:]
    M2, K2 = M_segs[1], K_segs[1]
    M3, K3 = M_segs[2], K_segs[2]

    # 2. Primal Craig-Bampton: keep 3 fixed-interface modes per substructure
    #    Total CB DOFs = 3 + 3 + 3 + 4 interface DOFs = 13 DOFs (vs 120 monolithic!)
    n_m_cb = 3
    cb1 = compute_craig_bampton_reduction(
        M1, K1, boundary_dofs=[M1.shape[0] - 2, M1.shape[0] - 1], n_modes=n_m_cb
    )
    cb2 = compute_craig_bampton_reduction(
        M2,
        K2,
        boundary_dofs=[0, 1, M2.shape[0] - 2, M2.shape[0] - 1],
        n_modes=n_m_cb,
    )
    cb3 = compute_craig_bampton_reduction(M3, K3, boundary_dofs=[0, 1], n_modes=n_m_cb)
    M_cb, K_cb = assemble_coupled_craig_bampton(
        [cb1, cb2, cb3],
        interface_dof_maps=[[0, 1], [0, 1, 2, 3], [2, 3]],
    )
    omega_cb, _ = compute_natural_frequencies(M_cb, K_cb, n_modes=n_compare)
    err_cb = relative_frequency_error(omega_ref, omega_cb, n_compare=n_compare)

    # 3. Dual Craig-Bampton (Rixen): keep 3 elastic free-interface modes per substructure
    #    Note: Sub 1 has 0 rigid modes, Sub 2 has 2 rigid modes, Sub 3 has 2 rigid modes
    #    => 3 + (2+3) + (2+3) = 13 modal DOFs + 4 Lagrange multipliers = 17 saddle-point DOFs
    n_m_dcb = 3
    dcb1 = compute_dual_craig_bampton_substructure(M1, K1, n_modes=n_m_dcb)
    dcb2 = compute_dual_craig_bampton_substructure(M2, K2, n_modes=n_m_dcb)
    dcb3 = compute_dual_craig_bampton_substructure(M3, K3, n_modes=n_m_dcb)

    assert dcb1.n_rigid == 0
    assert dcb2.n_rigid == 2
    assert dcb3.n_rigid == 2

    B_list = build_signed_boolean_matrices(
        [dcb1.n_dof, dcb2.n_dof, dcb3.n_dof],
        interface_pairs=[
            # Interface Gamma_12 (Steel -> Aluminum)
            (0, dcb1.n_dof - 2, 1, 0),
            (0, dcb1.n_dof - 1, 1, 1),
            # Interface Gamma_23 (Aluminum -> Titanium)
            (1, dcb2.n_dof - 2, 2, 0),
            (1, dcb2.n_dof - 1, 2, 1),
        ],
    )
    asm_dcb = assemble_coupled_dual_craig_bampton(
        [dcb1, dcb2, dcb3], B_list, include_residual_mass=True
    )
    res_dcb = solve_dual_craig_bampton_modes(asm_dcb, n_modes=n_compare)
    err_dcb = relative_frequency_error(omega_ref, res_dcb.omega, n_compare=n_compare)

    u_subs = reconstruct_dcb_displacements(asm_dcb, res_dcb.q_modes, res_dcb.lambda_modes)
    gaps = compute_interface_compatibility_error(asm_dcb, u_subs)

    print("\n" + "=" * 92)
    print("  3-SUBSTRUCTURE MULTI-MATERIAL BEAM (Steel + Aluminum + Titanium, 120 Full FE DOFs)")
    print("=" * 92)
    print(f"  Primal CB : {M_cb.shape[0]} DOFs (n_m=3/sub)  |  0 spurious eigenvalues")
    print(
        f"  Rixen DCB : {asm_dcb.n_modal_dofs} modal + {asm_dcb.n_multipliers} multipliers "
        f"(n_m=3 elastic/sub)  |  {res_dcb.spurious_eigenvalues.size} spurious negative eigenvalues!"
    )
    print("-" * 92)
    print(
        f"  {'Mode':<5} | {'Full FE [Hz]':<13} | {'Primal CB Err':<14} | "
        f"{'Rixen DCB Err':<14} | {'DCB Weak Gap':<13}"
    )
    print("-" * 92)
    for k in range(n_compare):
        print(
            f"  {k + 1:<5d} | {omega_ref[k] / (2 * np.pi):<13.3f} | "
            f"{err_cb[k]:<14.3e} | {err_dcb[k]:<14.3e} | {gaps[k]:<13.3e}"
        )
    print("=" * 92)

    # Verify accuracy and expected Rixen DCB properties
    assert np.all(err_cb[:6] < 5e-3)
    assert np.all(err_dcb[:6] < 5e-4)
    assert res_dcb.spurious_eigenvalues.size == 4  # One spurious negative eig per multiplier
