"""Visual Benchmark: Primal Craig-Bampton (CB) vs. Dual Craig-Bampton (DCB).

Generates a 4-panel comparative diagnostic figure saved to:
    figures/dual_craig_bampton_comparison.png

Compares on a 2-substructure cantilever Euler-Bernoulli beam (80 Full FE DOFs):
    1. Global mode shape reconstruction (Full FE vs. Primal CB vs. Dual CB).
    2. Eigenvalue relative error: Primal CB vs. Rixen DCB (with M_res) vs. Static DCB (M_res = 0).
    3. Weak interface compatibility gap ||B u|| / ||u|| across modes.
    4. First-order state-space pole spectrum highlighting the unstable RHP spurious poles
       of Rixen DCB (motivating structure-preserving port-Hamiltonian reduction).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ph_substructuring.analysis.modal import (
    compute_natural_frequencies,
    relative_frequency_error,
)
from ph_substructuring.cms.craig_bampton import (
    CraigBamptonSubstructure,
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
from ph_substructuring.viz.plots import plot_cb_vs_dcb_comparison


def reconstruct_cb_physical(
    cb_sub: CraigBamptonSubstructure, q_sub: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map reduced CB coordinates [q_n; u_b] back to physical substructure DOFs."""
    u_part = cb_sub.T_cb @ q_sub
    n_i = cb_sub.partitioned.n_internal
    u_phys = np.zeros((n_i + cb_sub.partitioned.n_boundary, q_sub.shape[1]))
    u_phys[cb_sub.partitioned.internal_dofs, :] = u_part[:n_i, :]
    u_phys[cb_sub.partitioned.boundary_dofs, :] = u_part[n_i:, :]
    return u_phys


def main() -> None:
    # 1. Global Cantilever Beam Parameters (same benchmark as demo_craig_bampton.py)
    L_total = 2.0
    E = 210e9
    I = 8.333e-6
    rho = 7850.0
    A = 0.01
    n_elem_sub = 20  # 40 elements total -> 80 active DOFs
    n_compare = 8

    # Full Monolithic FE Reference
    M_mono, K_mono = assemble_euler_bernoulli_beam(
        2 * n_elem_sub, L_total, E, I, rho, A, fixed_dofs=[0, 1]
    )
    omega_ref, modes_mono = compute_natural_frequencies(M_mono, K_mono, n_modes=n_compare)
    x_full = np.linspace(0.0, L_total, 2 * n_elem_sub + 1)
    x_sub1 = np.linspace(0.0, L_total / 2.0, n_elem_sub + 1)
    x_sub2 = np.linspace(L_total / 2.0, L_total, n_elem_sub + 1)
    w_ref_full = np.vstack([np.zeros((1, n_compare)), modes_mono[0::2, :]])

    # Substructure 1 (Clamped at x = 0) and Substructure 2 (Floating!)
    M1, K1 = assemble_euler_bernoulli_beam(
        n_elem_sub, L_total / 2.0, E, I, rho, A, fixed_dofs=[0, 1]
    )
    M2, K2 = assemble_euler_bernoulli_beam(n_elem_sub, L_total / 2.0, E, I, rho, A, fixed_dofs=None)

    # 2. Primal Craig-Bampton: keep n_m = 4 fixed-interface modes per substructure
    #    Total reduced DOFs = 4 + 4 + 2 interface = 10 DOFs
    n_m_cb = 4
    cb1 = compute_craig_bampton_reduction(
        M1, K1, boundary_dofs=[M1.shape[0] - 2, M1.shape[0] - 1], n_modes=n_m_cb
    )
    cb2 = compute_craig_bampton_reduction(M2, K2, boundary_dofs=[0, 1], n_modes=n_m_cb)
    M_cb, K_cb = assemble_coupled_craig_bampton([cb1, cb2], [[0, 1], [0, 1]])
    omega_cb, modes_cb = compute_natural_frequencies(M_cb, K_cb, n_modes=n_compare)
    err_cb = relative_frequency_error(omega_ref, omega_cb, n_compare=n_compare)

    # Back-project CB mode shapes
    q1_cb = np.vstack([modes_cb[:n_m_cb, :], modes_cb[2 * n_m_cb :, :]])
    q2_cb = np.vstack([modes_cb[n_m_cb : 2 * n_m_cb, :], modes_cb[2 * n_m_cb :, :]])
    u1_cb = reconstruct_cb_physical(cb1, q1_cb)
    u2_cb = reconstruct_cb_physical(cb2, q2_cb)
    u_cb_global = np.vstack([u1_cb, u2_cb[2:, :]])
    w_cb_full = np.vstack([np.zeros((1, n_compare)), u_cb_global[0::2, :]])

    # 3. Dual Craig-Bampton (Rixen, 2004): keep 4 free-interface modes total per substructure
    #    Sub 1: 0 rigid + 4 elastic = 4 modal DOFs
    #    Sub 2: 2 rigid + 2 elastic = 4 modal DOFs  (same 8 modal DOFs + 2 multipliers = 10 DOFs!)
    dcb1 = compute_dual_craig_bampton_substructure(M1, K1, n_modes=4)
    dcb2 = compute_dual_craig_bampton_substructure(M2, K2, n_modes=2)

    B_list = build_signed_boolean_matrices(
        [dcb1.n_dof, dcb2.n_dof],
        interface_pairs=[
            (0, dcb1.n_dof - 2, 1, 0),
            (0, dcb1.n_dof - 1, 1, 1),
        ],
    )

    # 3a. Rixen DCB (with residual mass M_res)
    asm_rixen = assemble_coupled_dual_craig_bampton(
        [dcb1, dcb2], B_list, include_residual_mass=True
    )
    res_rixen = solve_dual_craig_bampton_modes(asm_rixen, n_modes=n_compare)
    err_dcb_rixen = relative_frequency_error(omega_ref, res_rixen.omega, n_compare=n_compare)

    # Reconstruct DCB physical displacements on each substructure
    u_dcb_subs = reconstruct_dcb_displacements(asm_rixen, res_rixen.q_modes, res_rixen.lambda_modes)
    w_dcb_sub1 = np.vstack([np.zeros((1, n_compare)), u_dcb_subs[0][0::2, :]])
    w_dcb_sub2 = u_dcb_subs[1][0::2, :]
    dcb_gap = compute_interface_compatibility_error(asm_rixen, u_dcb_subs)

    # 3b. Static DCB / MacNeal (without residual mass, M_res = 0)
    asm_static = assemble_coupled_dual_craig_bampton(
        [dcb1, dcb2], B_list, include_residual_mass=False
    )
    res_static = solve_dual_craig_bampton_modes(asm_static, n_modes=n_compare)
    err_dcb_static = relative_frequency_error(omega_ref, res_static.omega, n_compare=n_compare)

    # Print formatted comparison table
    print("=" * 94)
    print(
        "  PRIMAL CRAIG-BAMPTON (CB) vs. DUAL CRAIG-BAMPTON (DCB) — 10 TOTAL DOFs vs. 80 FULL FE DOFs"
    )
    print("=" * 94)
    print(
        f"  {'Mode':<5} | {'Full FE [Hz]':<13} | {'Primal CB Err':<14} | "
        f"{'Rixen DCB Err':<14} | {'Static DCB Err':<14} | {'DCB Gap':<11}"
    )
    print("-" * 94)
    for k in range(n_compare):
        print(
            f"  {k + 1:<5d} | {omega_ref[k] / (2 * np.pi):<13.3f} | "
            f"{err_cb[k]:<14.3e} | {err_dcb_rixen[k]:<14.3e} | "
            f"{err_dcb_static[k]:<14.3e} | {dcb_gap[k]:<11.3e}"
        )
    print("-" * 94)
    print(
        f"  Rixen DCB Spurious Negative Eigenvalues (mu = omega^2 < 0): {res_rixen.spurious_eigenvalues}"
    )
    print("=" * 94)

    # 4. Generate 4-panel diagnostic figure
    out_file = Path("figures/dual_craig_bampton_comparison.png")
    plot_cb_vs_dcb_comparison(
        x_nodes_sub1=x_sub1,
        x_nodes_sub2=x_sub2,
        w_ref_full=w_ref_full,
        x_nodes_full=x_full,
        w_cb_full=w_cb_full,
        w_dcb_sub1=w_dcb_sub1,
        w_dcb_sub2=w_dcb_sub2,
        omega_ref=omega_ref,
        err_cb=err_cb,
        err_dcb_rixen=err_dcb_rixen,
        err_dcb_static=err_dcb_static,
        dcb_compat_gap=dcb_gap,
        spurious_eigs=res_rixen.spurious_eigenvalues,
        omega_dcb_phys=res_rixen.omega,
        interface_x=L_total / 2.0,
        cb_label="Primal CB (4+4 modes + 2 interface = 10 DOFs)",
        dcb_label="Rixen DCB (4+4 modes + 2 multipliers = 10 DOFs)",
        save_path=out_file,
        show=False,
    )
    print(f"Saved 4-panel comparison plot to: {out_file.resolve()}")


if __name__ == "__main__":
    main()
