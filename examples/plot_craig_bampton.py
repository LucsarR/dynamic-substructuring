"""Visual Experiment: Mode Shape Reconstruction & Eigenvalue Convergence Plot.

Runs a parameter sweep over the number of retained fixed-interface normal modes
(n_m = 1, 2, 4, 6) per substructure for a coupled two-substructure cantilever
Euler-Bernoulli beam, reconstructs physical mode shapes via the Craig-Bampton
transformation basis T_CB, and saves a 2-panel diagnostic figure to
`figures/craig_bampton_verification.png`.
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
from ph_substructuring.fem.beam import assemble_euler_bernoulli_beam
from ph_substructuring.viz.plots import plot_cb_convergence_and_modes


def reconstruct_physical_dofs(
    cb_sub: CraigBamptonSubstructure,
    q_sub_reduced: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Map reduced CB coordinates [q_n; u_b] back to original substructure physical DOFs."""
    # u_part = [u_i; u_b] = T_cb @ [q_n; u_b]
    u_part = cb_sub.T_cb @ q_sub_reduced
    n_i = cb_sub.partitioned.n_internal
    n_total = n_i + cb_sub.partitioned.n_boundary

    u_phys = np.zeros((n_total, q_sub_reduced.shape[1]), dtype=np.float64)
    u_phys[cb_sub.partitioned.internal_dofs, :] = u_part[:n_i, :]
    u_phys[cb_sub.partitioned.boundary_dofs, :] = u_part[n_i:, :]
    return u_phys


def main() -> None:
    L_total = 2.0
    E = 210e9
    I = 8.333e-6
    rho = 7850.0
    A = 0.01
    n_elem_sub = 20  # 40 elements total -> 80 active DOFs

    # 1. Full Monolithic FE Reference
    M_mono, K_mono = assemble_euler_bernoulli_beam(
        n_elements=2 * n_elem_sub,
        L=L_total,
        E=E,
        I=I,
        rho=rho,
        A=A,
        fixed_dofs=[0, 1],
    )
    n_compare = 8
    omega_ref, modes_mono = compute_natural_frequencies(M_mono, K_mono, n_modes=n_compare)

    # Extract transverse deflections w(x) at all 41 nodes (including clamped node 0 where w=0)
    x_nodes = np.linspace(0.0, L_total, 2 * n_elem_sub + 1)
    w_ref_nodes = np.vstack([np.zeros((1, n_compare)), modes_mono[0::2, :]])

    # 2. Substructure Full Matrices
    M_sub1, K_sub1 = assemble_euler_bernoulli_beam(
        n_elements=n_elem_sub, L=L_total / 2.0, E=E, I=I, rho=rho, A=A, fixed_dofs=[0, 1]
    )
    M_sub2, K_sub2 = assemble_euler_bernoulli_beam(
        n_elements=n_elem_sub, L=L_total / 2.0, E=E, I=I, rho=rho, A=A, fixed_dofs=None
    )

    b_dofs_1 = [M_sub1.shape[0] - 2, M_sub1.shape[0] - 1]
    b_dofs_2 = [0, 1]

    # 3. Sweep over retained modes per substructure: n_m in {1, 2, 4, 6}
    errors_by_nmodes: dict[int, NDArray[np.float64]] = {}
    w_cb_nodes_plot: NDArray[np.float64] | None = None

    for n_m in [1, 2, 4, 6]:
        cb1 = compute_craig_bampton_reduction(M_sub1, K_sub1, b_dofs_1, n_modes=n_m)
        cb2 = compute_craig_bampton_reduction(M_sub2, K_sub2, b_dofs_2, n_modes=n_m)
        M_cb, K_cb = assemble_coupled_craig_bampton([cb1, cb2], [[0, 1], [0, 1]])

        n_avail = min(n_compare, M_cb.shape[0])
        omega_cb, modes_cb = compute_natural_frequencies(M_cb, K_cb, n_modes=n_avail)
        errors_by_nmodes[n_m] = relative_frequency_error(omega_ref, omega_cb, n_compare=n_avail)

        # Reconstruct physical mode shapes for the n_m = 2 case (only 6 total DOFs!)
        if n_m == 2:
            q1_red = np.vstack([modes_cb[:n_m, :], modes_cb[2 * n_m :, :]])
            q2_red = np.vstack([modes_cb[n_m : 2 * n_m, :], modes_cb[2 * n_m :, :]])

            u1_phys = reconstruct_physical_dofs(cb1, q1_red)
            u2_phys = reconstruct_physical_dofs(cb2, q2_red)
            u_global_phys = np.vstack([u1_phys, u2_phys[2:, :]])
            w_cb_nodes_plot = np.vstack([np.zeros((1, n_avail)), u_global_phys[0::2, :]])

    assert w_cb_nodes_plot is not None

    # 4. Generate and save the visual plot
    out_file = Path("figures/craig_bampton_verification.png")
    plot_cb_convergence_and_modes(
        x_nodes=x_nodes,
        modes_ref=w_ref_nodes[:, :3],
        modes_cb_full=w_cb_nodes_plot[:, :3],
        omega_ref=omega_ref[:3],
        errors_by_nmodes=errors_by_nmodes,
        interface_x=L_total / 2.0,
        save_path=out_file,
        show=False,
    )
    print(f"Saved diagnostic plot to: {out_file.resolve()}")


if __name__ == "__main__":
    main()
