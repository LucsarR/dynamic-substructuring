"""Demonstration of the Classical Fixed-Interface Craig-Bampton (CB) Method.

Models a clamped-free Euler-Bernoulli cantilever beam partitioned into two
substructures (Omega^(1) and Omega^(2)) connected at interface Gamma (x = L/2).
Compares the reduced coupled CB natural frequencies against the unreduced
monolithic Finite Element model.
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
from ph_substructuring.fem.beam import assemble_euler_bernoulli_beam


def main() -> None:
    # 1. Physical and geometric parameters of the global cantilever beam
    L_total = 2.0  # Total length [m]
    E = 210e9  # Young's modulus (Steel) [Pa]
    I = 8.333e-6  # Second moment of area [m^4]
    rho = 7850.0  # Mass density [kg/m^3]
    A = 0.01  # Cross-sectional area [m^2]

    n_elem_sub = 20  # Elements per substructure (40 elements total)
    n_modes_keep = 4  # Fixed-interface normal modes retained per substructure

    # 2. Assemble Monolithic Reference Model (40 elements, clamped at x = 0)
    M_mono, K_mono = assemble_euler_bernoulli_beam(
        n_elements=2 * n_elem_sub,
        L=L_total,
        E=E,
        I=I,
        rho=rho,
        A=A,
        fixed_dofs=[0, 1],  # Clamp left end: w(0) = 0, theta(0) = 0
    )

    # 3. Assemble Substructure 1: Left half [0, L/2], clamped at x = 0
    M_sub1, K_sub1 = assemble_euler_bernoulli_beam(
        n_elements=n_elem_sub,
        L=L_total / 2.0,
        E=E,
        I=I,
        rho=rho,
        A=A,
        fixed_dofs=[0, 1],
    )
    # Interface Gamma is at the right tip of Substructure 1 (last 2 DOFs: w_b, theta_b)
    n_dof_1 = M_sub1.shape[0]
    b_dofs_1 = [n_dof_1 - 2, n_dof_1 - 1]
    cb_sub1 = compute_craig_bampton_reduction(
        M_sub1, K_sub1, boundary_dofs=b_dofs_1, n_modes=n_modes_keep
    )

    # 4. Assemble Substructure 2: Right half [L/2, L], free at x = L
    M_sub2, K_sub2 = assemble_euler_bernoulli_beam(
        n_elements=n_elem_sub,
        L=L_total / 2.0,
        E=E,
        I=I,
        rho=rho,
        A=A,
        fixed_dofs=None,
    )
    # Interface Gamma is at the left tip of Substructure 2 (first 2 DOFs: w_b, theta_b)
    b_dofs_2 = [0, 1]
    cb_sub2 = compute_craig_bampton_reduction(
        M_sub2, K_sub2, boundary_dofs=b_dofs_2, n_modes=n_modes_keep
    )

    # 5. Couple Substructures 1 & 2 via Primal Displacement Continuity (u_b^(1) = u_b^(2))
    M_cb_global, K_cb_global = assemble_coupled_craig_bampton(
        substructures=[cb_sub1, cb_sub2],
        interface_dof_maps=[[0, 1], [0, 1]],
    )

    # 6. Compare Global Natural Frequencies
    n_compare = 8
    omega_ref, _ = compute_natural_frequencies(M_mono, K_mono, n_modes=n_compare)
    omega_cb, _ = compute_natural_frequencies(M_cb_global, K_cb_global, n_modes=n_compare)
    rel_err = relative_frequency_error(omega_ref, omega_cb, n_compare=n_compare)

    print("=" * 78)
    print("  CLASSICAL CRAIG-BAMPTON (CB) DYNAMIC SUBSTRUCTURING BENCHMARK")
    print("=" * 78)
    print(f"  Monolithic Full-Order DOFs : {M_mono.shape[0]}")
    print(
        f"  Reduced Coupled CB DOFs    : {M_cb_global.shape[0]} "
        f"({cb_sub1.n_modes} modes Sub1 + {cb_sub2.n_modes} modes Sub2 + 2 interface DOFs)"
    )
    print(f"  Dimension Reduction Factor : {M_mono.shape[0] / M_cb_global.shape[0]:.1f}x")
    print("-" * 78)
    print(f"  {'Mode':<6} | {'Full FE [Hz]':<16} | {'Reduced CB [Hz]':<16} | {'Rel. Error':<14}")
    print("-" * 78)
    for k in range(n_compare):
        f_ref = omega_ref[k] / (2.0 * np.pi)
        f_cb = omega_cb[k] / (2.0 * np.pi)
        print(f"  {k + 1:<6d} | {f_ref:<16.4f} | {f_cb:<16.4f} | {rel_err[k]:<14.3e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
