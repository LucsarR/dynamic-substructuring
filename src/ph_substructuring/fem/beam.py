"""1D Beam Finite Element Formulations: Euler-Bernoulli and Timoshenko (Primal).

Each node has 2 degrees of freedom: transverse deflection w and rotation theta.
An element with length L_e has 4 DOFs: [w_1, theta_1, w_2, theta_2]^T.

- Euler-Bernoulli beam: neglects transverse shear deformation and rotary inertia
  (theta = dw/dz), valid for slender beams (L / h >> 10).
- Timoshenko beam: includes both transverse shear deformation (gamma = dw/dz - theta)
  and cross-sectional rotary inertia (rho * I * theta_tt) via exact static
  locking-free shape functions (Przemieniecki, 1968).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def beam_element_matrices(
    E: float,
    I: float,
    rho: float,
    A: float,
    L_e: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the 4x4 consistent mass and stiffness matrices for an Euler-Bernoulli beam.

    Uses cubic Hermite interpolation polynomials for transverse deflection w(z).

    Parameters
    ----------
    E : float
        Young's modulus [Pa].
    I : float
        Second moment of area [m^4].
    rho : float
        Material mass density [kg/m^3].
    A : float
        Cross-sectional area [m^2].
    L_e : float
        Element length [m].

    Returns
    -------
    M_e : NDArray[np.float64]
        Consistent 4x4 element mass matrix.
    K_e : NDArray[np.float64]
        Consistent 4x4 element bending stiffness matrix.
    """
    if E <= 0 or I <= 0 or rho <= 0 or A <= 0 or L_e <= 0:
        raise ValueError("Physical parameters (E, I, rho, A, L_e) must be strictly positive.")

    L2 = L_e**2
    L3 = L_e**3

    M_e = (rho * A * L_e / 420.0) * np.array(
        [
            [156.0, 22.0 * L_e, 54.0, -13.0 * L_e],
            [22.0 * L_e, 4.0 * L2, 13.0 * L_e, -3.0 * L2],
            [54.0, 13.0 * L_e, 156.0, -22.0 * L_e],
            [-13.0 * L_e, -3.0 * L2, -22.0 * L_e, 4.0 * L2],
        ],
        dtype=np.float64,
    )

    K_e = (E * I / L3) * np.array(
        [
            [12.0, 6.0 * L_e, -12.0, 6.0 * L_e],
            [6.0 * L_e, 4.0 * L2, -6.0 * L_e, 2.0 * L2],
            [-12.0, -6.0 * L_e, 12.0, -6.0 * L_e],
            [6.0 * L_e, 2.0 * L2, -6.0 * L_e, 4.0 * L2],
        ],
        dtype=np.float64,
    )
    return M_e, K_e


def assemble_euler_bernoulli_beam(
    n_elements: int,
    L: float,
    E: float,
    I: float,
    rho: float,
    A: float,
    fixed_dofs: list[int] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Assemble global mass and stiffness matrices for a uniform Euler-Bernoulli beam.

    Each node i in {0, ..., n_elements} has 2 DOFs:
        - DOF 2*i     : transverse displacement w_i
        - DOF 2*i + 1 : cross-sectional rotation theta_i

    Parameters
    ----------
    n_elements : int
        Number of beam finite elements (must be >= 1).
    L : float
        Total length of the beam or substructure [m].
    E : float
        Young's modulus [Pa].
    I : float
        Second moment of area [m^4].
    rho : float
        Material mass density [kg/m^3].
    A : float
        Cross-sectional area [m^2].
    fixed_dofs : list[int] | None, optional
        Indices of constrained DOFs (e.g., [0, 1] for a clamped left end) to
        eliminate. If None, returns the unconstrained (2*(n_elements+1), 2*(n_elements+1))
        matrices.

    Returns
    -------
    M : NDArray[np.float64]
        Assembled global (or substructure) mass matrix.
    K : NDArray[np.float64]
        Assembled global (or substructure) stiffness matrix.
    """
    if n_elements < 1:
        raise ValueError("n_elements must be at least 1.")

    n_dofs = 2 * (n_elements + 1)
    L_e = L / n_elements
    M_e, K_e = beam_element_matrices(E=E, I=I, rho=rho, A=A, L_e=L_e)

    M = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    K = np.zeros((n_dofs, n_dofs), dtype=np.float64)

    for e in range(n_elements):
        idx = slice(2 * e, 2 * e + 4)
        M[idx, idx] += M_e
        K[idx, idx] += K_e

    if fixed_dofs is not None and len(fixed_dofs) > 0:
        free_dofs = np.setdiff1d(np.arange(n_dofs), fixed_dofs)
        M = M[np.ix_(free_dofs, free_dofs)]
        K = K[np.ix_(free_dofs, free_dofs)]

    return M, K


def timoshenko_beam_element_matrices(
    E: float,
    G: float,
    I: float,
    rho: float,
    A: float,
    L_e: float,
    kappa: float = 5.0 / 6.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute locking-free 4x4 consistent mass and stiffness matrices for a Timoshenko beam.

    Uses exact static Timoshenko interpolation polynomials (Przemieniecki, 1968),
    which are completely free of shear locking and smoothly reduce to the exact
    Euler-Bernoulli matrices as the dimensionless shear parameter Phi -> 0:
        Phi = 12 * E * I / (kappa * G * A * L_e^2)

    Includes both translational inertia (rho * A) and cross-sectional rotary inertia
    (rho * I) in the consistent mass matrix M_e = M_t + M_r.

    Parameters
    ----------
    E : float
        Young's modulus [Pa].
    G : float
        Shear modulus [Pa], e.g., G = E / (2 * (1 + nu)).
    I : float
        Second moment of area [m^4].
    rho : float
        Material mass density [kg/m^3].
    A : float
        Cross-sectional area [m^2].
    L_e : float
        Element length [m].
    kappa : float, optional
        Timoshenko shear correction factor (default 5/6 for rectangular sections;
        use ~9/10 for solid circular sections).

    Returns
    -------
    M_e : NDArray[np.float64]
        Consistent 4x4 Timoshenko element mass matrix (translational + rotary inertia).
    K_e : NDArray[np.float64]
        Exact 4x4 Timoshenko element stiffness matrix (bending + shear deformation).
    """
    if E <= 0 or G <= 0 or I <= 0 or rho <= 0 or A <= 0 or L_e <= 0 or kappa <= 0:
        raise ValueError(
            "Physical parameters (E, G, I, rho, A, L_e, kappa) must be strictly positive."
        )

    L2 = L_e**2
    L3 = L_e**3
    Phi = (12.0 * E * I) / (kappa * G * A * L2)
    denom = 1.0 + Phi
    denom2 = denom**2

    # Exact Timoshenko stiffness matrix (bending + shear)
    K_e = (E * I / (denom * L3)) * np.array(
        [
            [12.0, 6.0 * L_e, -12.0, 6.0 * L_e],
            [6.0 * L_e, (4.0 + Phi) * L2, -6.0 * L_e, (2.0 - Phi) * L2],
            [-12.0, -6.0 * L_e, 12.0, -6.0 * L_e],
            [6.0 * L_e, (2.0 - Phi) * L2, -6.0 * L_e, (4.0 + Phi) * L2],
        ],
        dtype=np.float64,
    )

    # Translational inertia matrix M_t (Przemieniecki, 1968)
    m1 = 156.0 + 294.0 * Phi + 140.0 * Phi**2
    m2 = (22.0 + 38.5 * Phi + 17.5 * Phi**2) * L_e
    m3 = 54.0 + 126.0 * Phi + 70.0 * Phi**2
    m4 = (13.0 + 31.5 * Phi + 17.5 * Phi**2) * L_e
    m5 = (4.0 + 7.0 * Phi + 3.5 * Phi**2) * L2
    m6 = (3.0 + 7.0 * Phi + 3.5 * Phi**2) * L2

    M_t = (rho * A * L_e / (420.0 * denom2)) * np.array(
        [
            [m1, m2, m3, -m4],
            [m2, m5, m4, -m6],
            [m3, m4, m1, -m2],
            [-m4, -m6, -m2, m5],
        ],
        dtype=np.float64,
    )

    # Rotary inertia matrix M_r (Przemieniecki, 1968)
    r1 = 36.0
    r2 = (3.0 - 15.0 * Phi) * L_e
    r3 = (4.0 + 5.0 * Phi + 10.0 * Phi**2) * L2
    r4 = (-1.0 - 5.0 * Phi + 5.0 * Phi**2) * L2

    M_r = (rho * I / (30.0 * denom2 * L_e)) * np.array(
        [
            [r1, r2, -r1, r2],
            [r2, r3, -r2, r4],
            [-r1, -r2, r1, -r2],
            [r2, r4, -r2, r3],
        ],
        dtype=np.float64,
    )

    M_e = M_t + M_r
    return M_e, K_e


def assemble_timoshenko_beam(
    n_elements: int,
    L: float,
    E: float,
    G: float,
    I: float,
    rho: float,
    A: float,
    kappa: float = 5.0 / 6.0,
    fixed_dofs: list[int] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Assemble global mass and stiffness matrices for a uniform Timoshenko beam.

    Each node i in {0, ..., n_elements} has 2 DOFs:
        - DOF 2*i     : transverse displacement w_i
        - DOF 2*i + 1 : cross-sectional rotation theta_i

    Parameters
    ----------
    n_elements : int
        Number of Timoshenko finite elements (must be >= 1).
    L : float
        Total length of the beam or substructure [m].
    E : float
        Young's modulus [Pa].
    G : float
        Shear modulus [Pa].
    I : float
        Second moment of area [m^4].
    rho : float
        Material mass density [kg/m^3].
    A : float
        Cross-sectional area [m^2].
    kappa : float, optional
        Shear correction factor (default 5/6).
    fixed_dofs : list[int] | None, optional
        Constrained DOF indices to eliminate. If None, returns unconstrained matrices.

    Returns
    -------
    M : NDArray[np.float64]
        Assembled global (or substructure) Timoshenko mass matrix.
    K : NDArray[np.float64]
        Assembled global (or substructure) Timoshenko stiffness matrix.
    """
    if n_elements < 1:
        raise ValueError("n_elements must be at least 1.")

    n_dofs = 2 * (n_elements + 1)
    L_e = L / n_elements
    M_e, K_e = timoshenko_beam_element_matrices(E=E, G=G, I=I, rho=rho, A=A, L_e=L_e, kappa=kappa)

    M = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    K = np.zeros((n_dofs, n_dofs), dtype=np.float64)

    for e in range(n_elements):
        idx = slice(2 * e, 2 * e + 4)
        M[idx, idx] += M_e
        K[idx, idx] += K_e

    if fixed_dofs is not None and len(fixed_dofs) > 0:
        free_dofs = np.setdiff1d(np.arange(n_dofs), fixed_dofs)
        M = M[np.ix_(free_dofs, free_dofs)]
        K = K[np.ix_(free_dofs, free_dofs)]

    return M, K
