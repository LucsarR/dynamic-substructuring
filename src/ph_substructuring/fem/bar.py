"""1D Axial Bar Finite Element Formulation (Primal / Displacement-Based).

Governs axial deformation:
    rho * A * u_tt - (E * A * u_z)_z = f_ext(z, t)
with constitutive relation sigma = E * du/dz.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def bar_element_matrices(
    E: float,
    A: float,
    rho: float,
    L_e: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the consistent 2x2 element mass and stiffness matrices for a 1D bar.

    Uses linear Lagrange shape functions N_1(xi) = 1 - xi/L_e, N_2(xi) = xi/L_e.

    Parameters
    ----------
    E : float
        Young's modulus [Pa].
    A : float
        Cross-sectional area [m^2].
    rho : float
        Material mass density [kg/m^3].
    L_e : float
        Element length [m].

    Returns
    -------
    M_e : NDArray[np.float64]
        Consistent element mass matrix of shape (2, 2):
        M_e = (rho * A * L_e / 6) * [[2, 1], [1, 2]]
    K_e : NDArray[np.float64]
        Element stiffness matrix of shape (2, 2):
        K_e = (E * A / L_e) * [[1, -1], [-1, 1]]
    """
    if E <= 0 or A <= 0 or rho <= 0 or L_e <= 0:
        raise ValueError("Physical parameters (E, A, rho, L_e) must be strictly positive.")

    M_e = (rho * A * L_e / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    K_e = (E * A / L_e) * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    return M_e, K_e


def assemble_1d_bar(
    n_elements: int,
    L: float,
    E: float,
    A: float,
    rho: float,
    fixed_dofs: list[int] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Assemble global mass and stiffness matrices for a uniform 1D axial bar.

    The mesh consists of `n_elements` uniform 2-node linear bar elements, yielding
    `n_nodes = n_elements + 1` total axial degrees of freedom (u_0, u_1, ..., u_N).

    Parameters
    ----------
    n_elements : int
        Number of finite elements in the bar (must be >= 1).
    L : float
        Total length of the bar or substructure [m].
    E : float
        Young's modulus [Pa].
    A : float
        Cross-sectional area [m^2].
    rho : float
        Mass density [kg/m^3].
    fixed_dofs : list[int] | None, optional
        Indices of constrained (Dirichlet u = 0) DOFs to eliminate from the
        assembled matrices. If None, returns the unconstrained (free-floating)
        (n_elements + 1, n_elements + 1) matrices.

    Returns
    -------
    M : NDArray[np.float64]
        Assembled global (or substructure) mass matrix.
    K : NDArray[np.float64]
        Assembled global (or substructure) stiffness matrix.
    """
    if n_elements < 1:
        raise ValueError("n_elements must be at least 1.")

    n_dofs = n_elements + 1
    L_e = L / n_elements
    M_e, K_e = bar_element_matrices(E=E, A=A, rho=rho, L_e=L_e)

    M = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    K = np.zeros((n_dofs, n_dofs), dtype=np.float64)

    for e in range(n_elements):
        idx = slice(e, e + 2)
        M[idx, idx] += M_e
        K[idx, idx] += K_e

    if fixed_dofs is not None and len(fixed_dofs) > 0:
        free_dofs = np.setdiff1d(np.arange(n_dofs), fixed_dofs)
        M = M[np.ix_(free_dofs, free_dofs)]
        K = K[np.ix_(free_dofs, free_dofs)]

    return M, K
