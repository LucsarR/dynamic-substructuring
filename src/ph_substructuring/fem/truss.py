"""2D Pin-Jointed Truss Finite Element Formulation (Primal / Displacement-Based).

Each node i has 2 global degrees of freedom:
    - DOF 2*i     : horizontal displacement u_x
    - DOF 2*i + 1 : vertical displacement   u_y

Each truss member carries axial stiffness (E*A/L_e) rotated into global 2D
coordinates via direction cosines (c, s), and consistent 2D translational
inertia (rho*A*L_e/6) in both local axial and transverse directions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Truss2DModel:
    """Container for an assembled 2D pin-jointed truss mesh and FE matrices."""

    nodes: NDArray[np.float64]
    elements: NDArray[np.intp]
    M: NDArray[np.float64]
    K: NDArray[np.float64]
    free_dofs: NDArray[np.intp]
    fixed_dofs: NDArray[np.intp]

    @property
    def n_nodes(self) -> int:
        """Total number of nodes in the truss mesh."""
        return int(self.nodes.shape[0])

    @property
    def n_elements(self) -> int:
        """Total number of bar members in the truss mesh."""
        return int(self.elements.shape[0])

    @property
    def n_active_dofs(self) -> int:
        """Number of unconstrained active DOFs (dimension of M and K)."""
        return int(self.free_dofs.size)

    def active_dofs_for_nodes(self, node_ids: list[int] | NDArray[np.intp]) -> list[int]:
        """Return active (reduced) matrix indices corresponding to the given node IDs.

        Useful for passing `boundary_dofs` to Craig-Bampton or building boolean
        localization matrices B^(s) for Dual Craig-Bampton.
        """
        free_lookup = {int(g_dof): idx for idx, g_dof in enumerate(self.free_dofs)}
        active: list[int] = []
        for nid in node_ids:
            for local in (0, 1):
                g_dof = 2 * int(nid) + local
                if g_dof in free_lookup:
                    active.append(free_lookup[g_dof])
        return active

    def expand_displacements(self, u_active: NDArray[np.float64]) -> NDArray[np.float64]:
        """Reinsert zero values at fixed DOFs to obtain full (2 * n_nodes, ...) displacements."""
        n_total = 2 * self.n_nodes
        if u_active.ndim == 1:
            u_full = np.zeros(n_total, dtype=np.float64)
            u_full[self.free_dofs] = u_active
            return u_full
        u_full = np.zeros((n_total, u_active.shape[1]), dtype=np.float64)
        u_full[self.free_dofs, :] = u_active
        return u_full


def truss_element_matrices(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    E: float,
    A: float,
    rho: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the 4x4 global consistent mass and stiffness matrices for a 2D truss bar.

    Global element DOF ordering: [u_x1, u_y1, u_x2, u_y2]^T.

    Parameters
    ----------
    x1, y1 : float
        Coordinates of start node [m].
    x2, y2 : float
        Coordinates of end node [m].
    E : float
        Young's modulus [Pa].
    A : float
        Cross-sectional area [m^2].
    rho : float
        Material mass density [kg/m^3].

    Returns
    -------
    M_e : NDArray[np.float64]
        4x4 global consistent mass matrix (rotationally invariant, SPD).
    K_e : NDArray[np.float64]
        4x4 global axial stiffness matrix T^T K_local T.
    """
    if E <= 0 or A <= 0 or rho <= 0:
        raise ValueError("Physical parameters (E, A, rho) must be strictly positive.")

    dx = x2 - x1
    dy = y2 - y1
    L_e = float(np.hypot(dx, dy))
    if L_e <= 0.0:
        raise ValueError("Truss element length must be strictly positive (coincident nodes).")

    c = dx / L_e
    s = dy / L_e

    # Global axial stiffness: K_e = (E*A / L_e) * [c, s, -c, -s]^T [c, s, -c, -s]
    vec = np.array([c, s, -c, -s], dtype=np.float64)
    K_e = (E * A / L_e) * np.outer(vec, vec)

    # Consistent 2D translational mass matrix:
    # M_local = (rho*A*L_e / 6) * [[2I, I], [I, 2I]], which is invariant under 2D rotation T
    M_e = (rho * A * L_e / 6.0) * np.array(
        [
            [2.0, 0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0, 1.0],
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    return M_e, K_e


def assemble_truss_2d(
    nodes: NDArray[np.float64] | list[tuple[float, float]],
    elements: NDArray[np.intp] | list[tuple[int, int]],
    E: float | NDArray[np.float64],
    A: float | NDArray[np.float64],
    rho: float | NDArray[np.float64],
    fixed_dofs: list[int] | NDArray[np.intp] | None = None,
) -> Truss2DModel:
    """Assemble global mass and stiffness matrices for an arbitrary 2D pin-jointed truss.

    Parameters
    ----------
    nodes : array-like of shape (n_nodes, 2)
        Node coordinates [[x_0, y_0], [x_1, y_1], ...] in meters.
    elements : array-like of shape (n_elements, 2)
        Element connectivity [[n_start, n_end], ...] using 0-based node indices.
    E : float or NDArray[np.float64]
        Young's modulus [Pa] (scalar or per-element array of length n_elements).
    A : float or NDArray[np.float64]
        Cross-sectional area [m^2] (scalar or per-element array).
    rho : float or NDArray[np.float64]
        Mass density [kg/m^3] (scalar or per-element array).
    fixed_dofs : list[int] | NDArray[np.intp] | None, optional
        Global DOF indices (2*node + {0: ux, 1: uy}) constrained to zero.

    Returns
    -------
    Truss2DModel
        Assembled truss model containing M, K, mesh topology, and DOF mappings.
    """
    nodes_arr = np.asarray(nodes, dtype=np.float64)
    elems_arr = np.asarray(elements, dtype=np.intp)

    if nodes_arr.ndim != 2 or nodes_arr.shape[1] != 2:
        raise ValueError(f"nodes must have shape (n_nodes, 2), got {nodes_arr.shape}.")
    if elems_arr.ndim != 2 or elems_arr.shape[1] != 2 or elems_arr.shape[0] == 0:
        raise ValueError(f"elements must have shape (n_elements, 2), got {elems_arr.shape}.")

    n_nodes = nodes_arr.shape[0]
    n_elems = elems_arr.shape[0]
    if np.any(elems_arr < 0) or np.any(elems_arr >= n_nodes):
        raise ValueError("Element node indices out of bounds.")

    E_arr = np.broadcast_to(np.asarray(E, dtype=np.float64), (n_elems,))
    A_arr = np.broadcast_to(np.asarray(A, dtype=np.float64), (n_elems,))
    rho_arr = np.broadcast_to(np.asarray(rho, dtype=np.float64), (n_elems,))

    n_dofs = 2 * n_nodes
    M = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    K = np.zeros((n_dofs, n_dofs), dtype=np.float64)

    for e in range(n_elems):
        n1, n2 = int(elems_arr[e, 0]), int(elems_arr[e, 1])
        x1, y1 = float(nodes_arr[n1, 0]), float(nodes_arr[n1, 1])
        x2, y2 = float(nodes_arr[n2, 0]), float(nodes_arr[n2, 1])
        M_e, K_e = truss_element_matrices(
            x1, y1, x2, y2, float(E_arr[e]), float(A_arr[e]), float(rho_arr[e])
        )
        dofs = np.array([2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1], dtype=np.intp)
        grid = np.ix_(dofs, dofs)
        M[grid] += M_e
        K[grid] += K_e

    if fixed_dofs is not None and len(fixed_dofs) > 0:
        fixed_arr = np.unique(np.asarray(fixed_dofs, dtype=np.intp))
        free_arr = np.setdiff1d(np.arange(n_dofs, dtype=np.intp), fixed_arr)
        M = M[np.ix_(free_arr, free_arr)]
        K = K[np.ix_(free_arr, free_arr)]
    else:
        fixed_arr = np.empty((0,), dtype=np.intp)
        free_arr = np.arange(n_dofs, dtype=np.intp)

    return Truss2DModel(
        nodes=nodes_arr,
        elements=elems_arr,
        M=M,
        K=K,
        free_dofs=free_arr,
        fixed_dofs=fixed_arr,
    )


def build_multibay_truss_2d(
    n_bays: int,
    bay_length: float,
    height: float,
    E: float,
    A: float,
    rho: float,
    x_origin: float = 0.0,
    clamp_left: bool = True,
    cross_bracing: bool = True,
    include_left_vertical: bool = True,
) -> Truss2DModel:
    """Build a parametric multi-bay 2D rectangular space-truss boom.

    Node numbering for bay station j in {0, ..., n_bays}:
        - Bottom chord node: 2*j     at (x_origin + j*bay_length, 0)
        - Top chord node   : 2*j + 1 at (x_origin + j*bay_length, height)

    Each bay includes bottom chord, top chord, right vertical batten, and either
    single diagonal or X cross-bracing. When `clamp_left=True`, both left-end
    nodes (0 and 1) are pinned (ux = uy = 0), forming a cantilevered truss boom.
    When `clamp_left=False`, the truss is floating (3 rigid-body modes in 2D).

    Parameters
    ----------
    n_bays : int
        Number of truss bays (>= 1).
    bay_length : float
        Horizontal length of each bay [m].
    height : float
        Vertical depth/height of the truss [m].
    E, A, rho : float
        Young's modulus [Pa], member cross-sectional area [m^2], density [kg/m^3].
    x_origin : float, optional
        Starting x-coordinate of station 0 (useful when placing Substructure 2
        adjacent to Substructure 1).
    clamp_left : bool, optional
        If True, pins nodes 0 and 1 (u_x = u_y = 0). If False, leaves unconstrained.
    cross_bracing : bool, optional
        If True, adds both diagonals per bay (X-bracing) for symmetric stiffness.
        If False, alternates single diagonals (Pratt/Warren-like).
    include_left_vertical : bool, optional
        If True, adds the vertical batten connecting node 0 to node 1. When
        substructuring two adjacent trusses at a shared vertical station, set
        `include_left_vertical=False` on the right substructure to avoid
        double-counting the shared interface vertical member!

    Returns
    -------
    Truss2DModel
        Assembled multi-bay truss model.
    """
    if n_bays < 1:
        raise ValueError("n_bays must be at least 1.")

    nodes: list[tuple[float, float]] = []
    for j in range(n_bays + 1):
        x = x_origin + j * bay_length
        nodes.append((x, 0.0))  # Bottom chord node 2*j
        nodes.append((x, height))  # Top chord node    2*j + 1

    elements: list[tuple[int, int]] = []
    if include_left_vertical and not clamp_left:
        # Only add left vertical if not clamped (clamped nodes 0 & 1 are rigid anyway)
        elements.append((0, 1))
    elif include_left_vertical and clamp_left:
        # Including it does not affect active DOFs, keeps topology complete for plotting
        elements.append((0, 1))

    for j in range(n_bays):
        b_l, t_l = 2 * j, 2 * j + 1
        b_r, t_r = 2 * (j + 1), 2 * (j + 1) + 1

        elements.append((b_l, b_r))  # Bottom chord
        elements.append((t_l, t_r))  # Top chord
        elements.append((b_r, t_r))  # Right vertical batten
        elements.append((b_l, t_r))  # Ascending diagonal
        if cross_bracing:
            elements.append((t_l, b_r))  # Descending diagonal

    fixed_dofs = [0, 1, 2, 3] if clamp_left else None
    return assemble_truss_2d(
        nodes=nodes,
        elements=elements,
        E=E,
        A=A,
        rho=rho,
        fixed_dofs=fixed_dofs,
    )
