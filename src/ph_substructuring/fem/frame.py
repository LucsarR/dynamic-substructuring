"""2D Rigid-Jointed Frame Finite Element Formulation (Primal / Displacement-Based).

Each node i has 3 global degrees of freedom:
    - DOF 3*i     : horizontal displacement u_x
    - DOF 3*i + 1 : vertical displacement   u_y
    - DOF 3*i + 2 : in-plane rotation       theta_z

Each frame member combines 1D axial bar behavior (`fem.bar`) with either
Euler-Bernoulli or Timoshenko bending behavior (`fem.beam`), rotated from
local member coordinates to global 2D coordinates via the 6x6 orthogonal
transformation matrix T = blkdiag(R_3, R_3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ph_substructuring.fem.bar import bar_element_matrices
from ph_substructuring.fem.beam import (
    beam_element_matrices,
    timoshenko_beam_element_matrices,
)

BeamTheory = Literal["euler_bernoulli", "timoshenko"]


@dataclass(frozen=True)
class Frame2DModel:
    """Container for an assembled 2D rigid-jointed frame mesh and FE matrices."""

    nodes: NDArray[np.float64]
    elements: NDArray[np.intp]
    M: NDArray[np.float64]
    K: NDArray[np.float64]
    free_dofs: NDArray[np.intp]
    fixed_dofs: NDArray[np.intp]
    beam_theory: BeamTheory

    @property
    def n_nodes(self) -> int:
        """Total number of nodes in the frame mesh."""
        return int(self.nodes.shape[0])

    @property
    def n_elements(self) -> int:
        """Total number of frame elements in the mesh."""
        return int(self.elements.shape[0])

    @property
    def n_active_dofs(self) -> int:
        """Number of unconstrained active DOFs (dimension of M and K)."""
        return int(self.free_dofs.size)

    def active_dofs_for_nodes(self, node_ids: list[int] | NDArray[np.intp]) -> list[int]:
        """Return active matrix indices [u_x, u_y, theta_z] for the given node IDs."""
        free_lookup = {int(g_dof): idx for idx, g_dof in enumerate(self.free_dofs)}
        active: list[int] = []
        for nid in node_ids:
            for local in (0, 1, 2):
                g_dof = 3 * int(nid) + local
                if g_dof in free_lookup:
                    active.append(free_lookup[g_dof])
        return active

    def expand_displacements(self, u_active: NDArray[np.float64]) -> NDArray[np.float64]:
        """Reinsert zero values at fixed DOFs to obtain full (3 * n_nodes, ...) displacements."""
        n_total = 3 * self.n_nodes
        if u_active.ndim == 1:
            u_full = np.zeros(n_total, dtype=np.float64)
            u_full[self.free_dofs] = u_active
            return u_full
        u_full = np.zeros((n_total, u_active.shape[1]), dtype=np.float64)
        u_full[self.free_dofs, :] = u_active
        return u_full


def frame_element_matrices(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    E: float,
    A: float,
    I: float,
    rho: float,
    beam_theory: BeamTheory = "euler_bernoulli",
    G: float | None = None,
    kappa: float = 5.0 / 6.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the 6x6 global mass and stiffness matrices for a 2D rigid frame member.

    Global element DOF ordering: [u_x1, u_y1, theta_1, u_x2, u_y2, theta_2]^T.

    Parameters
    ----------
    x1, y1 : float
        Start node coordinates [m].
    x2, y2 : float
        End node coordinates [m].
    E : float
        Young's modulus [Pa].
    A : float
        Cross-sectional area [m^2].
    I : float
        Second moment of area [m^4].
    rho : float
        Material mass density [kg/m^3].
    beam_theory : {"euler_bernoulli", "timoshenko"}, optional
        Bending model for the frame member (default "euler_bernoulli").
    G : float | None, optional
        Shear modulus [Pa], required when `beam_theory == "timoshenko"`.
    kappa : float, optional
        Timoshenko shear correction factor (default 5/6).

    Returns
    -------
    M_e : NDArray[np.float64]
        6x6 global consistent frame element mass matrix T^T M_local T.
    K_e : NDArray[np.float64]
        6x6 global frame element stiffness matrix T^T K_local T.
    """
    dx = x2 - x1
    dy = y2 - y1
    L_e = float(np.hypot(dx, dy))
    if L_e <= 0.0:
        raise ValueError("Frame element length must be strictly positive (coincident nodes).")

    # Local 1D axial and bending element matrices
    M_bar, K_bar = bar_element_matrices(E=E, A=A, rho=rho, L_e=L_e)
    if beam_theory == "euler_bernoulli":
        M_beam, K_beam = beam_element_matrices(E=E, I=I, rho=rho, A=A, L_e=L_e)
    elif beam_theory == "timoshenko":
        if G is None:
            raise ValueError("Shear modulus G must be provided when beam_theory='timoshenko'.")
        M_beam, K_beam = timoshenko_beam_element_matrices(
            E=E, G=G, I=I, rho=rho, A=A, L_e=L_e, kappa=kappa
        )
    else:
        raise ValueError(f"Unsupported beam_theory: {beam_theory!r}.")

    # Assemble 6x6 local matrices in ordering [u1', w1', theta1', u2', w2', theta2']
    M_local = np.zeros((6, 6), dtype=np.float64)
    K_local = np.zeros((6, 6), dtype=np.float64)

    axial_idx = np.array([0, 3], dtype=np.intp)
    bend_idx = np.array([1, 2, 4, 5], dtype=np.intp)

    M_local[np.ix_(axial_idx, axial_idx)] = M_bar
    K_local[np.ix_(axial_idx, axial_idx)] = K_bar
    M_local[np.ix_(bend_idx, bend_idx)] = M_beam
    K_local[np.ix_(bend_idx, bend_idx)] = K_beam

    # Orthogonal local-to-global rotation matrix T = blkdiag(R_3, R_3)
    c = dx / L_e
    s = dy / L_e
    R3 = np.array(
        [
            [c, s, 0.0],
            [-s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T = np.zeros((6, 6), dtype=np.float64)
    T[:3, :3] = R3
    T[3:, 3:] = R3

    M_e = T.T @ M_local @ T
    K_e = T.T @ K_local @ T
    return M_e, K_e


def assemble_frame_2d(
    nodes: NDArray[np.float64] | list[tuple[float, float]],
    elements: NDArray[np.intp] | list[tuple[int, int]],
    E: float | NDArray[np.float64],
    A: float | NDArray[np.float64],
    I: float | NDArray[np.float64],
    rho: float | NDArray[np.float64],
    fixed_dofs: list[int] | NDArray[np.intp] | None = None,
    beam_theory: BeamTheory = "euler_bernoulli",
    G: float | NDArray[np.float64] | None = None,
    kappa: float = 5.0 / 6.0,
) -> Frame2DModel:
    """Assemble global mass and stiffness matrices for an arbitrary 2D rigid frame.

    Parameters
    ----------
    nodes : array-like of shape (n_nodes, 2)
        Node coordinates [[x_0, y_0], ...] in meters.
    elements : array-like of shape (n_elements, 2)
        Element connectivity [[n_start, n_end], ...] using 0-based node indices.
    E, A, I, rho : float or NDArray[np.float64]
        Young's modulus [Pa], area [m^2], second moment of area [m^4], density [kg/m^3].
        May be scalars or per-element arrays of length n_elements.
    fixed_dofs : list[int] | NDArray[np.intp] | None, optional
        Global DOF indices (3*node + {0: ux, 1: uy, 2: theta_z}) constrained to zero.
    beam_theory : {"euler_bernoulli", "timoshenko"}, optional
        Beam bending formulation (default "euler_bernoulli").
    G : float | NDArray[np.float64] | None, optional
        Shear modulus [Pa] (required if `beam_theory == "timoshenko"`).
    kappa : float, optional
        Shear correction factor (default 5/6).

    Returns
    -------
    Frame2DModel
        Assembled 2D frame model with M, K, mesh topology, and DOF mappings.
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
    I_arr = np.broadcast_to(np.asarray(I, dtype=np.float64), (n_elems,))
    rho_arr = np.broadcast_to(np.asarray(rho, dtype=np.float64), (n_elems,))
    G_arr = np.broadcast_to(np.asarray(G, dtype=np.float64), (n_elems,)) if G is not None else None

    n_dofs = 3 * n_nodes
    M = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    K = np.zeros((n_dofs, n_dofs), dtype=np.float64)

    for e in range(n_elems):
        n1, n2 = int(elems_arr[e, 0]), int(elems_arr[e, 1])
        x1, y1 = float(nodes_arr[n1, 0]), float(nodes_arr[n1, 1])
        x2, y2 = float(nodes_arr[n2, 0]), float(nodes_arr[n2, 1])
        M_e, K_e = frame_element_matrices(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            E=float(E_arr[e]),
            A=float(A_arr[e]),
            I=float(I_arr[e]),
            rho=float(rho_arr[e]),
            beam_theory=beam_theory,
            G=float(G_arr[e]) if G_arr is not None else None,
            kappa=kappa,
        )
        dofs = np.array(
            [3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2],
            dtype=np.intp,
        )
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

    return Frame2DModel(
        nodes=nodes_arr,
        elements=elems_arr,
        M=M,
        K=K,
        free_dofs=free_arr,
        fixed_dofs=fixed_arr,
        beam_theory=beam_theory,
    )


def build_multistory_frame_2d(
    n_stories: int,
    n_bays: int,
    story_height: float,
    bay_width: float,
    E: float,
    A: float,
    I: float,
    rho: float,
    n_elem_per_member: int = 3,
    y_origin: float = 0.0,
    clamp_base: bool = True,
    include_base_girders: bool = False,
    beam_theory: BeamTheory = "euler_bernoulli",
    G: float | None = None,
    kappa: float = 5.0 / 6.0,
) -> tuple[Frame2DModel, dict[int, list[int]]]:
    """Build a parametric multi-story, multi-bay 2D rigid building frame.

    Each structural column and horizontal floor girder is subdivided into
    `n_elem_per_member` finite elements so local member bending inertia is resolved
    accurately.

    Parameters
    ----------
    n_stories : int
        Number of vertical stories (>= 1).
    n_bays : int
        Number of horizontal bays (>= 1). Number of columns = n_bays + 1.
    story_height : float
        Height of each story [m].
    bay_width : float
        Width of each bay [m].
    E, A, I, rho : float
        Material and section properties.
    n_elem_per_member : int, optional
        Number of FE subdivisions along each column and each girder (default 3).
    y_origin : float, optional
        Base elevation y-coordinate [m] (useful when stacking an upper-story
        substructure on top of a lower-story substructure).
    clamp_base : bool, optional
        If True, clamps all base column joints (u_x = u_y = theta_z = 0).
        If False, the frame is free-floating (3 rigid-body modes in 2D).
    include_base_girders : bool, optional
        If True, includes horizontal girders along the bottom elevation (level 0).
        Keep False when stacking an upper substructure onto a lower substructure
        whose top level already contains that floor's girder!
    beam_theory : {"euler_bernoulli", "timoshenko"}, optional
        Bending theory for frame members (default "euler_bernoulli").
    G : float | None, optional
        Shear modulus [Pa] (required if `beam_theory == "timoshenko"`).
    kappa : float, optional
        Shear correction factor (default 5/6).

    Returns
    -------
    model : Frame2DModel
        Assembled 2D frame model.
    floor_joint_nodes : dict[int, list[int]]
        Mapping `level -> [col_0_node, col_1_node, ..., col_{n_bays}_node]` for
        `level` in `{0, 1, ..., n_stories}`, making it trivial to identify the
        exact interface joint nodes between stacked substructures!
    """
    if n_stories < 1 or n_bays < 1 or n_elem_per_member < 1:
        raise ValueError("n_stories, n_bays, and n_elem_per_member must be >= 1.")

    nodes: list[tuple[float, float]] = []
    elements: list[tuple[int, int]] = []
    floor_joint_nodes: dict[int, list[int]] = {}

    def add_node(x: float, y: float) -> int:
        nodes.append((x, y))
        return len(nodes) - 1

    def add_subdivided_member(n_start: int, n_end: int) -> None:
        x1, y1 = nodes[n_start]
        x2, y2 = nodes[n_end]
        prev = n_start
        for k in range(1, n_elem_per_member):
            frac = k / n_elem_per_member
            curr = add_node(x1 + frac * (x2 - x1), y1 + frac * (y2 - y1))
            elements.append((prev, curr))
            prev = curr
        elements.append((prev, n_end))

    # Create primary structural joints at every (level, column) intersection
    for level in range(n_stories + 1):
        y = y_origin + level * story_height
        row_nodes: list[int] = []
        for col in range(n_bays + 1):
            row_nodes.append(add_node(col * bay_width, y))
        floor_joint_nodes[level] = row_nodes

    # Add columns connecting level -> level + 1
    for level in range(n_stories):
        for col in range(n_bays + 1):
            add_subdivided_member(
                floor_joint_nodes[level][col],
                floor_joint_nodes[level + 1][col],
            )

    # Add horizontal floor girders
    start_girder_level = 0 if include_base_girders else 1
    for level in range(start_girder_level, n_stories + 1):
        for bay in range(n_bays):
            add_subdivided_member(
                floor_joint_nodes[level][bay],
                floor_joint_nodes[level][bay + 1],
            )

    fixed_dofs: list[int] | None = None
    if clamp_base:
        fixed_dofs = []
        for nid in floor_joint_nodes[0]:
            fixed_dofs.extend([3 * nid, 3 * nid + 1, 3 * nid + 2])

    model = assemble_frame_2d(
        nodes=nodes,
        elements=elements,
        E=E,
        A=A,
        I=I,
        rho=rho,
        fixed_dofs=fixed_dofs,
        beam_theory=beam_theory,
        G=G,
        kappa=kappa,
    )
    return model, floor_joint_nodes
