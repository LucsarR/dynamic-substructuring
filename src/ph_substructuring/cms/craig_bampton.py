"""Classical Fixed-Interface Craig-Bampton (CB) Component Mode Synthesis.

Implements the primal dynamic substructuring method (Craig & Bampton, 1968):
    1. Partitioning substructure DOFs into internal (i) and boundary (b) sets.
    2. Computing fixed-interface normal modes Phi_n (with u_b = 0).
    3. Computing static constraint modes Psi_c = -K_ii^{-1} K_ib.
    4. Forming the Craig-Bampton transformation matrix T_CB:
           [ u_i ]   [ Phi_n   Psi_c ] [ q_n ]
           [ u_b ] = [   0       I   ] [ u_b ]
    5. Projecting substructure matrices: M_CB = T_CB^T M_part T_CB, K_CB = T_CB^T K_part T_CB.
    6. Primal assembly of multiple CB substructures enforcing u_b^{(1)} = u_b^{(2)}.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import linalg


@dataclass(frozen=True)
class PartitionedMatrices:
    """Substructure mass and stiffness matrices partitioned into internal (i) and boundary (b) DOFs.

    Matrices are arranged in the standard 2x2 block structure:
        [ A_ii   A_ib ]
        [ A_bi   A_bb ]
    """

    internal_dofs: NDArray[np.intp]
    boundary_dofs: NDArray[np.intp]
    M_ii: NDArray[np.float64]
    M_ib: NDArray[np.float64]
    M_bi: NDArray[np.float64]
    M_bb: NDArray[np.float64]
    K_ii: NDArray[np.float64]
    K_ib: NDArray[np.float64]
    K_bi: NDArray[np.float64]
    K_bb: NDArray[np.float64]

    @property
    def n_internal(self) -> int:
        """Number of internal degrees of freedom (n_i)."""
        return int(self.internal_dofs.size)

    @property
    def n_boundary(self) -> int:
        """Number of boundary degrees of freedom (n_b)."""
        return int(self.boundary_dofs.size)

    @property
    def M_partitioned(self) -> NDArray[np.float64]:
        """Full mass matrix reordered as [u_i; u_b]."""
        return np.block([[self.M_ii, self.M_ib], [self.M_bi, self.M_bb]])

    @property
    def K_partitioned(self) -> NDArray[np.float64]:
        """Full stiffness matrix reordered as [u_i; u_b]."""
        return np.block([[self.K_ii, self.K_ib], [self.K_bi, self.K_bb]])


@dataclass(frozen=True)
class CraigBamptonSubstructure:
    """Reduced Craig-Bampton representation of a single substructure.

    The reduced coordinates are ordered as q_CB = [q_n^T, u_b^T]^T, where:
        - q_n : generalized modal coordinates for the retained fixed-interface modes (size n_m)
        - u_b : physical boundary degrees of freedom (size n_b)
    """

    partitioned: PartitionedMatrices
    Phi_n: NDArray[np.float64]
    omega_n: NDArray[np.float64]
    Psi_c: NDArray[np.float64]
    T_cb: NDArray[np.float64]
    M_cb: NDArray[np.float64]
    K_cb: NDArray[np.float64]

    @property
    def n_modes(self) -> int:
        """Number of retained fixed-interface normal modes (n_m)."""
        return int(self.Phi_n.shape[1])

    @property
    def n_boundary(self) -> int:
        """Number of physical boundary DOFs (n_b)."""
        return self.partitioned.n_boundary

    @property
    def n_reduced(self) -> int:
        """Total number of reduced DOFs (n_m + n_b)."""
        return self.n_modes + self.n_boundary


def partition_substructure_matrices(
    M: NDArray[np.float64],
    K: NDArray[np.float64],
    boundary_dofs: list[int] | NDArray[np.intp],
) -> PartitionedMatrices:
    """Partition substructure mass and stiffness matrices into internal (i) and boundary (b) blocks.

    Parameters
    ----------
    M : NDArray[np.float64]
        Substructure mass matrix of shape (n_dof, n_dof).
    K : NDArray[np.float64]
        Substructure stiffness matrix of shape (n_dof, n_dof).
    boundary_dofs : list[int] | NDArray[np.intp]
        1D sequence of boundary DOF indices in {0, ..., n_dof - 1}.
        All remaining DOFs are automatically classified as internal DOFs (i).

    Returns
    -------
    PartitionedMatrices
        Dataclass holding the internal/boundary index arrays and the 8 block submatrices.
    """
    if M.shape != K.shape or M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("M and K must be square 2D matrices of identical dimensions.")

    n_dof = M.shape[0]
    b_dofs = np.asarray(boundary_dofs, dtype=np.intp)

    if b_dofs.ndim != 1 or b_dofs.size == 0:
        raise ValueError("boundary_dofs must be a non-empty 1D sequence of indices.")
    if np.any(b_dofs < 0) or np.any(b_dofs >= n_dof):
        raise ValueError(f"boundary_dofs indices must be in [0, {n_dof - 1}].")
    if np.unique(b_dofs).size != b_dofs.size:
        raise ValueError("boundary_dofs must not contain duplicate indices.")

    all_dofs = np.arange(n_dof, dtype=np.intp)
    # Preserve order of internal DOFs as all DOFs not in boundary_dofs
    i_mask = ~np.isin(all_dofs, b_dofs)
    i_dofs = all_dofs[i_mask]

    if i_dofs.size == 0:
        raise ValueError("Substructure must have at least one internal DOF.")

    ii = np.ix_(i_dofs, i_dofs)
    ib = np.ix_(i_dofs, b_dofs)
    bi = np.ix_(b_dofs, i_dofs)
    bb = np.ix_(b_dofs, b_dofs)

    return PartitionedMatrices(
        internal_dofs=i_dofs,
        boundary_dofs=b_dofs,
        M_ii=M[ii],
        M_ib=M[ib],
        M_bi=M[bi],
        M_bb=M[bb],
        K_ii=K[ii],
        K_ib=K[ib],
        K_bi=K[bi],
        K_bb=K[bb],
    )


def compute_craig_bampton_reduction(
    M: NDArray[np.float64],
    K: NDArray[np.float64],
    boundary_dofs: list[int] | NDArray[np.intp],
    n_modes: int,
) -> CraigBamptonSubstructure:
    """Compute the fixed-interface Craig-Bampton reduction for a substructure.

    Constructs the Craig-Bampton coordinate transformation (Craig & Bampton, 1968):
        [ u_i ]    [ Phi_n   Psi_c ] [ q_n ]
        [ u_b ] ≈  [   0       I   ] [ u_b ]

    where:
        1. Fixed-interface normal modes `Phi_n` satisfy the generalized eigenvalue problem
           with boundary DOFs clamped (u_b = 0):
               (K_ii - omega_k^2 M_ii) phi_k = 0,   Phi_n^T M_ii Phi_n = I_{n_m},
                                                    Phi_n^T K_ii Phi_n = diag(omega_n^2)
        2. Static constraint modes `Psi_c` represent the static internal displacement
           induced by applying unit displacements to each boundary DOF while holding
           other boundary DOFs fixed and internal forces zero (K_ii u_i + K_ib u_b = 0):
               Psi_c = -K_ii^{-1} K_ib

    Parameters
    ----------
    M : NDArray[np.float64]
        Full substructure mass matrix of shape (n_dof, n_dof).
    K : NDArray[np.float64]
        Full substructure stiffness matrix of shape (n_dof, n_dof).
    boundary_dofs : list[int] | NDArray[np.intp]
        Indices of the boundary DOFs (b).
    n_modes : int
        Number of lowest-frequency fixed-interface normal modes to retain
        (0 <= n_modes <= n_internal). Setting n_modes = 0 performs pure Guyan
        (static) condensation.

    Returns
    -------
    CraigBamptonSubstructure
        Container with the partitioned blocks, modal basis `Phi_n`, static constraint
        modes `Psi_c`, transformation matrix `T_cb`, and reduced matrices `M_cb`, `K_cb`.
    """
    part = partition_substructure_matrices(M, K, boundary_dofs)
    n_i = part.n_internal
    n_b = part.n_boundary

    if n_modes < 0 or n_modes > n_i:
        raise ValueError(f"n_modes must satisfy 0 <= n_modes <= n_internal ({n_i}), got {n_modes}.")

    # 1. Compute Static Constraint Modes: K_ii * Psi_c = -K_ib  =>  Psi_c = -K_ii^{-1} K_ib
    Psi_c: NDArray[np.float64] = -linalg.solve(part.K_ii, part.K_ib, assume_a="pos")

    # 2. Compute Fixed-Interface Normal Modes (u_b = 0): K_ii * phi = lambda * M_ii * phi
    if n_modes > 0:
        eigvals, eigvecs = linalg.eigh(
            part.K_ii,
            part.M_ii,
            subset_by_index=(0, n_modes - 1),
        )
        # Clamp tiny numerical negative eigenvalues if any, and compute natural frequencies
        eigvals = np.maximum(eigvals, 0.0)
        omega_n = np.sqrt(eigvals)
        Phi_n = np.asarray(eigvecs, dtype=np.float64)

        # Note: scipy.linalg.eigh normalizes eigenvectors such that Phi_n^T M_ii Phi_n = I
    else:
        omega_n = np.empty((0,), dtype=np.float64)
        Phi_n = np.zeros((n_i, 0), dtype=np.float64)

    # 3. Assemble the Craig-Bampton Reduction Basis T_cb
    #    [ u_i ]   [ Phi_n   Psi_c ] [ q_n ]
    #    [ u_b ] = [   0       I   ] [ u_b ]
    zeros_bi = np.zeros((n_b, n_modes), dtype=np.float64)
    I_bb = np.eye(n_b, dtype=np.float64)

    T_cb = np.block(
        [
            [Phi_n, Psi_c],
            [zeros_bi, I_bb],
        ]
    )

    # 4. Galerkin Projection of Partitioned Substructure Matrices
    M_part = part.M_partitioned
    K_part = part.K_partitioned

    M_cb = T_cb.T @ M_part @ T_cb
    K_cb = T_cb.T @ K_part @ T_cb

    # Symmetrize to remove floating-point round-off asymmetry
    M_cb = 0.5 * (M_cb + M_cb.T)
    K_cb = 0.5 * (K_cb + K_cb.T)

    return CraigBamptonSubstructure(
        partitioned=part,
        Phi_n=Phi_n,
        omega_n=omega_n,
        Psi_c=Psi_c,
        T_cb=T_cb,
        M_cb=M_cb,
        K_cb=K_cb,
    )


def assemble_coupled_craig_bampton(
    substructures: list[CraigBamptonSubstructure],
    interface_dof_maps: list[list[int] | NDArray[np.intp]],
    n_global_boundary_dofs: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Assemble multiple Craig-Bampton substructures via primal compatibility (u_b^{(s)} = L_b^{(s)} u_g).

    In the assembled global reduced system, the global coordinate vector is ordered as:
        q_global = [ q_n^{(1)}, q_n^{(2)}, ..., q_n^{(S)}, u_b^{global} ]^T

    Each substructure's modal coordinates `q_n^{(s)}` remain uncoupled in stiffness and
    independent, while physical boundary coordinates `u_b^{(s)}` are coupled directly by
    enforcing kinematic displacement continuity (u_b^{(1)} = u_b^{(2)} at shared interfaces).

    Parameters
    ----------
    substructures : list[CraigBamptonSubstructure]
        List of S reduced Craig-Bampton substructures.
    interface_dof_maps : list[list[int] | NDArray[np.intp]]
        List of S index arrays. For substructure s, `interface_dof_maps[s]` has length
        `substructures[s].n_boundary` and specifies the global boundary DOF index
        in `{0, ..., n_global_boundary_dofs - 1}` corresponding to each local boundary DOF.
    n_global_boundary_dofs : int | None, optional
        Total number of unique global interface/boundary DOFs. If None, inferred as
        `max(max(m) for m in interface_dof_maps) + 1`.

    Returns
    -------
    M_global : NDArray[np.float64]
        Coupled global Craig-Bampton mass matrix.
    K_global : NDArray[np.float64]
        Coupled global Craig-Bampton stiffness matrix.
    """
    if len(substructures) == 0:
        raise ValueError("At least one substructure must be provided.")
    if len(substructures) != len(interface_dof_maps):
        raise ValueError("Length of substructures and interface_dof_maps must match.")

    maps = [np.asarray(m, dtype=np.intp) for m in interface_dof_maps]
    for s, (sub, m) in enumerate(zip(substructures, maps, strict=True)):
        if m.shape != (sub.n_boundary,):
            raise ValueError(
                f"Substructure {s} has {sub.n_boundary} boundary DOFs, "
                f"but interface_dof_maps[{s}] has shape {m.shape}."
            )

    if n_global_boundary_dofs is None:
        n_global_boundary_dofs = int(max(np.max(m) for m in maps)) + 1

    modal_counts = [sub.n_modes for sub in substructures]
    total_modal_dofs = sum(modal_counts)
    n_total = total_modal_dofs + n_global_boundary_dofs

    M_global = np.zeros((n_total, n_total), dtype=np.float64)
    K_global = np.zeros((n_total, n_total), dtype=np.float64)

    modal_offset = 0
    for sub, b_map in zip(substructures, maps, strict=True):
        n_m = sub.n_modes
        # Global indices for this substructure's [q_n^{(s)}, u_b^{(s)}]
        modal_idx = np.arange(modal_offset, modal_offset + n_m, dtype=np.intp)
        bound_idx = total_modal_dofs + b_map
        global_idx = np.concatenate([modal_idx, bound_idx])

        grid = np.ix_(global_idx, global_idx)
        M_global[grid] += sub.M_cb
        K_global[grid] += sub.K_cb

        modal_offset += n_m

    return M_global, K_global
