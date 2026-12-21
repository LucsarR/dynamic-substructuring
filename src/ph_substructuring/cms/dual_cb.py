"""Dual Craig-Bampton (DCB) Component Mode Synthesis (Rixen, 2004).

Implements the free-interface dual dynamic substructuring method
(D. J. Rixen, "A dual Craig-Bampton method for dynamic substructuring", JCAM 2004):

    1. Free-interface modal analysis of each floating or constrained substructure s:
           (K^(s) - omega_k^2 M^(s)) phi_k = 0
       separating rigid-body modes R^(s) (omega = 0) and kept elastic modes Phi_f^(s).
    2. Computation of the inertia-relief residual flexibility matrix G_res^(s)
       capturing the static flexibility of all omitted high-frequency modes:
           G_res^(s) = P^(s)T K^(s)+ P^(s) - Phi_f^(s) Omega_f^(s)-2 Phi_f^(s)T
       where P^(s) = I - M^(s) R^(s) R^(s)T projects orthogonal to rigid-body motion.
    3. Representation of substructure displacements via kept free-interface modes
       and residual attachment modes driven by interface forces (-B^(s)T lambda):
           u^(s) = [R^(s), Phi_f^(s)] q^(s) - G_res^(s) B^(s)T lambda
    4. Dual assembly using signed boolean localization matrices B^(s) enforcing
       weak boundary compatibility sum_s B^(s) u^(s) = 0:
           M_DCB = [[ I,     0     ],      K_DCB = [[ Lambda,  Theta^T B^T ],
                    [ 0,   M_res   ]]               [ B Theta,   -F_res    ]]
       where F_res = sum_s B^(s) G_res^(s) B^(s)T and
             M_res = sum_s B^(s) G_res^(s) M^(s) G_res^(s) B^(s)T.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import linalg


@dataclass(frozen=True)
class DualCraigBamptonSubstructure:
    """Reduced Dual Craig-Bampton representation of a single substructure.

    Stores the free-interface rigid-body modes R, kept elastic free-interface
    normal modes Phi_f, and the residual flexibility matrix G_res capturing the
    local flexibility of omitted high-frequency modes.
    """

    M: NDArray[np.float64]
    K: NDArray[np.float64]
    R: NDArray[np.float64]
    Phi_f: NDArray[np.float64]
    omega_f: NDArray[np.float64]
    G_res: NDArray[np.float64]

    @property
    def n_dof(self) -> int:
        """Number of physical DOFs in the unreduced substructure."""
        return int(self.M.shape[0])

    @property
    def n_rigid(self) -> int:
        """Number of rigid-body modes (zero-frequency modes)."""
        return int(self.R.shape[1])

    @property
    def n_elastic_modes(self) -> int:
        """Number of retained elastic free-interface normal modes."""
        return int(self.Phi_f.shape[1])

    @property
    def n_kept_modes(self) -> int:
        """Total number of kept free-interface modal coordinates (n_rigid + n_elastic_modes)."""
        return self.n_rigid + self.n_elastic_modes

    @property
    def Theta(self) -> NDArray[np.float64]:
        """Combined free-interface modal basis [R, Phi_f] of shape (n_dof, n_kept_modes)."""
        return np.hstack([self.R, self.Phi_f])

    @property
    def Lambda(self) -> NDArray[np.float64]:
        """Diagonal modal stiffness matrix diag(0_{n_rigid}, omega_f^2)."""
        diag_vals = np.concatenate([np.zeros(self.n_rigid, dtype=np.float64), self.omega_f**2])
        return np.diag(diag_vals)

    def residual_attachment_modes(self, B_s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute the residual attachment modes Psi_res = -G_res @ B_s^T.

        Each column represents the static residual deformation of the omitted
        high-frequency modes under a unit Lagrange multiplier interface force.
        """
        return -self.G_res @ B_s.T


@dataclass(frozen=True)
class DualCraigBamptonAssembly:
    """Globally coupled Dual Craig-Bampton system using Lagrange multipliers.

    State vector is ordered as [q^(1), ..., q^(S), lambda]^T, where q^(s) are
    the free-interface modal coordinates of substructure s and lambda are the
    interface force Lagrange multipliers.
    """

    substructures: tuple[DualCraigBamptonSubstructure, ...]
    B_matrices: tuple[NDArray[np.float64], ...]
    modal_slices: tuple[slice, ...]
    M_dcb: NDArray[np.float64]
    K_dcb: NDArray[np.float64]
    Lambda: NDArray[np.float64]
    B_theta: NDArray[np.float64]
    F_res: NDArray[np.float64]
    M_res: NDArray[np.float64]
    include_residual_mass: bool

    @property
    def n_modal_dofs(self) -> int:
        """Total number of kept modal coordinates across all substructures (n_q)."""
        return int(self.Lambda.shape[0])

    @property
    def n_multipliers(self) -> int:
        """Number of interface Lagrange multipliers (n_lambda)."""
        return int(self.F_res.shape[0])

    @property
    def n_total_dofs(self) -> int:
        """Total dimension of the coupled DCB saddle-point system (n_q + n_lambda)."""
        return self.n_modal_dofs + self.n_multipliers


@dataclass(frozen=True)
class DualCraigBamptonModalResult:
    """Modal analysis result for a coupled Dual Craig-Bampton assembly.

    Attributes
    ----------
    omega : NDArray[np.float64]
        Physical natural circular frequencies [rad/s] in ascending order.
    q_modes : NDArray[np.float64]
        Kept free-interface modal coordinate vectors for each physical mode,
        shape (n_modal_dofs, n_modes).
    lambda_modes : NDArray[np.float64]
        Interface force Lagrange multiplier vectors for each physical mode,
        shape (n_multipliers, n_modes).
    spurious_eigenvalues : NDArray[np.float64]
        Negative eigenvalues (mu = omega^2 < 0) introduced by the indefinite
        saddle-point formulation when residual mass M_res is retained (Rixen, 2004).
        In first-order state-space form, these correspond to unstable right-half-plane
        poles (+sqrt(|mu|)), demonstrating lack of guaranteed passivity in DCB.
    """

    omega: NDArray[np.float64]
    q_modes: NDArray[np.float64]
    lambda_modes: NDArray[np.float64]
    spurious_eigenvalues: NDArray[np.float64]


def compute_dual_craig_bampton_substructure(
    M: NDArray[np.float64],
    K: NDArray[np.float64],
    n_modes: int,
    rigid_body_tol: float = 1e-10,
    n_rigid_modes: int | None = None,
) -> DualCraigBamptonSubstructure:
    """Compute the free-interface Dual Craig-Bampton reduction for one substructure.

    Unlike primal Craig-Bampton, the interface DOFs are left completely FREE
    during the substructure eigenproblem. Floating substructures (with singular K)
    are handled cleanly via exact inertia-relief projection P = I - M R R^T.

    Parameters
    ----------
    M : NDArray[np.float64]
        Substructure mass matrix of shape (n_dof, n_dof), symmetric positive-definite.
    K : NDArray[np.float64]
        Substructure stiffness matrix of shape (n_dof, n_dof), symmetric positive
        semi-definite (may be singular if the substructure is floating).
    n_modes : int
        Number of lowest-frequency *elastic* free-interface normal modes to retain
        (0 <= n_modes <= n_dof - n_rigid). All rigid-body modes are automatically
        retained in addition to these `n_modes` elastic modes.
    rigid_body_tol : float, optional
        Relative eigenvalue threshold to classify rigid-body modes when
        `n_rigid_modes` is None: eigenvalues with eigval <= rigid_body_tol * max_eig
        are treated as rigid-body modes (default 1e-10).
    n_rigid_modes : int | None, optional
        Explicit number of rigid-body modes if known a priori (e.g., 2 for a
        floating 1D Euler-Bernoulli beam, 1 for a floating 1D bar, 0 if clamped).
        If None, automatically detected using `rigid_body_tol`.

    Returns
    -------
    DualCraigBamptonSubstructure
        Container with rigid-body modes R, elastic modes Phi_f, frequencies omega_f,
        and the residual flexibility matrix G_res.
    """
    if M.shape != K.shape or M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("M and K must be square 2D matrices of identical dimensions.")

    n_dof = M.shape[0]
    if n_modes < 0:
        raise ValueError(f"n_modes must be non-negative, got {n_modes}.")

    # Symmetrize inputs against tiny round-off
    M_sym = 0.5 * (M + M.T)
    K_sym = 0.5 * (K + K.T)

    # 1. Solve the free-interface generalized eigenproblem: K phi = lambda M phi
    eigvals, eigvecs = linalg.eigh(K_sym, M_sym)
    eigvecs = np.asarray(eigvecs, dtype=np.float64)

    max_eig = float(np.max(np.abs(eigvals))) if n_dof > 0 else 1.0
    if max_eig == 0.0:
        max_eig = 1.0

    # 2. Separate rigid-body modes R and elastic modes
    if n_rigid_modes is not None:
        if n_rigid_modes < 0 or n_rigid_modes > n_dof:
            raise ValueError(f"n_rigid_modes must be in [0, {n_dof}], got {n_rigid_modes}.")
        n_r = n_rigid_modes
    else:
        n_r = int(np.sum(eigvals <= rigid_body_tol * max_eig))

    n_elastic_total = n_dof - n_r
    if n_modes > n_elastic_total:
        raise ValueError(
            f"Requested n_modes={n_modes} elastic modes, but substructure only has "
            f"{n_elastic_total} elastic modes (n_dof={n_dof}, n_rigid={n_r})."
        )

    R = eigvecs[:, :n_r]
    Phi_f = eigvecs[:, n_r : n_r + n_modes]
    eigvals_elastic_kept = np.maximum(eigvals[n_r : n_r + n_modes], 0.0)
    omega_f = np.sqrt(eigvals_elastic_kept)

    # 3. Compute the inertia-relief total elastic flexibility matrix G_tot
    #    and subtract the kept elastic modes to obtain G_res.
    if n_modes == n_elastic_total:
        # All elastic modes are retained -> residual flexibility is identically zero
        G_res = np.zeros((n_dof, n_dof), dtype=np.float64)
    else:
        if n_r == 0:
            # Constrained substructure: K is symmetric positive-definite
            G_tot = linalg.solve(K_sym, np.eye(n_dof, dtype=np.float64), assume_a="pos")
        else:
            # Floating substructure: shift rigid-body modes via exact spectral shift
            # K_reg = K + alpha * (M R) (M R)^T  =>  P^T K_reg^{-1} P = G_tot
            first_elastic_eig = float(eigvals[n_r])
            alpha = first_elastic_eig if first_elastic_eig > 0.0 else 1.0
            MR = M_sym @ R
            K_reg = K_sym + alpha * (MR @ MR.T)
            K_reg = 0.5 * (K_reg + K_reg.T)
            K_reg_inv = linalg.solve(K_reg, np.eye(n_dof, dtype=np.float64), assume_a="pos")
            # Inertia-relief projector P = I - M R R^T (eliminates rigid-body component)
            P = np.eye(n_dof, dtype=np.float64) - MR @ R.T
            G_tot = P.T @ K_reg_inv @ P

        # Subtract flexibility already represented by the kept elastic modes Phi_f
        if n_modes > 0:
            inv_omega_sq = 1.0 / eigvals_elastic_kept
            G_kept = (Phi_f * inv_omega_sq) @ Phi_f.T
            G_res = G_tot - G_kept
        else:
            G_res = G_tot

        # Enforce exact M-orthogonality to all kept modes (removes floating-point drift)
        Theta = np.hstack([R, Phi_f])
        if Theta.shape[1] > 0:
            P_kept = np.eye(n_dof, dtype=np.float64) - (M_sym @ Theta) @ Theta.T
            G_res = P_kept.T @ G_res @ P_kept

        G_res = 0.5 * (G_res + G_res.T)

    return DualCraigBamptonSubstructure(
        M=M_sym,
        K=K_sym,
        R=R,
        Phi_f=Phi_f,
        omega_f=omega_f,
        G_res=G_res,
    )


def build_signed_boolean_matrices(
    substructure_n_dofs: list[int],
    interface_pairs: list[tuple[int, int, int, int]],
) -> list[NDArray[np.float64]]:
    """Construct signed boolean localization matrices B^(s) enforcing sum_s B^(s) u^(s) = 0.

    Each tuple `(sub_a, dof_a, sub_b, dof_b)` defines one scalar compatibility equation:
        u^(sub_a)[dof_a] - u^(sub_b)[dof_b] = 0

    Parameters
    ----------
    substructure_n_dofs : list[int]
        Number of physical DOFs in each substructure s = 0, ..., S - 1.
    interface_pairs : list[tuple[int, int, int, int]]
        List of pairwise DOF compatibility constraints `(sub_a, dof_a, sub_b, dof_b)`.

    Returns
    -------
    list[NDArray[np.float64]]
        List of S matrices B^(s), each of shape (n_constraints, substructure_n_dofs[s]).
    """
    n_subs = len(substructure_n_dofs)
    n_constraints = len(interface_pairs)
    if n_constraints == 0:
        raise ValueError("interface_pairs must contain at least one compatibility constraint.")

    B_list = [np.zeros((n_constraints, n_dof), dtype=np.float64) for n_dof in substructure_n_dofs]

    for row, (sub_a, dof_a, sub_b, dof_b) in enumerate(interface_pairs):
        if not (0 <= sub_a < n_subs and 0 <= sub_b < n_subs):
            raise ValueError(
                f"Substructure index out of range in pair {(sub_a, dof_a, sub_b, dof_b)}."
            )
        if sub_a == sub_b and dof_a == dof_b:
            raise ValueError("Cannot constrain a DOF to itself.")
        if not (0 <= dof_a < substructure_n_dofs[sub_a]):
            raise ValueError(f"DOF {dof_a} out of bounds for substructure {sub_a}.")
        if not (0 <= dof_b < substructure_n_dofs[sub_b]):
            raise ValueError(f"DOF {dof_b} out of bounds for substructure {sub_b}.")

        B_list[sub_a][row, dof_a] += 1.0
        B_list[sub_b][row, dof_b] -= 1.0

    return B_list


def assemble_coupled_dual_craig_bampton(
    substructures: list[DualCraigBamptonSubstructure],
    B_matrices: list[NDArray[np.float64]],
    include_residual_mass: bool = True,
) -> DualCraigBamptonAssembly:
    """Assemble multiple Dual Craig-Bampton substructures via Lagrange multipliers.

    Constructs the saddle-point reduced global system (Rixen, 2004):
        M_DCB = [[ I,     0     ],        K_DCB = [[ Lambda,  Theta^T B^T ],
                 [ 0,   M_res   ]]                 [ B Theta,   -F_res    ]]

    where:
        - Lambda  = blkdiag(Lambda^(1), ..., Lambda^(S))
        - B_theta = [B^(1) Theta^(1), ..., B^(S) Theta^(S)]
        - F_res   = sum_s B^(s) G_res^(s) B^(s)T  (interface residual flexibility)
        - M_res   = sum_s B^(s) G_res^(s) M^(s) G_res^(s) B^(s)T  (interface residual mass)

    Parameters
    ----------
    substructures : list[DualCraigBamptonSubstructure]
        List of S reduced Dual Craig-Bampton substructures.
    B_matrices : list[NDArray[np.float64]]
        List of S signed boolean localization matrices B^(s), each of shape
        (n_lambda, substructures[s].n_dof), enforcing sum_s B^(s) u^(s) = 0.
    include_residual_mass : bool, optional
        If True (default, Rixen 2004), retains the residual inertia matrix M_res
        in M_DCB. This significantly boosts eigenvalue accuracy on physical modes
        but introduces n_lambda spurious negative eigenvalues.
        If False (MacNeal / static-residual variant), sets the residual mass block
        to zero (eliminating spurious modes at a slight cost in accuracy).

    Returns
    -------
    DualCraigBamptonAssembly
        Assembled global DCB system matrices and metadata.
    """
    if len(substructures) == 0:
        raise ValueError("At least one substructure must be provided.")
    if len(substructures) != len(B_matrices):
        raise ValueError("Length of substructures and B_matrices must match.")

    n_lambda = B_matrices[0].shape[0]
    for s, (sub, B_s) in enumerate(zip(substructures, B_matrices, strict=True)):
        if B_s.ndim != 2 or B_s.shape != (n_lambda, sub.n_dof):
            raise ValueError(
                f"B_matrices[{s}] must have shape ({n_lambda}, {sub.n_dof}), got {B_s.shape}."
            )

    # Assemble block-diagonal Lambda and horizontal block B_theta
    Lambda_blocks: list[NDArray[np.float64]] = []
    B_theta_blocks: list[NDArray[np.float64]] = []
    modal_slices: list[slice] = []

    offset = 0
    F_res = np.zeros((n_lambda, n_lambda), dtype=np.float64)
    M_res = np.zeros((n_lambda, n_lambda), dtype=np.float64)

    for sub, B_s in zip(substructures, B_matrices, strict=True):
        n_q_s = sub.n_kept_modes
        modal_slices.append(slice(offset, offset + n_q_s))
        offset += n_q_s

        Lambda_blocks.append(sub.Lambda)
        B_theta_blocks.append(B_s @ sub.Theta)

        # Accumulate interface residual flexibility and residual mass
        BG = B_s @ sub.G_res
        F_res += BG @ B_s.T
        if include_residual_mass:
            M_res += BG @ sub.M @ BG.T

    F_res = 0.5 * (F_res + F_res.T)
    M_res = 0.5 * (M_res + M_res.T)

    Lambda_global = linalg.block_diag(*Lambda_blocks) if offset > 0 else np.zeros((0, 0))
    B_theta = np.hstack(B_theta_blocks) if offset > 0 else np.zeros((n_lambda, 0), dtype=np.float64)

    n_q = offset
    I_q = np.eye(n_q, dtype=np.float64)
    zeros_ql = np.zeros((n_q, n_lambda), dtype=np.float64)
    zeros_lq = np.zeros((n_lambda, n_q), dtype=np.float64)

    M_dcb = np.block(
        [
            [I_q, zeros_ql],
            [zeros_lq, M_res if include_residual_mass else np.zeros((n_lambda, n_lambda))],
        ]
    )
    K_dcb = np.block(
        [
            [Lambda_global, B_theta.T],
            [B_theta, -F_res],
        ]
    )

    M_dcb = 0.5 * (M_dcb + M_dcb.T)
    K_dcb = 0.5 * (K_dcb + K_dcb.T)

    return DualCraigBamptonAssembly(
        substructures=tuple(substructures),
        B_matrices=tuple(B_matrices),
        modal_slices=tuple(modal_slices),
        M_dcb=M_dcb,
        K_dcb=K_dcb,
        Lambda=Lambda_global,
        B_theta=B_theta,
        F_res=F_res,
        M_res=M_res,
        include_residual_mass=include_residual_mass,
    )


def solve_dual_craig_bampton_modes(
    assembly: DualCraigBamptonAssembly,
    n_modes: int | None = None,
    spurious_tol: float = 1e-7,
) -> DualCraigBamptonModalResult:
    """Solve the coupled Dual Craig-Bampton generalized eigenvalue problem.

    Handles three numerical regimes seamlessly:
      1. Standard Rixen DCB (`include_residual_mass=True` and M_res > 0):
         Solves K_dcb v = mu M_dcb v directly with `scipy.linalg.eigh`. Separates
         the n_lambda spurious negative eigenvalues (mu < 0) from the physical
         eigenvalues (mu >= 0).
      2. Static-residual DCB / MacNeal (`include_residual_mass=False` and F_res > 0):
         Eliminates lambda = F_res^{-1} B_theta q via Schur complement and solves
         the symmetric positive semi-definite modal problem
             (Lambda + B_theta^T F_res^{-1} B_theta) q = omega^2 q.
      3. Full-retention exact limit (F_res == 0, M_res == 0):
         Enforces the exact algebraic constraint B_theta q = 0 via SVD nullspace
         projection, matching the unreduced monolithic FE model to machine precision.

    Parameters
    ----------
    assembly : DualCraigBamptonAssembly
        Coupled Dual Craig-Bampton system returned by `assemble_coupled_dual_craig_bampton`.
    n_modes : int | None, optional
        Number of lowest physical modes to return. If None, returns all physical modes.
    spurious_tol : float, optional
        Threshold relative to max positive eigenvalue below which negative eigenvalues
        are classified as spurious (default 1e-7).

    Returns
    -------
    DualCraigBamptonModalResult
        Physical natural frequencies, modal vectors q, multiplier vectors lambda,
        and any spurious negative eigenvalues.
    """
    n_q = assembly.n_modal_dofs

    f_scale = float(np.linalg.norm(assembly.F_res, ord="fro"))
    m_scale = float(np.linalg.norm(assembly.M_res, ord="fro"))

    # Regime 3: Full-retention exact limit (no residual flexibility at interface)
    if f_scale < 1e-24 and m_scale < 1e-24:
        # Exact constrained problem: Lambda q + B_theta^T lambda = omega^2 q,  B_theta q = 0
        Z = linalg.null_space(assembly.B_theta)
        if Z.shape[1] == 0:
            raise ValueError("Interface constraints lock all modal DOFs (nullspace is empty).")
        K_proj = Z.T @ assembly.Lambda @ Z
        K_proj = 0.5 * (K_proj + K_proj.T)
        eigvals, y_vecs = linalg.eigh(K_proj)
        eigvals = np.maximum(eigvals, 0.0)
        q_phys = Z @ y_vecs
        # Recover Lagrange multipliers from B_theta^T lambda = (omega^2 I - Lambda) q
        rhs = q_phys * eigvals - assembly.Lambda @ q_phys
        lambda_phys, *_ = linalg.lstsq(assembly.B_theta.T, rhs)
        spurious = np.empty((0,), dtype=np.float64)

    # Regime 2: Static-residual DCB (MacNeal / Rubin without residual mass)
    elif not assembly.include_residual_mass:
        # Solve F_res X = B_theta  =>  lambda = F_res^{-1} B_theta q
        X = linalg.solve(assembly.F_res, assembly.B_theta, assume_a="pos")
        K_eff = assembly.Lambda + assembly.B_theta.T @ X
        K_eff = 0.5 * (K_eff + K_eff.T)
        eigvals, q_phys = linalg.eigh(K_eff)
        eigvals = np.maximum(eigvals, 0.0)
        lambda_phys = X @ q_phys
        spurious = np.empty((0,), dtype=np.float64)

    # Regime 1: Full Rixen (2004) DCB with residual mass M_res
    else:
        m_eigs = linalg.eigvalsh(assembly.M_res)
        if np.all(m_eigs > 1e-14 * float(np.max(m_eigs))):
            # Standard SPD M_dcb -> fast symmetric solver
            all_eigvals, all_eigvecs = linalg.eigh(assembly.K_dcb, assembly.M_dcb)
            max_pos = float(np.max(all_eigvals)) if all_eigvals.size > 0 else 1.0
            neg_cutoff = -spurious_tol * max(max_pos, 1.0)

            spurious_mask = all_eigvals < neg_cutoff
            spurious = np.asarray(all_eigvals[spurious_mask], dtype=np.float64)
            phys_mask = ~spurious_mask

            eigvals = np.maximum(all_eigvals[phys_mask], 0.0)
            phys_vecs = np.asarray(all_eigvecs[:, phys_mask], dtype=np.float64)
            q_phys = phys_vecs[:n_q, :]
            lambda_phys = phys_vecs[n_q:, :]
        else:
            # Partially singular M_res (e.g., mixed full-retention & truncated substructures):
            # use QZ generalized eigensolver and filter finite physical real eigenvalues
            raw_vals, raw_vecs = linalg.eig(assembly.K_dcb, assembly.M_dcb)
            finite_mask = np.isfinite(raw_vals)
            real_vals = np.real(raw_vals[finite_mask])
            real_vecs = np.real(raw_vecs[:, finite_mask])
            order = np.argsort(real_vals)
            real_vals = real_vals[order]
            real_vecs = real_vecs[:, order]

            max_pos = float(np.max(real_vals)) if real_vals.size > 0 else 1.0
            neg_cutoff = -spurious_tol * max(max_pos, 1.0)

            spurious_mask = real_vals < neg_cutoff
            spurious = real_vals[spurious_mask]
            phys_mask = ~spurious_mask

            eigvals = np.maximum(real_vals[phys_mask], 0.0)
            phys_vecs = real_vecs[:, phys_mask]
            q_phys = phys_vecs[:n_q, :]
            lambda_phys = phys_vecs[n_q:, :]

    omega = np.sqrt(eigvals)
    if n_modes is not None:
        if n_modes < 1 or n_modes > omega.size:
            raise ValueError(f"n_modes must be in [1, {omega.size}], got {n_modes}.")
        omega = omega[:n_modes]
        q_phys = q_phys[:, :n_modes]
        lambda_phys = lambda_phys[:, :n_modes]

    return DualCraigBamptonModalResult(
        omega=omega,
        q_modes=q_phys,
        lambda_modes=lambda_phys,
        spurious_eigenvalues=spurious,
    )


def reconstruct_dcb_displacements(
    assembly: DualCraigBamptonAssembly,
    q_modes: NDArray[np.float64],
    lambda_modes: NDArray[np.float64],
) -> list[NDArray[np.float64]]:
    """Reconstruct full physical displacements u^(s) for each substructure.

    Applies the Dual Craig-Bampton back-projection:
        u^(s) = Theta^(s) q^(s) - G_res^(s) B^(s)T lambda

    Parameters
    ----------
    assembly : DualCraigBamptonAssembly
        Coupled DCB assembly.
    q_modes : NDArray[np.float64]
        Modal coordinates of shape (n_modal_dofs, n_modes).
    lambda_modes : NDArray[np.float64]
        Lagrange multipliers of shape (n_multipliers, n_modes).

    Returns
    -------
    list[NDArray[np.float64]]
        List of S arrays u^(s), each of shape (sub.n_dof, n_modes).
    """
    u_list: list[NDArray[np.float64]] = []
    for sub, B_s, sl in zip(
        assembly.substructures,
        assembly.B_matrices,
        assembly.modal_slices,
        strict=True,
    ):
        q_s = q_modes[sl, :]
        u_s = sub.Theta @ q_s - sub.G_res @ (B_s.T @ lambda_modes)
        u_list.append(u_s)
    return u_list


def compute_interface_compatibility_error(
    assembly: DualCraigBamptonAssembly,
    u_substructures: list[NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Compute the normalized interface compatibility gap ||sum_s B^(s) u^(s)|| / ||u|| per mode.

    In Dual Craig-Bampton with residual mass, compatibility is enforced weakly:
        sum_s B^(s) u^(s) = omega^2 M_res lambda
    so the gap is near zero at low frequencies and grows with omega^2.

    Parameters
    ----------
    assembly : DualCraigBamptonAssembly
        Coupled DCB assembly.
    u_substructures : list[NDArray[np.float64]]
        Reconstructed physical displacement arrays from `reconstruct_dcb_displacements`.

    Returns
    -------
    NDArray[np.float64]
        Relative L2 compatibility gap for each mode, shape (n_modes,).
    """
    n_modes = u_substructures[0].shape[1]
    gap = np.zeros((assembly.n_multipliers, n_modes), dtype=np.float64)
    total_norm_sq = np.zeros(n_modes, dtype=np.float64)

    for B_s, u_s in zip(assembly.B_matrices, u_substructures, strict=True):
        gap += B_s @ u_s
        total_norm_sq += np.sum(u_s**2, axis=0)

    gap_norm = np.linalg.norm(gap, axis=0)
    u_norm = np.sqrt(np.maximum(total_norm_sq, 1e-30))
    return gap_norm / u_norm
