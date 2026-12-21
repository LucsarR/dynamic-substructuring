"""Modal analysis and eigenvalue accuracy metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import linalg


def compute_natural_frequencies(
    M: NDArray[np.float64],
    K: NDArray[np.float64],
    n_modes: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve the generalized undamped eigenvalue problem (K - omega^2 M) phi = 0.

    Parameters
    ----------
    M : NDArray[np.float64]
        Symmetric positive-definite mass matrix of shape (N, N).
    K : NDArray[np.float64]
        Symmetric positive-semi-definite stiffness matrix of shape (N, N).
    n_modes : int | None, optional
        Number of lowest natural frequencies to compute. If None, computes all N modes.

    Returns
    -------
    omega : NDArray[np.float64]
        Natural circular frequencies [rad/s] in ascending order, shape (n_modes,).
    modes : NDArray[np.float64]
        Mass-normalized mode shapes of shape (N, n_modes), satisfying
        modes.T @ M @ modes = I.
    """
    n_dofs = M.shape[0]
    subset = None
    if n_modes is not None:
        if n_modes < 1 or n_modes > n_dofs:
            raise ValueError(f"n_modes must be in [1, {n_dofs}], got {n_modes}.")
        subset = (0, n_modes - 1)

    eigvals, eigvecs = linalg.eigh(K, M, subset_by_index=subset)
    eigvals = np.maximum(eigvals, 0.0)
    omega = np.sqrt(eigvals)
    return omega, np.asarray(eigvecs, dtype=np.float64)


def relative_frequency_error(
    omega_ref: NDArray[np.float64],
    omega_approx: NDArray[np.float64],
    n_compare: int | None = None,
) -> NDArray[np.float64]:
    """Compute the relative error between reference and reduced natural frequencies.

    Defined as:
        error_k = |omega_approx[k] - omega_ref[k]| / |omega_ref[k]|

    Parameters
    ----------
    omega_ref : NDArray[np.float64]
        Reference (full-order FE) natural frequencies [rad/s].
    omega_approx : NDArray[np.float64]
        Approximate (reduced-order CMS/pH) natural frequencies [rad/s].
    n_compare : int | None, optional
        Number of lowest modes to compare. Defaults to min(len(omega_ref), len(omega_approx)).

    Returns
    -------
    NDArray[np.float64]
        Array of relative errors for the first `n_compare` modes.
    """
    if n_compare is None:
        n_compare = min(omega_ref.size, omega_approx.size)

    ref = omega_ref[:n_compare]
    approx = omega_approx[:n_compare]

    if np.any(ref <= 0.0):
        raise ValueError(
            "Reference frequencies must be strictly positive to compute relative error."
        )

    return np.abs(approx - ref) / np.abs(ref)
