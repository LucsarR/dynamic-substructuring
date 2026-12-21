"""Visualization utilities for modal accuracy, eigenvalue convergence, and mode shapes."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


def plot_cb_convergence_and_modes(
    x_nodes: NDArray[np.float64],
    modes_ref: NDArray[np.float64],
    modes_cb_full: NDArray[np.float64],
    omega_ref: NDArray[np.float64],
    errors_by_nmodes: dict[int, NDArray[np.float64]],
    interface_x: float,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Create a 2-panel diagnostic figure comparing Full FE vs. Reduced Craig-Bampton.

    Panel 1 (Left): Physical mode shapes w(x) reconstructed from the reduced CB
                    coordinates compared against the exact monolithic FE mode shapes,
                    highlighting the substructure interface Gamma.
    Panel 2 (Right): Relative frequency error |omega_CB - omega_FE| / omega_FE across
                     mode numbers for increasing numbers of retained internal modes n_m.

    Parameters
    ----------
    x_nodes : NDArray[np.float64]
        1D array of physical node x-coordinates along the structure [m].
    modes_ref : NDArray[np.float64]
        Transverse displacement mode shapes at nodes from the full FE model,
        shape (n_nodes, n_plot_modes).
    modes_cb_full : NDArray[np.float64]
        Transverse displacement mode shapes reconstructed at all physical nodes
        from the reduced Craig-Bampton model, shape (n_nodes, n_plot_modes).
    omega_ref : NDArray[np.float64]
        Reference natural frequencies [rad/s].
    errors_by_nmodes : dict[int, NDArray[np.float64]]
        Dictionary mapping `n_modes_per_sub` -> array of relative frequency errors.
    interface_x : float
        Physical x-coordinate of the substructure coupling interface Gamma [m].
    save_path : str | Path | None, optional
        If provided, saves the figure to this path (e.g., 'figures/cb_verification.png').
    show : bool, optional
        If True, calls `plt.show()` to open an interactive window.

    Returns
    -------
    plt.Figure
        The generated Matplotlib Figure object.
    """
    fig, (ax_modes, ax_err) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=140)

    # --- Panel 1: Physical Mode Shapes (Full FE vs Reconstructed CB) ---
    n_plot = min(3, modes_ref.shape[1])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for k in range(n_plot):
        ref_shape = modes_ref[:, k].copy()
        cb_shape = modes_cb_full[:, k].copy()

        # Normalize to unit max amplitude and align phase/sign for visual comparison
        max_idx = int(np.argmax(np.abs(ref_shape)))
        ref_norm = ref_shape / ref_shape[max_idx]
        cb_norm = cb_shape / np.max(np.abs(cb_shape))
        if np.dot(ref_norm, cb_norm) < 0:
            cb_norm = -cb_norm

        freq_hz = omega_ref[k] / (2.0 * np.pi)
        ax_modes.plot(
            x_nodes,
            ref_norm,
            color=colors[k],
            lw=2.2,
            label=f"Mode {k + 1} Full FE ({freq_hz:.1f} Hz)",
        )
        ax_modes.plot(
            x_nodes,
            cb_norm,
            color=colors[k],
            ls="--",
            marker="o",
            markevery=max(1, len(x_nodes) // 12),
            ms=4.5,
            lw=1.5,
            label=f"Mode {k + 1} Reduced CB",
        )

    ax_modes.axvline(
        interface_x,
        color="#d62728",
        ls=":",
        lw=2.0,
        label=f"Interface $\\Gamma$ ($x = {interface_x:.1f}$ m)",
    )
    ax_modes.axhline(0.0, color="black", lw=0.8, alpha=0.4)
    ax_modes.set_title(
        "Global Mode Shapes: Monolithic FE vs. Coupled CB", fontsize=11, fontweight="bold"
    )
    ax_modes.set_xlabel("Position along beam $x$ [m]")
    ax_modes.set_ylabel("Normalized Deflection $w(x)$ [-]")
    ax_modes.legend(loc="best", fontsize=8.5, ncol=1, framealpha=0.9)
    ax_modes.grid(True, ls="--", alpha=0.4)

    # --- Panel 2: Eigenvalue Relative Error Convergence ---
    markers = ["o", "s", "^", "D", "v"]
    for idx, (n_m, rel_err) in enumerate(sorted(errors_by_nmodes.items())):
        mode_indices = np.arange(1, len(rel_err) + 1)
        # Floor tiny errors at 1e-16 for log-scale plotting
        err_clipped = np.maximum(rel_err, 1e-16)
        ax_err.semilogy(
            mode_indices,
            err_clipped,
            marker=markers[idx % len(markers)],
            lw=1.8,
            ms=6,
            label=f"$n_m = {n_m}$ modes/sub ({2 * n_m + 2} total DOFs)",
        )

    ax_err.set_title("Eigenvalue Relative Error Convergence", fontsize=11, fontweight="bold")
    ax_err.set_xlabel("Global Mode Number $k$")
    ax_err.set_ylabel(
        r"Relative Error $|\omega_{\mathrm{CB}, k} - \omega_{\mathrm{FE}, k}| / \omega_{\mathrm{FE}, k}$"
    )
    ax_err.set_xticks(np.arange(1, max(len(v) for v in errors_by_nmodes.values()) + 1))
    ax_err.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax_err.grid(True, which="both", ls="--", alpha=0.4)

    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_cb_vs_dcb_comparison(
    x_nodes_sub1: NDArray[np.float64],
    x_nodes_sub2: NDArray[np.float64],
    w_ref_full: NDArray[np.float64],
    x_nodes_full: NDArray[np.float64],
    w_cb_full: NDArray[np.float64],
    w_dcb_sub1: NDArray[np.float64],
    w_dcb_sub2: NDArray[np.float64],
    omega_ref: NDArray[np.float64],
    err_cb: NDArray[np.float64],
    err_dcb_rixen: NDArray[np.float64],
    err_dcb_static: NDArray[np.float64],
    dcb_compat_gap: NDArray[np.float64],
    spurious_eigs: NDArray[np.float64],
    omega_dcb_phys: NDArray[np.float64],
    interface_x: float,
    cb_label: str,
    dcb_label: str,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Create a 4-panel comparative diagnostic figure: Primal CB vs. Dual CB (Rixen).

    Panels:
        1. Top-Left: Reconstructed global mode shapes (Full FE vs. Primal CB vs. Dual CB)
                     highlighting Substructure 1 & 2 across interface Gamma.
        2. Top-Right: Relative frequency error comparison across modes for Primal CB,
                      Rixen Dual CB (with residual mass M_res), and Static DCB (M_res = 0).
        3. Bottom-Left: Weak interface compatibility error ||B u|| / ||u|| per mode in
                        Rixen DCB (exact 0 in Primal CB & Static DCB, grows as omega^2 in Rixen DCB).
        4. Bottom-Right: First-order state-space pole spectrum (Re(s) vs. Im(s)), exposing
                         the spurious unstable right-half-plane poles (+sqrt(|mu|)) caused by
                         negative eigenvalues in Rixen DCB (motivating pH reduction).
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6), dpi=140)
    ax_modes, ax_err = axes[0, 0], axes[0, 1]
    ax_gap, ax_poles = axes[1, 0], axes[1, 1]

    # --- Panel 1 (Top-Left): Mode Shapes ---
    n_plot = min(3, w_ref_full.shape[1])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for k in range(n_plot):
        ref_k = w_ref_full[:, k]
        max_idx = int(np.argmax(np.abs(ref_k)))
        ref_norm = ref_k / ref_k[max_idx]

        cb_k = w_cb_full[:, k]
        cb_norm = cb_k / np.max(np.abs(cb_k))
        if np.dot(ref_norm, cb_norm) < 0:
            cb_norm = -cb_norm

        # Concatenate DCB sub1 and sub2 (keeping both interface points to show any weak jump!)
        dcb_combined = np.concatenate([w_dcb_sub1[:, k], w_dcb_sub2[1:, k]])
        scale_dcb = np.max(np.abs(dcb_combined))
        dcb_s1 = w_dcb_sub1[:, k] / scale_dcb
        dcb_s2 = w_dcb_sub2[:, k] / scale_dcb
        if np.dot(ref_norm, np.concatenate([dcb_s1, dcb_s2[1:]])) < 0:
            dcb_s1 = -dcb_s1
            dcb_s2 = -dcb_s2

        freq_hz = omega_ref[k] / (2.0 * np.pi)
        ax_modes.plot(
            x_nodes_full,
            ref_norm,
            color=colors[k],
            lw=2.4,
            alpha=0.85,
            label=f"Mode {k + 1} Full FE ({freq_hz:.1f} Hz)",
        )
        ax_modes.plot(
            x_nodes_full,
            cb_norm,
            color=colors[k],
            ls="--",
            lw=1.4,
            label=f"Mode {k + 1} Primal CB" if k == 0 else None,
        )
        ax_modes.plot(
            x_nodes_sub1,
            dcb_s1,
            color=colors[k],
            ls="None",
            marker="x",
            markevery=max(1, len(x_nodes_sub1) // 6),
            ms=6,
            mew=1.6,
            label=f"Mode {k + 1} Dual CB" if k == 0 else None,
        )
        ax_modes.plot(
            x_nodes_sub2,
            dcb_s2,
            color=colors[k],
            ls="None",
            marker="x",
            markevery=max(1, len(x_nodes_sub2) // 6),
            ms=6,
            mew=1.6,
        )

    ax_modes.axvline(
        interface_x,
        color="#d62728",
        ls=":",
        lw=2.0,
        label=f"Interface $\\Gamma$ ($x = {interface_x:.1f}$ m)",
    )
    ax_modes.axhline(0.0, color="black", lw=0.7, alpha=0.4)
    ax_modes.set_title(
        "1. Reconstructed Mode Shapes (Full FE vs. CB vs. DCB)", fontsize=11, fontweight="bold"
    )
    ax_modes.set_xlabel("Position along beam $x$ [m]")
    ax_modes.set_ylabel("Normalized Deflection $w(x)$ [-]")
    ax_modes.legend(loc="best", fontsize=8.0, framealpha=0.9)
    ax_modes.grid(True, ls="--", alpha=0.4)

    # --- Panel 2 (Top-Right): Relative Frequency Error Comparison ---
    modes_cb = np.arange(1, len(err_cb) + 1)
    modes_dcb = np.arange(1, len(err_dcb_rixen) + 1)
    modes_stat = np.arange(1, len(err_dcb_static) + 1)

    ax_err.semilogy(
        modes_cb,
        np.maximum(err_cb, 1e-16),
        "o-",
        color="#1f77b4",
        lw=2.0,
        ms=6,
        label=cb_label,
    )
    ax_err.semilogy(
        modes_dcb,
        np.maximum(err_dcb_rixen, 1e-16),
        "s-",
        color="#d62728",
        lw=2.0,
        ms=6,
        label=dcb_label,
    )
    ax_err.semilogy(
        modes_stat,
        np.maximum(err_dcb_static, 1e-16),
        "^--",
        color="#2ca02c",
        lw=1.8,
        ms=6,
        label="Static DCB / MacNeal ($M_{\\mathrm{res}} = 0$)",
    )
    ax_err.set_title(
        "2. Eigenvalue Accuracy: Primal CB vs. Dual CB", fontsize=11, fontweight="bold"
    )
    ax_err.set_xlabel("Global Mode Number $k$")
    ax_err.set_ylabel(
        r"Relative Error $|\omega_{\mathrm{red}, k} - \omega_{\mathrm{FE}, k}| / \omega_{\mathrm{FE}, k}$"
    )
    ax_err.set_xticks(np.arange(1, max(len(err_cb), len(err_dcb_rixen)) + 1))
    ax_err.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    ax_err.grid(True, which="both", ls="--", alpha=0.4)

    # --- Panel 3 (Bottom-Left): Weak Interface Compatibility Gap ---
    mode_idx_gap = np.arange(1, len(dcb_compat_gap) + 1)
    ax_gap.semilogy(
        mode_idx_gap,
        np.maximum(dcb_compat_gap, 1e-16),
        "D-",
        color="#9467bd",
        lw=2.0,
        ms=6,
        label=r"Rixen DCB Gap $\|B u\| / \|u\| = \|\omega^2 M_{\mathrm{res}}\lambda\| / \|u\|$",
    )
    ax_gap.axhline(
        1e-15,
        color="#1f77b4",
        ls="--",
        lw=1.6,
        label=r"Primal CB & Static DCB (Exact Compatibility $\approx 10^{-15}$)",
    )
    ax_gap.set_title(
        "3. Weak Boundary Compatibility Error Across Interface $\\Gamma$",
        fontsize=11,
        fontweight="bold",
    )
    ax_gap.set_xlabel("Global Mode Number $k$")
    ax_gap.set_ylabel(r"Normalized Interface Gap $\|B u\| / \|u\|$")
    ax_gap.set_xticks(mode_idx_gap)
    ax_gap.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    ax_gap.grid(True, which="both", ls="--", alpha=0.4)

    # --- Panel 4 (Bottom-Right): State-Space Pole Map (Passivity / Stability Check) ---
    # For M x_dd + K x = 0, state-space poles are s = +/- sqrt(-mu):
    #   - Physical (mu = omega^2 >= 0) -> purely imaginary poles s = +/- j*omega (Re(s) = 0)
    #   - Spurious (mu < 0)            -> real poles s = +/- sqrt(|mu|) (ONE IN UNSTABLE RHP!)
    phys_imag = np.concatenate([omega_dcb_phys, -omega_dcb_phys]) / (2.0 * np.pi)
    phys_real = np.zeros_like(phys_imag)

    ax_poles.axvspan(0.0, 1.0, alpha=0.0, color="none")  # placeholder before setting xlim
    ax_poles.scatter(
        phys_real,
        phys_imag,
        c="#1f77b4",
        marker="o",
        s=55,
        zorder=4,
        label="Physical Poles ($s = \\pm j\\omega_k$, Conservative)",
    )

    if spurious_eigs.size > 0:
        spurious_mag_hz = np.sqrt(np.abs(spurious_eigs)) / (2.0 * np.pi)
        spurious_re = np.concatenate([-spurious_mag_hz, spurious_mag_hz])
        spurious_im = np.zeros_like(spurious_re)
        ax_poles.scatter(
            spurious_re,
            spurious_im,
            c="#d62728",
            marker="X",
            s=110,
            zorder=5,
            label=f"Spurious DCB Poles ($\\pm\\sqrt{{|\\mu|}}$, {spurious_eigs.size} Unstable in RHP!)",
        )
        max_x = float(np.max(spurious_mag_hz)) * 1.25
        ax_poles.set_xlim(-max_x, max_x)
        ax_poles.axvspan(
            0.0, max_x, color="#d62728", alpha=0.10, label="Unstable Right-Half Plane (Re(s) > 0)"
        )
    else:
        ax_poles.set_xlim(-1.0, 1.0)
        ax_poles.axvspan(
            0.0, 1.0, color="#d62728", alpha=0.08, label="Unstable Right-Half Plane (Re(s) > 0)"
        )

    ax_poles.axvline(0.0, color="black", lw=1.2, ls="-")
    ax_poles.axhline(0.0, color="black", lw=0.8, alpha=0.4)
    ax_poles.set_title("4. State-Space Poles of Rixen DCB", fontsize=11, fontweight="bold")
    ax_poles.set_xlabel(r"Real Part $\mathrm{Re}(s) / (2\pi)$ [Hz]")
    ax_poles.set_ylabel(r"Imaginary Part $\mathrm{Im}(s) / (2\pi)$ [Hz]")
    ax_poles.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax_poles.grid(True, ls="--", alpha=0.4)

    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def _plot_2d_mesh_deformed(
    ax: plt.Axes,
    nodes: NDArray[np.float64],
    elements: NDArray[np.intp],
    u_full: NDArray[np.float64],
    dofs_per_node: int,
    scale: float,
    color: str,
    lw: float,
    ls: str = "-",
    alpha: float = 1.0,
    label: str | None = None,
    marker: str | None = None,
) -> None:
    """Helper to plot a deformed 2D truss or frame mesh on a Matplotlib Axes."""
    ux = u_full[0::dofs_per_node]
    uy = u_full[1::dofs_per_node]
    def_nodes = nodes + scale * np.column_stack([ux, uy])

    for idx, (n1, n2) in enumerate(elements):
        ax.plot(
            [def_nodes[n1, 0], def_nodes[n2, 0]],
            [def_nodes[n1, 1], def_nodes[n2, 1]],
            color=color,
            lw=lw,
            ls=ls,
            alpha=alpha,
            label=label if idx == 0 else None,
        )
    if marker is not None:
        ax.scatter(
            def_nodes[:, 0],
            def_nodes[:, 1],
            color=color,
            marker=marker,
            s=28,
            zorder=5,
        )


def plot_2d_structures_benchmark(
    truss_nodes: NDArray[np.float64],
    truss_elements: NDArray[np.intp],
    truss_u_ref: NDArray[np.float64],
    truss_sub1_nodes: NDArray[np.float64],
    truss_sub1_elems: NDArray[np.intp],
    truss_u_dcb1: NDArray[np.float64],
    truss_sub2_nodes: NDArray[np.float64],
    truss_sub2_elems: NDArray[np.intp],
    truss_u_dcb2: NDArray[np.float64],
    truss_interface_x: float,
    truss_freq_hz: float,
    frame_nodes: NDArray[np.float64],
    frame_elements: NDArray[np.intp],
    frame_u_ref: NDArray[np.float64],
    frame_sub1_nodes: NDArray[np.float64],
    frame_sub1_elems: NDArray[np.intp],
    frame_u_dcb1: NDArray[np.float64],
    frame_sub2_nodes: NDArray[np.float64],
    frame_sub2_elems: NDArray[np.intp],
    frame_u_dcb2: NDArray[np.float64],
    frame_interface_y: float,
    frame_freq_hz: float,
    truss_err_cb: NDArray[np.float64],
    truss_err_dcb: NDArray[np.float64],
    frame_err_cb: NDArray[np.float64],
    frame_err_dcb: NDArray[np.float64],
    slenderness_ratios: NDArray[np.float64],
    timo_to_eb_ratios: NDArray[np.float64],
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Create a 4-panel visual benchmark for 2D Trusses, 2D Rigid Frames, and Timoshenko Beams.

    Panels:
        1. Top-Left: 8-Bay 2D Truss Boom — Undeformed vs. Deformed Mode 1 (Full FE vs. Dual CB).
        2. Top-Right: 4-Story 2D Rigid Timoshenko Frame — Undeformed vs. Deformed Mode 1.
        3. Bottom-Left: Primal CB vs. Dual CB Eigenvalue Relative Errors on both 2D structures.
        4. Bottom-Right: Timoshenko / Euler-Bernoulli frequency ratio vs. slenderness L/h.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), dpi=140)
    ax_truss, ax_frame = axes[0, 0], axes[0, 1]
    ax_err, ax_timo = axes[1, 0], axes[1, 1]

    # --- Panel 1: 8-Bay 2D Truss Deformed Mode 1 ---
    truss_scale = 0.45 / max(float(np.max(np.abs(truss_u_ref))), 1e-12)
    _plot_2d_mesh_deformed(
        ax_truss,
        truss_nodes,
        truss_elements,
        np.zeros_like(truss_u_ref),
        dofs_per_node=2,
        scale=0.0,
        color="#b0b0b0",
        lw=1.0,
        ls="-",
        alpha=0.65,
        label="Undeformed Truss",
    )
    _plot_2d_mesh_deformed(
        ax_truss,
        truss_nodes,
        truss_elements,
        truss_u_ref,
        dofs_per_node=2,
        scale=truss_scale,
        color="#1f77b4",
        lw=2.3,
        ls="-",
        label=f"Full FE Mode 1 ({truss_freq_hz:.2f} Hz)",
    )
    _plot_2d_mesh_deformed(
        ax_truss,
        truss_sub1_nodes,
        truss_sub1_elems,
        truss_u_dcb1,
        dofs_per_node=2,
        scale=truss_scale,
        color="#d62728",
        lw=1.3,
        ls="--",
        marker="o",
        label="Dual CB Sub 1 (Clamped)",
    )
    _plot_2d_mesh_deformed(
        ax_truss,
        truss_sub2_nodes,
        truss_sub2_elems,
        truss_u_dcb2,
        dofs_per_node=2,
        scale=truss_scale,
        color="#2ca02c",
        lw=1.3,
        ls="--",
        marker="^",
        label="Dual CB Sub 2 (Floating, 3 RBMs)",
    )
    ax_truss.axvline(
        truss_interface_x,
        color="#d62728",
        ls=":",
        lw=1.8,
        label=f"Interface $\\Gamma$ ($x = {truss_interface_x:.1f}$ m)",
    )
    ax_truss.set_title(
        "1. 8-Bay 2D Truss Boom: Mode 1 (Full FE vs. Dual CB)", fontsize=11, fontweight="bold"
    )
    ax_truss.set_xlabel("$x$ [m]")
    ax_truss.set_ylabel("$y$ [m]")
    ax_truss.set_aspect("equal", adjustable="datalim")
    ax_truss.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax_truss.grid(True, ls="--", alpha=0.35)

    # --- Panel 2: 4-Story 2D Rigid Timoshenko Frame Deformed Mode 1 ---
    frame_scale = 0.85 / max(float(np.max(np.abs(frame_u_ref[0::3]))), 1e-12)
    _plot_2d_mesh_deformed(
        ax_frame,
        frame_nodes,
        frame_elements,
        np.zeros_like(frame_u_ref),
        dofs_per_node=3,
        scale=0.0,
        color="#b0b0b0",
        lw=1.2,
        ls="-",
        alpha=0.7,
        label="Undeformed 4-Story Frame",
    )
    _plot_2d_mesh_deformed(
        ax_frame,
        frame_nodes,
        frame_elements,
        frame_u_ref,
        dofs_per_node=3,
        scale=frame_scale,
        color="#1f77b4",
        lw=2.5,
        ls="-",
        label=f"Full FE Mode 1 ({frame_freq_hz:.2f} Hz)",
    )
    _plot_2d_mesh_deformed(
        ax_frame,
        frame_sub1_nodes,
        frame_sub1_elems,
        frame_u_dcb1,
        dofs_per_node=3,
        scale=frame_scale,
        color="#d62728",
        lw=1.4,
        ls="--",
        label="Dual CB Lower (Stories 1-2, Clamped)",
    )
    _plot_2d_mesh_deformed(
        ax_frame,
        frame_sub2_nodes,
        frame_sub2_elems,
        frame_u_dcb2,
        dofs_per_node=3,
        scale=frame_scale,
        color="#2ca02c",
        lw=1.4,
        ls="--",
        label="Dual CB Upper (Stories 3-4, Floating)",
    )
    ax_frame.axhline(
        frame_interface_y,
        color="#d62728",
        ls=":",
        lw=1.8,
        label=f"Floor 2 Interface $\\Gamma$ ($y = {frame_interface_y:.1f}$ m)",
    )
    ax_frame.set_title(
        "2. 4-Story 2D Timoshenko Frame: Mode 1 Sway", fontsize=11, fontweight="bold"
    )
    ax_frame.set_xlabel("$x$ [m]")
    ax_frame.set_ylabel("Elevation $y$ [m]")
    ax_frame.set_aspect("equal", adjustable="datalim")
    ax_frame.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax_frame.grid(True, ls="--", alpha=0.35)

    # --- Panel 3: Primal CB vs. Dual CB Relative Frequency Errors ---
    modes_t = np.arange(1, len(truss_err_cb) + 1)
    modes_f = np.arange(1, len(frame_err_cb) + 1)
    ax_err.semilogy(
        modes_t,
        np.maximum(truss_err_cb, 1e-16),
        "o--",
        color="#1f77b4",
        lw=1.8,
        ms=6,
        label="Truss — Primal CB (16 vs 32 DOFs)",
    )
    ax_err.semilogy(
        modes_t,
        np.maximum(truss_err_dcb, 1e-16),
        "o-",
        color="#d62728",
        lw=2.0,
        ms=6,
        label="Truss — Rixen Dual CB (15 modal + 4 $\\lambda$)",
    )
    ax_err.semilogy(
        modes_f,
        np.maximum(frame_err_cb, 1e-16),
        "s--",
        color="#ff7f0e",
        lw=1.8,
        ms=6,
        label="Frame — Primal CB (22 vs 96 DOFs)",
    )
    ax_err.semilogy(
        modes_f,
        np.maximum(frame_err_dcb, 1e-16),
        "s-",
        color="#2ca02c",
        lw=2.0,
        ms=6,
        label="Frame — Rixen Dual CB (19 modal + 6 $\\lambda$)",
    )
    ax_err.set_title(
        "3. CB vs. Dual CB Eigenvalue Error on 2D Networks", fontsize=11, fontweight="bold"
    )
    ax_err.set_xlabel("Global Mode Number $k$")
    ax_err.set_ylabel(
        r"Relative Frequency Error $|\omega_{\mathrm{red}} - \omega_{\mathrm{FE}}| / \omega_{\mathrm{FE}}$"
    )
    ax_err.set_xticks(np.arange(1, max(len(truss_err_cb), len(frame_err_cb)) + 1))
    ax_err.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
    ax_err.grid(True, which="both", ls="--", alpha=0.4)

    # --- Panel 4: Timoshenko vs. Euler-Bernoulli Slenderness Sweep ---
    colors_m = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for k in range(timo_to_eb_ratios.shape[1]):
        ax_timo.plot(
            slenderness_ratios,
            timo_to_eb_ratios[:, k],
            marker="o",
            ms=4.5,
            lw=2.0,
            color=colors_m[k % len(colors_m)],
            label=f"Mode {k + 1}",
        )
    ax_timo.axhline(
        1.0,
        color="black",
        ls="--",
        lw=1.1,
        label="Euler-Bernoulli Limit ($\\omega_{\\mathrm{Timo}} / \\omega_{\\mathrm{EB}} = 1$)",
    )
    ax_timo.set_title(
        "4. Shear & Rotary Inertia Softening: Timoshenko vs. EB Beam",
        fontsize=11,
        fontweight="bold",
    )
    ax_timo.set_xlabel("Beam Slenderness Ratio $L / h$ [-]")
    ax_timo.set_ylabel(
        r"Frequency Ratio $\omega_{\mathrm{Timoshenko}} / \omega_{\mathrm{Euler-Bernoulli}}$"
    )
    ax_timo.set_ylim(0.55, 1.04)
    ax_timo.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    ax_timo.grid(True, ls="--", alpha=0.4)

    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")

    if show:
        plt.show()

    return fig
