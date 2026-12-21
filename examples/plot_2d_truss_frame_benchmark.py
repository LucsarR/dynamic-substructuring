"""Visual Benchmark: 2D Multi-Bay Truss, 2D Multi-Story Rigid Frame & Timoshenko Beams.

Demonstrates both Primal Craig-Bampton (CB) and Dual Craig-Bampton (DCB) on:
    1. An 8-bay cantilevered 2D Aluminum space-truss boom.
    2. A 4-story, 1-bay 2D rigid Timoshenko steel frame.
    3. A slenderness sweep comparing Timoshenko vs. Euler-Bernoulli beams.

Saves a 4-panel figure to:
    figures/2d_structures_cb_vs_dcb.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ph_substructuring.analysis.modal import (
    compute_natural_frequencies,
    relative_frequency_error,
)
from ph_substructuring.cms.craig_bampton import (
    assemble_coupled_craig_bampton,
    compute_craig_bampton_reduction,
)
from ph_substructuring.cms.dual_cb import (
    assemble_coupled_dual_craig_bampton,
    build_signed_boolean_matrices,
    compute_dual_craig_bampton_substructure,
    reconstruct_dcb_displacements,
    solve_dual_craig_bampton_modes,
)
from ph_substructuring.fem.beam import (
    assemble_euler_bernoulli_beam,
    assemble_timoshenko_beam,
)
from ph_substructuring.fem.frame import build_multistory_frame_2d
from ph_substructuring.fem.truss import build_multibay_truss_2d
from ph_substructuring.viz.plots import plot_2d_structures_benchmark


def align_sign(
    u_ref: np.ndarray, u_sub1: np.ndarray, u_sub2: np.ndarray, n_sub1_dofs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Align the arbitrary sign of reconstructed substructure mode shapes with reference."""
    if np.dot(u_ref[:n_sub1_dofs], u_sub1) < 0:
        return -u_sub1, -u_sub2
    return u_sub1, u_sub2


def main() -> None:
    n_compare = 6

    # =========================================================================
    # 1. 8-Bay 2D Aluminum Space Truss Boom (Split at Bay 4: 4 + 4 bays)
    # =========================================================================
    bay_len, height = 0.8, 0.6
    E_al, A_al, rho_al = 70e9, 4e-4, 2700.0
    n_bays_sub = 4

    truss_mono = build_multibay_truss_2d(
        n_bays=2 * n_bays_sub,
        bay_length=bay_len,
        height=height,
        E=E_al,
        A=A_al,
        rho=rho_al,
        clamp_left=True,
        cross_bracing=True,
    )
    omega_truss_ref, modes_truss_ref = compute_natural_frequencies(
        truss_mono.M, truss_mono.K, n_modes=n_compare
    )

    truss_s1 = build_multibay_truss_2d(
        n_bays=n_bays_sub,
        bay_length=bay_len,
        height=height,
        E=E_al,
        A=A_al,
        rho=rho_al,
        x_origin=0.0,
        clamp_left=True,
        cross_bracing=True,
        include_left_vertical=True,
    )
    truss_s2 = build_multibay_truss_2d(
        n_bays=n_bays_sub,
        bay_length=bay_len,
        height=height,
        E=E_al,
        A=A_al,
        rho=rho_al,
        x_origin=n_bays_sub * bay_len,
        clamp_left=False,
        cross_bracing=True,
        include_left_vertical=False,
    )
    b1_t = truss_s1.active_dofs_for_nodes([2 * n_bays_sub, 2 * n_bays_sub + 1])
    b2_t = truss_s2.active_dofs_for_nodes([0, 1])

    # Primal CB on 8-bay truss (6 modes/sub + 4 interface = 16 DOFs vs 32 Full FE)
    cb_t1 = compute_craig_bampton_reduction(truss_s1.M, truss_s1.K, b1_t, n_modes=6)
    cb_t2 = compute_craig_bampton_reduction(truss_s2.M, truss_s2.K, b2_t, n_modes=6)
    M_t_cb, K_t_cb = assemble_coupled_craig_bampton([cb_t1, cb_t2], [[0, 1, 2, 3], [0, 1, 2, 3]])
    omega_t_cb, _ = compute_natural_frequencies(M_t_cb, K_t_cb, n_modes=n_compare)
    err_t_cb = relative_frequency_error(omega_truss_ref, omega_t_cb, n_compare)

    # Dual CB on 8-bay truss (6 elastic modes/sub + 3 RBMs on Sub 2 = 15 modal + 4 multipliers)
    dcb_t1 = compute_dual_craig_bampton_substructure(truss_s1.M, truss_s1.K, n_modes=6)
    dcb_t2 = compute_dual_craig_bampton_substructure(truss_s2.M, truss_s2.K, n_modes=6)
    B_t = build_signed_boolean_matrices(
        [dcb_t1.n_dof, dcb_t2.n_dof],
        [(0, d1, 1, d2) for d1, d2 in zip(b1_t, b2_t, strict=True)],
    )
    asm_t_dcb = assemble_coupled_dual_craig_bampton(
        [dcb_t1, dcb_t2], B_t, include_residual_mass=True
    )
    res_t_dcb = solve_dual_craig_bampton_modes(asm_t_dcb, n_modes=n_compare)
    err_t_dcb = relative_frequency_error(omega_truss_ref, res_t_dcb.omega, n_compare)

    u_t_dcb = reconstruct_dcb_displacements(asm_t_dcb, res_t_dcb.q_modes, res_t_dcb.lambda_modes)
    truss_u_ref_full = truss_mono.expand_displacements(modes_truss_ref[:, 0])
    truss_u_dcb1_full = truss_s1.expand_displacements(u_t_dcb[0][:, 0])
    truss_u_dcb2_full = truss_s2.expand_displacements(u_t_dcb[1][:, 0])
    truss_u_dcb1_full, truss_u_dcb2_full = align_sign(
        truss_u_ref_full, truss_u_dcb1_full, truss_u_dcb2_full, truss_u_dcb1_full.size
    )

    # =========================================================================
    # 2. 4-Story 2D Rigid Timoshenko Steel Frame (Split at Floor 2: 2 + 2 stories)
    # =========================================================================
    E_st, nu_st, rho_st = 210e9, 0.3, 7850.0
    G_st = E_st / (2.0 * (1.0 + nu_st))
    b_col, h_col = 0.15, 0.25
    A_st, I_st = b_col * h_col, b_col * h_col**3 / 12.0
    story_h, bay_w, n_elem_mem = 3.0, 4.0, 3

    frame_mono, _ = build_multistory_frame_2d(
        n_stories=4,
        n_bays=1,
        story_height=story_h,
        bay_width=bay_w,
        E=E_st,
        A=A_st,
        I=I_st,
        rho=rho_st,
        n_elem_per_member=n_elem_mem,
        clamp_base=True,
        beam_theory="timoshenko",
        G=G_st,
    )
    omega_frame_ref, modes_frame_ref = compute_natural_frequencies(
        frame_mono.M, frame_mono.K, n_modes=n_compare
    )

    frame_low, joints_low = build_multistory_frame_2d(
        n_stories=2,
        n_bays=1,
        story_height=story_h,
        bay_width=bay_w,
        E=E_st,
        A=A_st,
        I=I_st,
        rho=rho_st,
        n_elem_per_member=n_elem_mem,
        y_origin=0.0,
        clamp_base=True,
        include_base_girders=False,
        beam_theory="timoshenko",
        G=G_st,
    )
    frame_up, joints_up = build_multistory_frame_2d(
        n_stories=2,
        n_bays=1,
        story_height=story_h,
        bay_width=bay_w,
        E=E_st,
        A=A_st,
        I=I_st,
        rho=rho_st,
        n_elem_per_member=n_elem_mem,
        y_origin=2.0 * story_h,
        clamp_base=False,
        include_base_girders=False,
        beam_theory="timoshenko",
        G=G_st,
    )
    b_low = frame_low.active_dofs_for_nodes(joints_low[2])
    b_up = frame_up.active_dofs_for_nodes(joints_up[0])

    # Primal CB on 4-story frame (8 modes/sub + 6 interface = 22 DOFs vs 102 Full FE)
    cb_f1 = compute_craig_bampton_reduction(frame_low.M, frame_low.K, b_low, n_modes=8)
    cb_f2 = compute_craig_bampton_reduction(frame_up.M, frame_up.K, b_up, n_modes=8)
    M_f_cb, K_f_cb = assemble_coupled_craig_bampton(
        [cb_f1, cb_f2], [list(range(6)), list(range(6))]
    )
    omega_f_cb, _ = compute_natural_frequencies(M_f_cb, K_f_cb, n_modes=n_compare)
    err_f_cb = relative_frequency_error(omega_frame_ref, omega_f_cb, n_compare)

    # Dual CB on 4-story frame (8 elastic modes/sub + 3 RBMs on Upper = 19 modal + 6 multipliers)
    dcb_f1 = compute_dual_craig_bampton_substructure(frame_low.M, frame_low.K, n_modes=8)
    dcb_f2 = compute_dual_craig_bampton_substructure(frame_up.M, frame_up.K, n_modes=8)
    B_f = build_signed_boolean_matrices(
        [dcb_f1.n_dof, dcb_f2.n_dof],
        [(0, d1, 1, d2) for d1, d2 in zip(b_low, b_up, strict=True)],
    )
    asm_f_dcb = assemble_coupled_dual_craig_bampton(
        [dcb_f1, dcb_f2], B_f, include_residual_mass=True
    )
    res_f_dcb = solve_dual_craig_bampton_modes(asm_f_dcb, n_modes=n_compare)
    err_f_dcb = relative_frequency_error(omega_frame_ref, res_f_dcb.omega, n_compare)

    u_f_dcb = reconstruct_dcb_displacements(asm_f_dcb, res_f_dcb.q_modes, res_f_dcb.lambda_modes)
    frame_u_ref_full = frame_mono.expand_displacements(modes_frame_ref[:, 0])
    frame_u_dcb1_full = frame_low.expand_displacements(u_f_dcb[0][:, 0])
    frame_u_dcb2_full = frame_up.expand_displacements(u_f_dcb[1][:, 0])

    # Align mode 1 sway direction (match top-story horizontal displacement sign)
    top_mono_node = int(np.argmax(frame_mono.nodes[:, 1]))
    top_up_node = int(np.argmax(frame_up.nodes[:, 1]))
    if frame_u_ref_full[3 * top_mono_node] * frame_u_dcb2_full[3 * top_up_node] < 0:
        frame_u_dcb1_full = -frame_u_dcb1_full
        frame_u_dcb2_full = -frame_u_dcb2_full

    # =========================================================================
    # 3. Timoshenko vs. Euler-Bernoulli Slenderness Sweep (L / h in [4, 40])
    # =========================================================================
    slenderness = np.array([4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 40.0])
    ratios = np.zeros((slenderness.size, 4), dtype=np.float64)
    L_beam = 2.0
    for idx, sl in enumerate(slenderness):
        h_b = L_beam / sl
        A_b = 0.1 * h_b
        I_b = 0.1 * h_b**3 / 12.0
        M_t, K_t = assemble_timoshenko_beam(
            25, L_beam, E_st, G_st, I_b, rho_st, A_b, fixed_dofs=[0, 1]
        )
        M_e, K_e = assemble_euler_bernoulli_beam(
            25, L_beam, E_st, I_b, rho_st, A_b, fixed_dofs=[0, 1]
        )
        w_t, _ = compute_natural_frequencies(M_t, K_t, n_modes=4)
        w_e, _ = compute_natural_frequencies(M_e, K_e, n_modes=4)
        ratios[idx, :] = w_t / w_e

    # Print summary tables
    print("=" * 86)
    print(
        f"  8-BAY 2D TRUSS BOOM ({truss_mono.n_active_dofs} Full DOFs -> CB: {M_t_cb.shape[0]} DOFs | DCB: {asm_t_dcb.n_modal_dofs}+{asm_t_dcb.n_multipliers})"
    )
    print("=" * 86)
    print(f"  {'Mode':<5} | {'Full FE [Hz]':<13} | {'Primal CB Err':<14} | {'Rixen DCB Err':<14}")
    print("-" * 86)
    for k in range(n_compare):
        print(
            f"  {k + 1:<5d} | {omega_truss_ref[k] / (2 * np.pi):<13.3f} | {err_t_cb[k]:<14.3e} | {err_t_dcb[k]:<14.3e}"
        )

    print("\n" + "=" * 86)
    print(
        f"  4-STORY 2D TIMOSHENKO FRAME ({frame_mono.n_active_dofs} Full DOFs -> CB: {M_f_cb.shape[0]} DOFs | DCB: {asm_f_dcb.n_modal_dofs}+{asm_f_dcb.n_multipliers})"
    )
    print("=" * 86)
    print(f"  {'Mode':<5} | {'Full FE [Hz]':<13} | {'Primal CB Err':<14} | {'Rixen DCB Err':<14}")
    print("-" * 86)
    for k in range(n_compare):
        print(
            f"  {k + 1:<5d} | {omega_frame_ref[k] / (2 * np.pi):<13.3f} | {err_f_cb[k]:<14.3e} | {err_f_dcb[k]:<14.3e}"
        )
    print("=" * 86)

    out_file = Path("figures/2d_structures_cb_vs_dcb.png")
    plot_2d_structures_benchmark(
        truss_nodes=truss_mono.nodes,
        truss_elements=truss_mono.elements,
        truss_u_ref=truss_u_ref_full,
        truss_sub1_nodes=truss_s1.nodes,
        truss_sub1_elems=truss_s1.elements,
        truss_u_dcb1=truss_u_dcb1_full,
        truss_sub2_nodes=truss_s2.nodes,
        truss_sub2_elems=truss_s2.elements,
        truss_u_dcb2=truss_u_dcb2_full,
        truss_interface_x=n_bays_sub * bay_len,
        truss_freq_hz=float(omega_truss_ref[0] / (2.0 * np.pi)),
        frame_nodes=frame_mono.nodes,
        frame_elements=frame_mono.elements,
        frame_u_ref=frame_u_ref_full,
        frame_sub1_nodes=frame_low.nodes,
        frame_sub1_elems=frame_low.elements,
        frame_u_dcb1=frame_u_dcb1_full,
        frame_sub2_nodes=frame_up.nodes,
        frame_sub2_elems=frame_up.elements,
        frame_u_dcb2=frame_u_dcb2_full,
        frame_interface_y=2.0 * story_h,
        frame_freq_hz=float(omega_frame_ref[0] / (2.0 * np.pi)),
        truss_err_cb=err_t_cb,
        truss_err_dcb=err_t_dcb,
        frame_err_cb=err_f_cb,
        frame_err_dcb=err_f_dcb,
        slenderness_ratios=slenderness,
        timo_to_eb_ratios=ratios,
        save_path=out_file,
        show=False,
    )
    print(f"Saved 2D structures diagnostic plot to: {out_file.resolve()}")


if __name__ == "__main__":
    main()
