# Structure-Preserving Dynamic Substructuring via System Theory

A modular Python framework for **Finite Element (FE)** structural modeling, **Component Mode Synthesis (CMS)** benchmarks, and **Port-Hamiltonian (pH)** structure-preserving dynamic substructuring.

## Features Implemented

1. **Primal Finite Element Library (`ph_substructuring.fem`)**:
   - **1D Axial Bars** (`bar.py`): Consistent mass and stiffness matrices for linear axial deformation.
   - **1D Beams** (`beam.py`): Both **Euler-Bernoulli** (cubic Hermite) and locking-free **Timoshenko** beams (Przemieniecki, 1968) with shear deformation and rotary inertia.
   - **2D Pin-Jointed Trusses** (`truss.py`): General 2D truss assembler plus parametric multi-bay space-truss boom generator.
   - **2D Rigid-Jointed Frames** (`frame.py`): General 2D frame assembler (supporting both Euler-Bernoulli and Timoshenko members) plus parametric multi-story building frame generator.
2. **Classical Component Mode Synthesis Benchmarks (`ph_substructuring.cms`)**:
   - **Primal Craig-Bampton (CB)** (`craig_bampton.py`): Fixed-interface normal modes $\Phi_n$, static constraint modes $\Psi_c = -K_{ii}^{-1} K_{ib}$, and primal kinematic assembly ($u_b^{(1)} = u_b^{(2)}$).
   - **Dual Craig-Bampton (DCB)** (`dual_cb.py`): Free-interface normal modes with automatic rigid-body mode detection ($R$), inertia-relief residual flexibility ($G_{\text{res}}$), signed boolean localization matrices ($B^{(s)}$), Lagrange multiplier assembly (both Rixen 2004 with residual inertia $M_{\text{res}}$ and Static DCB / MacNeal with $M_{\text{res}} = 0$), weak interface compatibility tracking, and spurious negative eigenvalue diagnostics.
3. **Modal Analysis & Visualization (`ph_substructuring.analysis`, `ph_substructuring.viz`)**:
   - Generalized eigenvalue solver, relative frequency error metrics, mode shape back-projection, and publication-ready Matplotlib diagnostic plots.

---

## Visual Results

### 1. Primal Craig-Bampton Verification (Cantilever Beam)
Reconstructed global bending modes (6 reduced DOFs vs. 80 Full FE DOFs) and eigenvalue convergence across retained substructure modes $n_m$:

![Craig-Bampton Verification](figures/craig_bampton_verification.png)

### 2. Primal CB vs. Dual Craig-Bampton (Rixen vs. Static DCB)
Side-by-side comparison of reconstructed modes, eigenvalue accuracy, weak interface compatibility gap ($\|B u\| / \|u\|$), and first-order state-space poles exposing the unstable Right-Half-Plane (RHP) spurious poles of Rixen DCB:

![Primal CB vs Dual CB Comparison](figures/dual_craig_bampton_comparison.png)

### 3. 2D Multi-Bay Truss, 4-Story Rigid Timoshenko Frame & Timoshenko Softening
Dimension-agnostic Primal CB and Dual CB coupling on an 8-bay 2D Aluminum space truss and a 4-story 2D rigid Timoshenko steel frame (with 3 floating rigid-body modes in 2D), plus Timoshenko vs. Euler-Bernoulli slenderness sweep:

![2D Structures Benchmark](figures/2d_structures_cb_vs_dcb.png)

---

## Project Structure

```text
dynamic-substructuring/
├── .gitignore
├── LICENSE
├── pyproject.toml
├── README.md
├── requirements.txt
├── figures/
│   ├── craig_bampton_verification.png
│   ├── dual_craig_bampton_comparison.png
│   └── 2d_structures_cb_vs_dcb.png
├── examples/
│   ├── demo_craig_bampton.py             # Console benchmark: 2-substructure beam CB
│   ├── plot_craig_bampton.py             # Generates craig_bampton_verification.png
│   ├── plot_dual_craig_bampton.py        # Generates dual_craig_bampton_comparison.png
│   └── plot_2d_truss_frame_benchmark.py  # Generates 2d_structures_cb_vs_dcb.png
├── src/
│   └── ph_substructuring/
│       ├── __init__.py
│       ├── fem/
│       │   ├── __init__.py
│       │   ├── bar.py                    # 1D axial bar FE assembly
│       │   ├── beam.py                   # 1D Euler-Bernoulli & Timoshenko beam FE assembly
│       │   ├── truss.py                  # 2D pin-jointed truss FE assembly & multi-bay builder
│       │   └── frame.py                  # 2D rigid-jointed frame FE assembly & multi-story builder
│       ├── cms/
│       │   ├── __init__.py
│       │   ├── craig_bampton.py          # Fixed-interface Primal Craig-Bampton (CB)
│       │   └── dual_cb.py                # Free-interface Dual Craig-Bampton (Rixen / Static DCB)
│       ├── analysis/
│       │   ├── __init__.py
│       │   └── modal.py                  # Eigenvalue solver & relative frequency error metrics
│       └── viz/
│           ├── __init__.py
│           └── plots.py                  # Convergence, mode shape, compatibility & pole plots
└── tests/
    ├── test_fem.py                       # Analytical PDE verification for bars & EB beams
    ├── test_craig_bampton.py             # Partitioning, CB orthogonality & convergence tests
    ├── test_dual_cb.py                   # Rigid-body modes, G_res identities, DCB & weak gap tests
    ├── test_timoshenko_truss_frame.py    # Timoshenko dispersion, 2D truss & 2D frame CB/DCB tests
    ├── test_custom_experiment.py         # Stepped steel-aluminum bar & mode back-projection tests
    └── test_cb_vs_dcb_experiment.py      # 3-substructure multi-material beam CB vs. DCB benchmark
```

---

## Setup & Installation

```powershell
# 1. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install package in editable mode with development dependencies
pip install -e ".[dev]"
```

On Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests & Reproducing Plots

```powershell
# Run the full verification test suite (21 tests)
pytest -v

# Run code quality checks
ruff check src tests examples
mypy src

# Reproduce console benchmark and figures
python examples/demo_craig_bampton.py
python examples/plot_craig_bampton.py
python examples/plot_dual_craig_bampton.py
python examples/plot_2d_truss_frame_benchmark.py
```

---

## Roadmap
- [x] Primal FE library (Bars, Euler-Bernoulli & Timoshenko Beams, 2D Trusses, 2D Frames)
- [x] Classical Fixed-Interface Craig-Bampton (CB) reduction & primal coupling
- [x] Free-Interface Dual Craig-Bampton (Rixen DCB & Static MacNeal) with Lagrange multipliers
- [ ] Dual/Mixed FE formulations & Port-Hamiltonian (pH) state-space realizations
- [ ] Structure-preserving Dirac interconnections & passive Model Order Reduction (MOR)
- [ ] Frequency Response Function (FRF) & passivity comparison suite

## References
- R. R. Craig Jr. and M. C. C. Bampton, *"Coupling of Substructures for Dynamic Analyses,"* AIAA Journal, vol. 6, no. 7, pp. 1313–1319, 1968.
- D. J. Rixen, *"A dual Craig–Bampton method for dynamic substructuring,"* Journal of Computational and Applied Mathematics, vol. 168, no. 1–2, pp. 383–391, 2004.
- D. de Klerk, D. J. Rixen, and S. N. Voormeeren, *"General Framework for Dynamic Substructuring: History, Review, and Classification of Techniques,"* AIAA Journal, vol. 46, no. 5, pp. 1169–1181, 2008.
- J. S. Przemieniecki, *Theory of Matrix Structural Analysis*, McGraw-Hill, 1968.
