"""Component Mode Synthesis (CMS) benchmark modules."""

from ph_substructuring.cms.craig_bampton import (
    CraigBamptonSubstructure,
    PartitionedMatrices,
    assemble_coupled_craig_bampton,
    compute_craig_bampton_reduction,
    partition_substructure_matrices,
)
from ph_substructuring.cms.dual_cb import (
    DualCraigBamptonAssembly,
    DualCraigBamptonModalResult,
    DualCraigBamptonSubstructure,
    assemble_coupled_dual_craig_bampton,
    build_signed_boolean_matrices,
    compute_dual_craig_bampton_substructure,
    compute_interface_compatibility_error,
    reconstruct_dcb_displacements,
    solve_dual_craig_bampton_modes,
)

__all__ = [
    "PartitionedMatrices",
    "CraigBamptonSubstructure",
    "partition_substructure_matrices",
    "compute_craig_bampton_reduction",
    "assemble_coupled_craig_bampton",
    "DualCraigBamptonSubstructure",
    "DualCraigBamptonAssembly",
    "DualCraigBamptonModalResult",
    "compute_dual_craig_bampton_substructure",
    "build_signed_boolean_matrices",
    "assemble_coupled_dual_craig_bampton",
    "solve_dual_craig_bampton_modes",
    "reconstruct_dcb_displacements",
    "compute_interface_compatibility_error",
]
