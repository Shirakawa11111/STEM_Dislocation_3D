"""Continuous 3D curve-network solver and its blind validation harness."""

from .anonymous_fragment_detector import (  # noqa: F401
    AnonymousFragmentDetectorResult,
    extract_anonymous_fragments,
)
from .association_ambiguity import (  # noqa: F401
    PathAlternativeDifference,
    assignment_signature_sha256,
    compare_assignment_alternatives,
    compare_path_alternatives,
)
from .candidate_roi import (  # noqa: F401
    CandidateROIConfig,
    CandidateROIResult,
    build_candidate_roi,
)
from .cross_view_component_association import (  # noqa: F401
    ComponentObservation,
    ComponentTrack,
    CrossViewAssociationConfig,
    CrossViewAssociationResult,
    associate_components_k_best,
)
from .crystallographic_prior import (  # noqa: F401
    DislocationBasisColumn,
    NyeDecompositionResult,
    SlipSystem,
    SlipSystemCandidate,
    bcc_slip_systems,
    build_edge_screw_basis,
    decompose_nye_tensor,
    fcc_slip_systems,
    lift_projected_direction_to_plane,
    nye_tensor_from_densities,
    rank_slip_systems,
)
from .endpoint_observability import (  # noqa: F401
    AMBIGUOUS_PERIODIC,
    FAILED_OPEN,
    assess_endpoint_observability,
)
from .endpoint_observability import (
    PASS as ENDPOINT_OBSERVABILITY_PASS,
)
from .evidence_adapter import (  # noqa: F401
    extract_fragment_graph_from_evidence,
)
from .evidence_refinement import (  # noqa: F401
    EvidenceRefinementConfig,
    refine_selected_assignment_evidence,
)
from .forward_library_evidence import (  # noqa: F401
    CandidateEvidenceScore,
    ForwardEvidenceGateConfig,
    ForwardLibraryEvidenceDecision,
    ViewEvidenceScore,
    evaluate_forward_library,
    score_forward_candidate,
)
from .fragment_extraction import (  # noqa: F401
    ApparentNode,
    FragmentExtractionConfig,
    FragmentExtractionResult,
    extract_fragment_graph,
    extract_fragment_graphs,
    render_extraction_overlay,
    save_extraction_diagnostics,
)
from .fragment_proposals import (  # noqa: F401
    BranchSupport,
    CrossingPairingCandidate,
    CurveProposal,
    FragmentProposalConfig,
    FragmentProposalResult,
    propose_curves_from_fragments,
    score_branch_support_multiview,
)
from .image_evidence import (  # noqa: F401
    EvidenceComponent,
    RawImageEvidenceConfig,
    RawImageEvidenceResult,
    build_raw_image_evidence,
)
from .junction_validation import (  # noqa: F401
    JunctionLovoConfig,
    JunctionLovoScore,
    JunctionSplitAudit,
    JunctionSplitConfig,
    JunctionSplitScore,
    PhysicalNodeTargetGroup,
    SplitIncidence,
    audit_shared_junctions,
    audit_shared_junctions_lovo,
    score_split_junctions,
    split_shared_junctions,
)
from .model_selection import (  # noqa: F401
    CandidateScore,
    ControlPointSearchConfig,
    ControlPointSelectionResult,
    EdgeSelection,
    FoldScore,
    analyze_multiview_support,
    choose_one_standard_error,
    select_control_points,
    symmetric_curve_distance,
)
from .overlap_assignment import (  # noqa: F401
    EvidenceState,
    Fragment,
    FragmentConnection,
    FragmentGraph,
    GlobalAssignmentConfig,
    GlobalAssignmentResult,
    KBestPathConfig,
    OSMV1Config,
    OSMV1Result,
    PathCandidate,
    PathFamily,
    PathStep,
    apply_assignment_to_graph,
    canonicalize_equivalent_path_families,
    collect_overlap_cell_probabilities,
    fit_osm_cgi_v1,
    fragment_graphs_from_assigned_observations,
    generate_k_best_monotone_paths,
    generate_path_families,
    inject_continued_path_candidate,
    load_fragment_graphs,
    load_path_families,
    path_family_from_dict,
    rescore_path_candidate,
    save_fragment_graphs,
    save_path_families,
    solve_global_capacity_assignment,
)
from .path_pool_closure import (  # noqa: F401
    NestedPathPoolLevel,
    NestedPathPoolResult,
    PathPoolClosureConfig,
    PathPoolClosureResult,
    PathPoolClosureStep,
    audit_adaptive_path_pool,
    classify_path_pool_closure,
    expand_truncated_path_families,
    generate_nested_path_pools,
)
from .periodic_refinement import (  # noqa: F401
    PeriodicGCVCandidate,
    PeriodicGCVConfig,
    PeriodicGCVResult,
    fit_periodic_spline_gcv,
    project_points_to_plane,
    triangulate_periodic_assignment_points,
)
from .physical_defects import (  # noqa: F401
    GEOMETRY_SCHEMA,
    PHYSICAL_SCHEMA,
    EdgePhysicalAudit,
    NodePhysicalAudit,
    PhysicalDefectAudit,
    PhysicalIssue,
    PhysicalValidationConfig,
    save_physical_defect_audit,
    validate_physical_defect_config,
)
from .physical_networks import (  # noqa: F401
    build_confirmation_physical_networks,
    build_development_physical_networks,
    build_v2_confirmation_physical_networks,
    build_v3_confirmation_physical_networks,
    build_v4_confirmation_physical_networks,
)
from .terminal_status import (  # noqa: F401
    AcquisitionStabilityResult,
    TerminalStatusDecision,
    TerminalStatusInput,
    assess_acquisition_stability,
    resolve_terminal_status,
)
from .topology_candidates import (  # noqa: F401
    TopologyCandidate,
    TopologyCandidateConfig,
    propose_topology_candidates,
    topology_diagnostics,
)
from .topology_local_physical_networks import (  # noqa: F401
    build_topology_local_confirmation_physical_networks,
    build_topology_local_development_physical_networks,
)
from .topology_local_targets import (  # noqa: F401
    build_prefrozen_false_junction_targets,
)
from .topology_selection import (  # noqa: F401
    HeldOutNodeValidation,
    TopologyFoldScore,
    TopologyHypothesis,
    TopologyHypothesisScore,
    TopologySelectionConfig,
    TopologySelectionResult,
    apply_topology_candidate,
    generate_topology_hypotheses,
    score_topology_hypothesis,
    select_local_topology,
)
from .v4_geometry import (  # noqa: F401
    V4GeometryResult,
    refine_selected_geometry_v4,
)
