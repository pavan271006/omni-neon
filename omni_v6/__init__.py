"""Omni-Neon V6 — Clean, Minimal, Universal Hardware-Adaptive Tabular ML Engine."""
from .distill import fit_gear_distilled_student, generate_gear_synthetic_queries, predict_gear_student
from .estimator import predict_v6_deployed, run_v6_oof_pipeline
from .features import (
    UniversalSchemaCleaner,
    apply_autofe_gated,
    build_gm_features,
    encode_numeric_freq,
)
from .hardware import HardwareSpec, RunPlan, describe_plan, make_run_plan, probe_hardware
from .integrity import (
    COMMERCIAL_ALLOWED_MODELS,
    RESEARCH_ONLY_MODELS,
    detect_structure_columns,
    is_model_allowed,
    make_cv_splits,
    offline_guard,
    parse_time_order,
)
from .relational import add_causal_time_features, join_relational_tables, select_auto_causal_ts_features
from .survival import harrell_c_index, predict_v6_survival_deployed, run_v6_survival_pipeline

__version__ = "6.0.0"
__all__ = [
    "__version__",
    "run_v6_oof_pipeline",
    "predict_v6_deployed",
    "fit_gear_distilled_student",
    "generate_gear_synthetic_queries",
    "predict_gear_student",
    "run_v6_survival_pipeline",
    "predict_v6_survival_deployed",
    "harrell_c_index",
    "join_relational_tables",
    "add_causal_time_features",
    "select_auto_causal_ts_features",
    "apply_autofe_gated",
    "HardwareSpec",
    "RunPlan",
    "probe_hardware",
    "make_run_plan",
    "describe_plan",
    "UniversalSchemaCleaner",
    "build_gm_features",
    "encode_numeric_freq",
    "COMMERCIAL_ALLOWED_MODELS",
    "RESEARCH_ONLY_MODELS",
    "is_model_allowed",
    "detect_structure_columns",
    "make_cv_splits",
    "parse_time_order",
    "offline_guard",
]
