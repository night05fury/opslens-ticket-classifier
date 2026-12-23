"""OpsLens IT ticket routing package."""

from opslens.classifier import (
    FeatureSignal,
    ModelMetadata,
    PredictionResult,
    extract_model_metadata,
    load_pipeline,
    predict_batch,
    predict_ticket,
)
from opslens.evaluation import (
    BENCHMARK_SUMMARY,
    DATASET_SUMMARY,
    EXAMPLES,
    MODEL_COMPARISON,
    PER_CLASS_METRICS,
    SAMPLE_BATCH_TICKETS,
    TEAMS,
    TEAM_DETAILS,
    get_sample_batch_dataframe,
)

__all__ = [
    "BENCHMARK_SUMMARY",
    "DATASET_SUMMARY",
    "EXAMPLES",
    "FeatureSignal",
    "MODEL_COMPARISON",
    "ModelMetadata",
    "PER_CLASS_METRICS",
    "PredictionResult",
    "SAMPLE_BATCH_TICKETS",
    "TEAMS",
    "TEAM_DETAILS",
    "extract_model_metadata",
    "get_sample_batch_dataframe",
    "load_pipeline",
    "predict_batch",
    "predict_ticket",
]
