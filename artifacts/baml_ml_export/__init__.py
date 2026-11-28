"""baml_ml_export: the sklearn -> BAML artifact exporter package.

Domain modules (no version suffixes; schema_version is wire data only):
- common: shared parameter/feature validation helpers
- estimators: terminal estimator exporters + registry
- preprocessors: preprocessing step exporters + registry (incl. ColumnTransformer)
- type_inference: deterministic (width, column_kinds, feature_names_out) propagation
- registry: explicit dispatch tables aggregating preprocessors + estimators
- pipeline: canonical schema-3 pipeline export API
- legacy: frozen schema 1 & 2 exporter
"""
from .common import _finite, _model_id, _check_features, _check_pipeline_names, _resolve_columns
from .registry import (
    export_preprocessor,
    export_estimator,
    preprocessor_exporter_for,
    estimator_exporter_for,
    PREPROCESSOR_EXPORTERS,
    ESTIMATOR_EXPORTERS,
    PREPROCESSOR_REGISTRY,
    ESTIMATOR_REGISTRY,
    EXPORTER_REGISTRY,
)
from .type_inference import infer_input_kinds, output_names
from .pipeline import export_artifact, write_artifact_json
from .legacy import export_pipeline, write_artifact

__all__ = [
    "export_artifact",
    "write_artifact_json",
    "export_pipeline",
    "write_artifact",
    "export_preprocessor",
    "export_estimator",
    "preprocessor_exporter_for",
    "estimator_exporter_for",
    "infer_input_kinds",
    "output_names",
    "PREPROCESSOR_EXPORTERS",
    "ESTIMATOR_EXPORTERS",
    "PREPROCESSOR_REGISTRY",
    "ESTIMATOR_REGISTRY",
    "EXPORTER_REGISTRY",
]
