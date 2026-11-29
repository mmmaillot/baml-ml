"""baml_ml_export: the sklearn -> BAML artifact exporter package.

Domain modules (no version suffixes; the artifact wire format is versionless):
- common: shared parameter/feature validation helpers
- estimators: terminal estimator exporters + registry
- preprocessors: preprocessing step exporters + registry (incl. ColumnTransformer)
- type_inference: deterministic (width, column_kinds, feature_names_out) propagation
- registry: explicit dispatch tables aggregating preprocessors + estimators
- pipeline: canonical pipeline export API
"""
from .common import _finite, _model_id, _check_features, _check_pipeline_names, _resolve_columns
from .registry import (
    export_preprocessor,
    export_estimator,
    PREPROCESSOR_EXPORTERS,
    ESTIMATOR_EXPORTERS,
)
from .type_inference import infer_input_kinds, output_names
from .pipeline import export_artifact, write_artifact_json

__all__ = [
    "export_artifact",
    "write_artifact_json",
    "export_preprocessor",
    "export_estimator",
    "infer_input_kinds",
    "output_names",
    "PREPROCESSOR_EXPORTERS",
    "ESTIMATOR_EXPORTERS",
]
