"""Backward-compatible facade over the baml_ml_export exporter package.

Canonical versionless API (emits schema_version = 3 wire artifacts):
    export_artifact(pipeline, features, input_kinds=None)
    write_artifact_json(pipeline, features, path, input_kinds=None)

Backward-compatible aliases kept for existing callers and CI jobs:
    export_pipeline_v3 = export_artifact
    write_artifact_v3 = write_artifact_json
    export_pipeline / write_artifact (frozen schema 1 & 2 contract)

The domain logic lives in the baml_ml_export package next to this file; see
artifacts/README.md for the contract and docs/architecture/OVERVIEW.md for
the exporter's place in the system.
"""
if __package__:
    from . import baml_ml_export as _exporter
else:
    import baml_ml_export as _exporter

export_artifact = _exporter.export_artifact
write_artifact_json = _exporter.write_artifact_json
export_pipeline = _exporter.export_pipeline
write_artifact = _exporter.write_artifact
export_preprocessor = _exporter.export_preprocessor
export_estimator = _exporter.export_estimator
infer_input_kinds = _exporter.infer_input_kinds
output_names = _exporter.output_names
PREPROCESSOR_EXPORTERS = _exporter.PREPROCESSOR_EXPORTERS
ESTIMATOR_EXPORTERS = _exporter.ESTIMATOR_EXPORTERS
_finite = _exporter._finite
_model_id = _exporter._model_id
_check_features = _exporter._check_features
_check_pipeline_names = _exporter._check_pipeline_names
_resolve_columns = _exporter._resolve_columns

export_pipeline_v3 = export_artifact
write_artifact_v3 = write_artifact_json
_infer_input_kinds = infer_input_kinds
_output_names = output_names

__all__ = [
    "export_artifact",
    "write_artifact_json",
    "export_pipeline",
    "write_artifact",
    "export_pipeline_v3",
    "write_artifact_v3",
    "export_preprocessor",
    "export_estimator",
    "infer_input_kinds",
    "output_names",
    "PREPROCESSOR_EXPORTERS",
    "ESTIMATOR_EXPORTERS",
]
