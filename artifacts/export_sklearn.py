"""Facade over the baml_ml_export exporter package.

Canonical versionless API (emits the single schema-3 wire artifact):
    export_artifact(pipeline, features, input_kinds=None)
    write_artifact_json(pipeline, features, path, input_kinds=None)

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
