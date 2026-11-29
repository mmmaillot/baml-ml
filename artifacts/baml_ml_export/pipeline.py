"""Canonical versionless pipeline export with typed operators.

`export_artifact` / `write_artifact_json` are the primary recommended API;
the artifact wire format carries no version field (single-format 0.x policy).
"""
import json
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .common import _model_id, _check_features, _check_pipeline_names
from .registry import export_preprocessor, export_estimator
from .type_inference import infer_input_kinds, output_names


def export_artifact(pipeline, features, input_kinds=None):
    """Export an arbitrary-length sklearn Pipeline into the versionless
    canonical artifact (typed kind + state operators).

    The last step must be a supported estimator; all preceding steps must be
    supported dense preprocessors. Dimensionality is validated along the
    whole chain and unsupported variants are rejected, never approximated.
    """
    if type(pipeline) is not Pipeline:
        raise ValueError("expected a sklearn Pipeline")
    steps = [step for _, step in pipeline.steps]
    if not steps:
        raise ValueError("empty pipeline")
    pre, est = steps[:-1], steps[-1]
    for step in steps:
        check_is_fitted(step)
    features, n = _check_features(features)
    _check_pipeline_names(pipeline, features)
    if input_kinds is None:
        input_kinds = infer_input_kinds(pre, n, features)
    input_kinds = list(input_kinds)
    if len(input_kinds) != n or any(k not in ("numeric", "categorical") for k in input_kinds):
        raise ValueError("invalid input kinds")
    width = n
    col_kinds = list(input_kinds)
    step_dicts = []
    current_names = features
    for step in pre:
        d, width, col_kinds = export_preprocessor(step, width, col_kinds, current_names)
        step_dicts.append(d)
        # Propagate the actual output feature names so later named selectors
        # resolve against the real post-transformation column order.
        current_names = output_names(step, current_names, width)
    if any(k != "numeric" for k in col_kinds):
        raise ValueError("terminal estimator input is not numeric")
    estimator = export_estimator(est, width)
    a = dict(source="scikit-learn", source_version=sklearn.__version__,
             features=features, input_kinds=input_kinds, steps=step_dicts, estimator=estimator)
    a["model_id"] = _model_id(a)
    return a


def write_artifact_json(pipeline, features, path, input_kinds=None):
    """Export a pipeline and write the versionless artifact JSON to `path`."""
    artifact = export_artifact(pipeline, features, input_kinds)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2, allow_nan=False)
        f.write("\n")
