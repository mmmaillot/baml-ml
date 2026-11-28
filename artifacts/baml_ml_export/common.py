"""Shared parameter and feature validation helpers for the exporter."""
import hashlib
import json
import numpy as np


def _finite(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError("expected finite float64 parameters with exact dimensions")
    return a.tolist()


def _model_id(a):
    return hashlib.sha256(json.dumps(a, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _check_features(features):
    features = list(features)
    n = len(features)
    if not n or any(not isinstance(f, str) or not f for f in features) or len(set(features)) != n:
        raise ValueError("invalid feature names")
    return features, n


def _check_pipeline_names(pipeline, features):
    if hasattr(pipeline, "feature_names_in_") and list(pipeline.feature_names_in_) != features:
        raise ValueError("feature order differs from fitted pipeline")


def _resolve_columns(cols, width, features):
    """Resolve explicit integer or string column selectors to indices.

    String selectors resolve against `features`, which must be the actual
    output names of the preceding step in the chain (propagated by the
    caller); None means names are unknown and named selectors are rejected.
    """
    if isinstance(cols, (list, tuple, np.ndarray)) and not callable(cols):
        arr = list(cols)
        if arr and all(isinstance(c, (int, np.integer)) and not isinstance(c, bool) for c in arr):
            out = [int(c) for c in arr]
        elif arr and all(isinstance(c, str) for c in arr):
            if features is None:
                raise ValueError("named column selectors require known output feature names")
            if any(c not in features for c in arr):
                raise ValueError("unknown column name selector")
            out = [features.index(c) for c in arr]
        else:
            raise ValueError("unsupported column selector")
        if any(c < 0 or c >= width for c in out):
            raise ValueError("column index out of range")
        return out
    raise ValueError("runtime column selectors unsupported")
