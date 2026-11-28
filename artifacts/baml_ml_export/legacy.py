"""Frozen schema 1 & 2 exporter (legacy wire contract, do not extend).

Kept verbatim for backward compatibility: exactly three steps (mean
SimpleImputer, StandardScaler, supported estimator); trees export as
schema_version = 2, linear/logistic as schema_version = 1. New pipelines must
use the canonical schema-3 API in pipeline.py.
"""
import json
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from .common import _finite, _model_id, _check_features, _check_pipeline_names
from .estimators import _export_logistic, _integer_classes, _tree_nodes


def export_pipeline(pipeline, features):
    if type(pipeline) is not Pipeline or len(pipeline.steps) != 3:
        raise ValueError("expected exactly imputer, scaler, estimator")
    imp, scale, model = [step for _, step in pipeline.steps]
    if type(imp) is not SimpleImputer or imp.strategy != "mean" or imp.add_indicator or not np.isscalar(imp.missing_values) or not np.isnan(imp.missing_values):
        raise ValueError("unsupported imputer")
    if type(scale) is not StandardScaler or not scale.with_mean or not scale.with_std:
        raise ValueError("unsupported scaler")
    if type(model) not in (LinearRegression, LogisticRegression, DecisionTreeClassifier):
        raise ValueError("unsupported estimator")
    for step in (imp, scale, model):
        check_is_fitted(step)
    features, n = _check_features(features)
    _check_pipeline_names(pipeline, features)
    if any(step.n_features_in_ != n for step in (imp, scale, model)):
        raise ValueError("unsupported dimensionality change")
    means = _finite(imp.statistics_, (n,))
    sm = _finite(scale.mean_, (n,))
    ss = _finite(scale.scale_, (n,))
    if min(ss) <= 0:
        raise ValueError("nonpositive scale")
    classes = []
    if type(model) is LinearRegression:
        kind = "linear"
        weights = [_finite(model.coef_, (n,))]
        intercepts = [_finite(np.asarray(model.intercept_), ())]
    elif type(model) is DecisionTreeClassifier:
        if model.n_outputs_ != 1:
            raise ValueError("only single-output classification trees supported")
        classes = _integer_classes(model)
        nodes = _tree_nodes(model.tree_, len(classes))
        a = dict(schema_version=2, source="scikit-learn", source_version=sklearn.__version__,
                 features=features, imputer_kind="mean", scaler_kind="standard",
                 estimator_kind="decision_tree_classifier", imputer_means=means, scaler_means=sm,
                 scaler_scales=ss, classes=classes, nodes=nodes)
        a["model_id"] = _model_id(a)
        return a
    else:
        est = _export_logistic(model, n)
        kind = est["kind"]
        classes = est["classes"]
        weights = est["weights"]
        intercepts = est["intercepts"]
    a = dict(schema_version=1, source="scikit-learn", source_version=sklearn.__version__,
             features=features, imputer_kind="mean", scaler_kind="standard",
             estimator_kind=kind, imputer_means=means, scaler_means=sm,
             scaler_scales=ss, weights=weights, intercepts=intercepts, classes=classes)
    a["model_id"] = _model_id(a)
    return a


def write_artifact(pipeline, features, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(export_pipeline(pipeline, features), f, indent=2, allow_nan=False)
        f.write("\n")
