"""Terminal estimator exporters for the BAML artifact contract."""
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from .common import _finite


def _integer_classes(model, min_count=1):
    labels = np.asarray(model.classes_)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or len(labels) < min_count:
        raise ValueError("only integer classes supported")
    classes = [int(x) for x in labels]
    if any(x < -(2**63) or x >= 2**63 for x in classes) or classes != sorted(set(classes)):
        raise ValueError("invalid class order/range")
    return classes


def _tree_nodes(tree, n_classes):
    nodes = []
    for i in range(tree.node_count):
        left, right = int(tree.children_left[i]), int(tree.children_right[i])
        leaf = left == right == -1
        probs = _finite(tree.value[i, 0], (n_classes,)) if leaf else []
        if leaf and (min(probs) < 0 or max(probs) > 1 or abs(sum(probs)-1) > 1e-12):
            raise ValueError("unsupported leaf probabilities")
        threshold = float(tree.threshold[i])
        if not np.isfinite(threshold):
            raise ValueError("nonfinite split threshold")
        nodes.append(dict(left=left, right=right, feature=int(tree.feature[i]), threshold=threshold, probabilities=probs))
    return nodes


def _export_linear(model, n):
    if np.asarray(model.coef_).ndim != 1:
        raise ValueError("only single-output linear regression supported")
    return dict(
        kind="linear",
        n_features_in=n,
        weights=[_finite(model.coef_, (n,))],
        intercepts=[_finite(np.asarray(model.intercept_, dtype=np.float64), ())],
        classes=[],
        nodes=[],
        trees=[],
    )


def _export_logistic(model, n):
    if model.solver == "liblinear" or getattr(model, "multi_class", None) == "ovr":
        raise ValueError("unsupported OvR/logistic solver")
    classes = _integer_classes(model, min_count=2)
    if np.any(np.asarray(model.n_iter_) >= model.max_iter):
        raise ValueError("fit may not have converged")
    kind = "logistic_binary" if len(classes) == 2 else "logistic_multinomial"
    k = 1 if len(classes) == 2 else len(classes)
    if len(classes) == 2 and getattr(model, "multi_class", None) == "multinomial":
        raise ValueError("legacy binary multinomial semantics unsupported")
    return dict(
        kind=kind,
        n_features_in=n,
        weights=_finite(model.coef_, (k, n)),
        intercepts=_finite(model.intercept_, (k,)),
        classes=classes,
        nodes=[],
        trees=[],
    )


def _export_decision_tree(model, n):
    if model.n_outputs_ != 1:
        raise ValueError("only single-output classification trees supported")
    classes = _integer_classes(model)
    return dict(
        kind="decision_tree_classifier",
        n_features_in=n,
        weights=[],
        intercepts=[],
        classes=classes,
        nodes=_tree_nodes(model.tree_, len(classes)),
        trees=[],
    )


def _export_random_forest(model, n):
    if model.n_outputs_ != 1:
        raise ValueError("only single-output forests supported")
    classes = _integer_classes(model)
    if len(model.estimators_) < 1:
        raise ValueError("fitted forest has no estimators")
    trees = []
    for est in model.estimators_:
        if type(est) is not DecisionTreeClassifier or est.n_outputs_ != 1:
            raise ValueError("unsupported forest base estimator")
        if est.n_features_in_ != n or est.tree_.n_features != n:
            raise ValueError("unsupported dimensionality change")
        # sklearn fits forest trees on class indices 0..K-1, so every leaf
        # vector is already aligned with the sorted forest classes.
        if [int(c) for c in np.asarray(est.classes_)] != list(range(len(classes))):
            raise ValueError("base estimator classes differ from the forest")
        if est.tree_.value.shape != (est.tree_.node_count, 1, len(classes)):
            raise ValueError("base estimator leaf dimensions differ from the forest")
        trees.append(dict(n_features=n, classes=classes,
                          nodes=_tree_nodes(est.tree_, len(classes))))
    return dict(
        kind="random_forest_classifier",
        n_features_in=n,
        weights=[],
        intercepts=[],
        classes=classes,
        nodes=[],
        trees=trees,
    )


# Explicit terminal-estimator dispatch registry: type -> exporter.
ESTIMATOR_EXPORTERS = {
    LinearRegression: _export_linear,
    LogisticRegression: _export_logistic,
    DecisionTreeClassifier: _export_decision_tree,
    RandomForestClassifier: _export_random_forest,
}


def export_estimator(model, n):
    """Export the terminal estimator of a schema v3 pipeline."""
    if model.n_features_in_ != n:
        raise ValueError("unsupported dimensionality change")
    exporter = ESTIMATOR_EXPORTERS.get(type(model))
    if exporter is None:
        raise ValueError("unsupported estimator")
    return exporter(model, n)
