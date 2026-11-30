"""Terminal estimator exporters: kind tag + typed state payload."""
import numpy as np
from scipy.sparse import issparse
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    SGDClassifier,
    SGDRegressor,
)
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier, DecisionTreeRegressor, ExtraTreeRegressor
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, ExtraTreesRegressor, RandomForestRegressor

from .common import _finite


def _integer_classes(model, min_count=1):
    labels = np.asarray(model.classes_)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or len(labels) < min_count:
        raise ValueError("only integer classes supported")
    classes = [int(x) for x in labels]
    if any(x < -(2**63) or x >= 2**63 for x in classes) or classes != sorted(set(classes)):
        raise ValueError("invalid class order/range")
    return classes


def _classes(model, min_count=1):
    """Sorted unique integer or UTF-8 string class labels.

    Mixed-type, boolean/float, empty, duplicate or unsorted class arrays are
    rejected; string classes must be strictly ascending lexicographically.
    """
    labels = np.asarray(model.classes_)
    if labels.ndim != 1 or len(labels) < min_count:
        raise ValueError("invalid classes")
    if labels.dtype.kind in "iu":
        classes = [int(x) for x in labels]
        if any(x < -(2**63) or x >= 2**63 for x in classes) or classes != sorted(set(classes)):
            raise ValueError("invalid class order/range")
        return classes
    if labels.dtype.kind in "OUS":
        classes = labels.tolist()
        if any(not isinstance(v, str) for v in classes):
            raise ValueError("mixed-type class labels")
        if classes != sorted(set(classes)):
            raise ValueError("invalid string class order")
        return classes
    raise ValueError("only integer or string classes supported")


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
    if issparse(model.coef_) or issparse(model.intercept_):
        raise ValueError("sparse linear weights are not supported")
    coef = np.asarray(model.coef_)
    intercept = np.asarray(model.intercept_, dtype=np.float64)
    if coef.ndim != 1 or intercept.shape not in ((), (1,)):
        raise ValueError("only single-output linear regression supported")
    return dict(
        kind="linear",
        n_features_in=n,
        state=dict(weights=[_finite(coef, (n,))],
                   intercepts=[_finite(intercept.reshape(()), ())]),
    )


def _export_logistic(model, n):
    if model.solver == "liblinear" or getattr(model, "multi_class", None) == "ovr":
        raise ValueError("unsupported OvR/logistic solver")
    classes = _classes(model, min_count=2)
    if np.any(np.asarray(model.n_iter_) >= model.max_iter):
        raise ValueError("fit may not have converged")
    kind = "logistic_binary" if len(classes) == 2 else "logistic_multinomial"
    k = 1 if len(classes) == 2 else len(classes)
    if len(classes) == 2 and getattr(model, "multi_class", None) == "multinomial":
        raise ValueError("legacy binary multinomial semantics unsupported")
    return dict(
        kind=kind,
        n_features_in=n,
        state=dict(weights=_finite(model.coef_, (k, n)),
                   intercepts=_finite(model.intercept_, (k,)),
                   classes=classes),
    )


def _export_decision_tree(model, n):
    if model.n_outputs_ != 1:
        raise ValueError("only single-output classification trees supported")
    classes = _classes(model)
    return dict(
        kind="decision_tree_classifier",
        n_features_in=n,
        state=dict(classes=classes, nodes=_tree_nodes(model.tree_, len(classes))),
    )


def _export_sgd_classifier(model, n):
    if model.loss != "log_loss":
        raise ValueError("only SGDClassifier with loss=log_loss is supported")
    classes = _integer_classes(model, min_count=2)
    if np.any(np.asarray(model.n_iter_) >= model.max_iter):
        raise ValueError("fit may not have converged")
    if issparse(model.coef_) or issparse(model.intercept_):
        raise ValueError("sparse logistic weights are not supported")
    kind = "logistic_binary" if len(classes) == 2 else "logistic_multinomial"
    k = 1 if len(classes) == 2 else len(classes)
    return dict(
        kind=kind,
        n_features_in=n,
        state=dict(weights=_finite(model.coef_, (k, n)),
                   intercepts=_finite(model.intercept_, (k,)),
                   classes=classes),
    )


def _export_forest(model, n, base_type):
    if model.n_outputs_ != 1:
        raise ValueError("only single-output forests supported")
    classes = _classes(model)
    if len(model.estimators_) < 1:
        raise ValueError("fitted forest has no estimators")
    trees = []
    for est in model.estimators_:
        if type(est) is not base_type or est.n_outputs_ != 1:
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
        state=dict(classes=classes, trees=trees),
    )


def _export_random_forest(model, n):
    return _export_forest(model, n, DecisionTreeClassifier)


def _export_extra_trees(model, n):
    return _export_forest(model, n, ExtraTreeClassifier)


def _tree_reg_nodes(tree):
    """Flat regression-tree node array: scalar finite leaf value per leaf."""
    if tree.value.shape[1:] != (1, 1):
        raise ValueError("only single-output regression trees supported")
    nodes = []
    for i in range(tree.node_count):
        left, right = int(tree.children_left[i]), int(tree.children_right[i])
        leaf = left == right == -1
        value = float(tree.value[i, 0, 0]) if leaf else 0.0
        if leaf and not np.isfinite(value):
            raise ValueError("nonfinite leaf value")
        threshold = float(tree.threshold[i])
        if not np.isfinite(threshold):
            raise ValueError("nonfinite split threshold")
        nodes.append(dict(left=left, right=right, feature=int(tree.feature[i]),
                          threshold=threshold, value=value))
    return nodes


def _export_tree_regressor(model, n):
    if model.n_outputs_ != 1:
        raise ValueError("only single-output regression trees supported")
    return dict(
        kind="decision_tree_regressor",
        n_features_in=n,
        state=dict(nodes=_tree_reg_nodes(model.tree_)),
    )


def _export_forest_regressor(model, n, base_type):
    if model.n_outputs_ != 1:
        raise ValueError("only single-output forests supported")
    if len(model.estimators_) < 1:
        raise ValueError("fitted forest has no estimators")
    trees = []
    for est in model.estimators_:
        if type(est) is not base_type or est.n_outputs_ != 1:
            raise ValueError("unsupported forest base estimator")
        if est.n_features_in_ != n or est.tree_.n_features != n:
            raise ValueError("unsupported dimensionality change")
        if est.tree_.value.shape != (est.tree_.node_count, 1, 1):
            raise ValueError("base estimator leaf dimensions differ from the forest")
        trees.append(dict(n_features=n, nodes=_tree_reg_nodes(est.tree_)))
    return dict(
        kind="random_forest_regressor",
        n_features_in=n,
        state=dict(trees=trees),
    )


def _export_random_forest_regressor(model, n):
    return _export_forest_regressor(model, n, DecisionTreeRegressor)


def _export_extra_trees_regressor(model, n):
    return _export_forest_regressor(model, n, ExtraTreeRegressor)


# Explicit terminal-estimator dispatch registry: type -> exporter.
ESTIMATOR_EXPORTERS = {
    LinearRegression: _export_linear,
    Ridge: _export_linear,
    Lasso: _export_linear,
    ElasticNet: _export_linear,
    SGDRegressor: _export_linear,
    HuberRegressor: _export_linear,
    LinearSVR: _export_linear,
    LogisticRegression: _export_logistic,
    SGDClassifier: _export_sgd_classifier,
    DecisionTreeClassifier: _export_decision_tree,
    RandomForestClassifier: _export_random_forest,
    ExtraTreesClassifier: _export_extra_trees,
    DecisionTreeRegressor: _export_tree_regressor,
    RandomForestRegressor: _export_random_forest_regressor,
    ExtraTreesRegressor: _export_extra_trees_regressor,
}


def export_estimator(model, n):
    """Export the terminal estimator of the versionless typed pipeline."""
    if model.n_features_in_ != n:
        raise ValueError("unsupported dimensionality change")
    exporter = ESTIMATOR_EXPORTERS.get(type(model))
    if exporter is None:
        raise ValueError("unsupported estimator")
    return exporter(model, n)
