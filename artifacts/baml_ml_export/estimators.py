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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.dummy import DummyClassifier, DummyRegressor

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


# Provably constant init strategies. sklearn 1.8.0 _init_raw_predictions uses
# init.predict_proba for log_loss and init.predict for squared_error.
# DummyClassifier(strategy="stratified") draws a random one-hot per row, so
# only the strategies whose predict_proba is identical on every row are
# provably constant. Exact types only: isinstance would admit subclasses with
# arbitrary behavior.
_GB_CONSTANT_CLASSIFIER_STRATEGIES = ("prior", "most_frequent", "constant", "uniform")
_GB_CONSTANT_REGRESSOR_STRATEGIES = ("mean", "median", "quantile", "constant")


def _gb_raw_init(model, n, raw_width):
    """Constant raw prior, exactly as sklearn 1.8.0 _init_raw_predictions:
    identity link for the regressor prior, logit of the positive-class
    probability for binary log_loss, centered log-priors for multiclass.
    Only provably constant inits are accepted: init="zero", an exact-type
    DummyRegressor, or an exact-type DummyClassifier with a constant
    predict_proba strategy; the prior is cross-checked on two probe rows."""
    if isinstance(model.init_, str):
        if model.init_ != "zero":
            raise ValueError("unsupported init")
        return [0.0] * raw_width
    x0 = np.zeros((1, n), dtype=np.float32)
    x1 = np.full((1, n), 1.5, dtype=np.float32)
    if isinstance(model, GradientBoostingClassifier):
        init = model.init_
        if type(init) is not DummyClassifier:
            raise ValueError("only exact-type constant DummyClassifier/'zero' priors are supported as init")
        if getattr(init, "strategy", None) not in _GB_CONSTANT_CLASSIFIER_STRATEGIES:
            raise ValueError(f"non-constant DummyClassifier strategy {init.strategy!r} is not supported as init")
        p0 = np.asarray(init.predict_proba(x0), dtype=np.float64)
        p1 = np.asarray(init.predict_proba(x1), dtype=np.float64)
        if p0.shape != p1.shape or p0.shape != (1, len(init.classes_)) or not np.array_equal(p0, p1):
            raise ValueError("init prior is not constant across rows")
        p = np.clip(p0[0], np.finfo(np.float64).eps, 1.0 - np.finfo(np.float64).eps)
        if raw_width == 1:
            return [float(np.log(p[1] / (1.0 - p[1])))]
        lp = np.log(p)
        return [float(v) for v in (lp - lp.mean())]
    init = model.init_
    if type(init) is not DummyRegressor:
        raise ValueError("only exact-type constant DummyRegressor/'zero' priors are supported as init")
    if getattr(init, "strategy", None) not in _GB_CONSTANT_REGRESSOR_STRATEGIES:
        raise ValueError(f"unsupported DummyRegressor strategy {init.strategy!r} as init")
    c0 = np.asarray(init.predict(x0), dtype=np.float64).ravel()
    c1 = np.asarray(init.predict(x1), dtype=np.float64).ravel()
    if c0.shape != (1,) or not np.array_equal(c0, c1) or not np.isfinite(c0[0]):
        raise ValueError("non-constant or non-finite init prior")
    return [float(c0[0])]


def _gb_stage_trees(model, n, raw_width):
    stages = model.estimators_
    if stages.ndim != 2 or stages.shape[0] < 1 or stages.shape[1] != raw_width:
        raise ValueError("unsupported boosting stage layout")
    out = []
    for s in range(stages.shape[0]):
        stage = []
        for j in range(raw_width):
            est = stages[s, j]
            if type(est) is not DecisionTreeRegressor or est.n_features_in_ != n or est.tree_.n_features != n:
                raise ValueError("unsupported boosting stage estimator")
            stage.append(dict(n_features=n, nodes=_tree_reg_nodes(est.tree_)))
        out.append(stage)
    return out


def _gb_learning_rate(model):
    lr = float(model.learning_rate)
    if not np.isfinite(lr) or lr <= 0.0:
        raise ValueError("invalid learning_rate")
    return lr


def _export_gradient_boosting_regressor(model, n):
    if model.loss != "squared_error":
        raise ValueError("only loss='squared_error' is supported")
    stages = _gb_stage_trees(model, n, 1)
    return dict(
        kind="gradient_boosting_regressor",
        n_features_in=n,
        state=dict(
            init=_gb_raw_init(model, n, 1),
            learning_rate=_gb_learning_rate(model),
            stages=[stage[0] for stage in stages],
        ),
    )


def _export_gradient_boosting_classifier(model, n):
    if model.loss != "log_loss":
        raise ValueError("only loss='log_loss' is supported")
    raw_width = 1 if len(model.classes_) == 2 else len(model.classes_)
    return dict(
        kind="gradient_boosting_classifier",
        n_features_in=n,
        state=dict(
            init=_gb_raw_init(model, n, raw_width),
            learning_rate=_gb_learning_rate(model),
            classes=_classes(model),
            stages=_gb_stage_trees(model, n, raw_width),
        ),
    )


def _hist_nodes(pred, n):
    """Flat hist tree node array: float64 num_threshold, per-node NaN routing,
    scalar finite leaf value. Native categorical splits are rejected."""
    nodes = pred.nodes
    if bool(np.asarray(nodes["is_categorical"]).any()):
        raise ValueError("native categorical hist splits are not supported")
    out = []
    count = len(nodes)
    for i in range(count):
        if bool(nodes["is_leaf"][i]):
            v = float(nodes["value"][i])
            if not np.isfinite(v):
                raise ValueError("nonfinite hist leaf value")
            out.append(dict(left=-1, right=-1, feature=-2, threshold=-2.0,
                            missing_go_to_left=False, value=v))
        else:
            t = float(nodes["num_threshold"][i])
            f = int(nodes["feature_idx"][i])
            left, right = int(nodes["left"][i]), int(nodes["right"][i])
            if (not np.isfinite(t) or f < 0 or f >= n or left <= i or right <= i
                    or left == right or left >= count or right >= count):
                raise ValueError("malformed hist split node")
            out.append(dict(left=left, right=right, feature=f, threshold=t,
                            missing_go_to_left=bool(nodes["missing_go_to_left"][i]),
                            value=0.0))
    return out


def _hist_baseline(model, raw_width):
    b = np.asarray(model._baseline_prediction, dtype=np.float64).ravel()
    if b.shape != (raw_width,) or not np.isfinite(b).all():
        raise ValueError("invalid hist baseline prediction")
    return [float(v) for v in b]


def _hist_stage_trees(model, n, raw_width):
    stages = model._predictors
    if len(stages) < 1:
        raise ValueError("no hist boosting stages")
    out = []
    for stage in stages:
        if len(stage) != raw_width:
            raise ValueError("unsupported hist stage layout")
        out.append([dict(n_features=n, nodes=_hist_nodes(p, n)) for p in stage])
    return out


def _hist_common_checks(model):
    if getattr(model, "interaction_cst", None) is not None:
        raise ValueError("interaction constraints are not supported")
    if bool(np.asarray(model._bin_mapper.is_categorical_).any()):
        raise ValueError("native categorical hist features are not supported")


def _export_hist_gradient_boosting_regressor(model, n):
    if model.loss != "squared_error":
        raise ValueError("only loss='squared_error' is supported")
    _hist_common_checks(model)
    stages = _hist_stage_trees(model, n, 1)
    return dict(
        kind="hist_gradient_boosting_regressor",
        n_features_in=n,
        state=dict(baseline=_hist_baseline(model, 1), stages=[s[0] for s in stages]),
    )


def _export_hist_gradient_boosting_classifier(model, n):
    if model.loss != "log_loss":
        raise ValueError("only loss='log_loss' is supported")
    _hist_common_checks(model)
    raw_width = 1 if len(model.classes_) == 2 else len(model.classes_)
    return dict(
        kind="hist_gradient_boosting_classifier",
        n_features_in=n,
        state=dict(
            baseline=_hist_baseline(model, raw_width),
            classes=_classes(model),
            stages=_hist_stage_trees(model, n, raw_width),
        ),
    )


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
    GradientBoostingRegressor: _export_gradient_boosting_regressor,
    GradientBoostingClassifier: _export_gradient_boosting_classifier,
    HistGradientBoostingRegressor: _export_hist_gradient_boosting_regressor,
    HistGradientBoostingClassifier: _export_hist_gradient_boosting_classifier,
}


def export_estimator(model, n):
    """Export the terminal estimator of the versionless typed pipeline."""
    if model.n_features_in_ != n:
        raise ValueError("unsupported dimensionality change")
    exporter = ESTIMATOR_EXPORTERS.get(type(model))
    if exporter is None:
        raise ValueError("unsupported estimator")
    return exporter(model, n)
