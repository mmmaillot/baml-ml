import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from export_sklearn import (
    export_artifact,
    write_artifact_json,
)

folder = Path(sys.argv[1])
frozen = Path(__file__).parent / "fixtures"
reference = json.loads((frozen / "reference.json").read_text())


def assert_close_tree(actual, expected, path=""):
    """Structural equality with numerical tolerance on float leaves."""
    if isinstance(expected, float) or isinstance(actual, float):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), path
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7, err_msg=path)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_close_tree(a, e, f"{path}[{i}]")
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key in expected:
            assert_close_tree(actual[key], expected[key], f"{path}.{key}")
    else:
        assert actual == expected, path


for name in ("iris", "diabetes", "binary"):
    actual = json.loads((folder / (name + ".json")).read_text())
    expected = json.loads((frozen / (name + ".json")).read_text())
    identity = actual.pop("model_id")
    assert identity == hashlib.sha256(json.dumps(actual, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    expected.pop("model_id")
    assert_close_tree(actual, expected)
    obs = json.loads((folder / (name + "_reference.json")).read_text())
    for key in ("imputed", "scaled", "prediction", "probs"):
        if reference[name][key] is not None:
            np.testing.assert_allclose(obs[key], reference[name][key], rtol=1e-5, atol=1e-7)
    clean = json.loads((folder / (name + "_clean.json")).read_text())
    assert clean["estimator"]["kind"] == actual["estimator"]["kind"]
    assert clean["model_id"] != identity

x = np.array([[1.0,2.0],[3.0,4.0],[5.0,7.0]])
y = np.array([1.0,2.0,3.0])
# Unsupported variants are rejected by the canonical exporter, never approximated.
for model, feats in ((make_pipeline(SimpleImputer(),Normalizer(),LinearRegression()).fit(x,y), ["a","b"]),
                     (make_pipeline(SimpleImputer(),StandardScaler(),LinearRegression()).fit(x,y), ["a","a"])):
    try:
        export_artifact(model, feats)
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported pipeline exported")

# Versionless typed-operator contract: arbitrary-length pipelines (0..N
# preprocessing steps), dimension-chain validation and strict rejection of
# unsupported steps.
yc = np.array([0, 1, 0])
v3_cases = [
    (Pipeline([("est", LinearRegression())]).fit(x, y), ["a", "b"], 0),
    (make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)).fit(x, yc), ["a", "b"], 1),
    (make_pipeline(SimpleImputer(), StandardScaler(), DecisionTreeClassifier(random_state=0)).fit(x, yc), ["a", "b"], 2),
    (make_pipeline(SimpleImputer(strategy="median"), LinearRegression()).fit(np.nan_to_num(x), y), ["a", "b"], 1),
]
for model, feats, n_steps in v3_cases:
    a = export_artifact(model, feats)
    assert set(a) == {"source", "source_version", "model_id", "features", "input_kinds", "steps", "estimator"}
    assert len(a["steps"]) == n_steps
    width = len(feats)
    for i, step in enumerate(a["steps"]):
        assert set(step) == {"kind", "n_features_in", "n_features_out", "state"}
        assert step["n_features_in"] == width
        width = step["n_features_out"]
    assert set(a["estimator"]) == {"kind", "n_features_in", "state"}
    assert a["estimator"]["n_features_in"] == width
    assert a["input_kinds"] == ["numeric", "numeric"]
    assert a["model_id"] == hashlib.sha256(json.dumps({k: v for k, v in a.items() if k != "model_id"},
                                                       sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder
from sklearn.svm import SVC
for bad in (make_pipeline(Normalizer(), LinearRegression()),
            make_pipeline(SimpleImputer(), KBinsDiscretizer(), LinearRegression()),
            make_pipeline(SimpleImputer(), StandardScaler(), Normalizer(), LinearRegression()),
            make_pipeline(SimpleImputer(), StandardScaler(), SVC())):
    bad.fit(x, yc)
    try:
        export_artifact(bad, ["a", "b"])
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported v3 pipeline exported")

# #74: extended imputer strategies and dense OneHotEncoder contract.
xcat = np.array([["red", "S"], ["green", "M"], ["blue", "L"], ["red", "M"],
                 ["green", "L"], ["blue", "S"]], dtype=object)
ycat = np.array([0, 1, 0, 1, 1, 0])
for strategy, fill in (("median", None), ("most_frequent", None), ("constant", -1.0)):
    model = make_pipeline(SimpleImputer(strategy=strategy, **({"fill_value": fill} if fill is not None else {})),
                          StandardScaler(), LogisticRegression(max_iter=300))
    model.fit(np.nan_to_num(x), yc)
    a = export_artifact(model, ["a", "b"])
    assert a["steps"][0]["state"]["strategy"] == strategy and a["steps"][0]["state"]["value_kind"] == "numeric"
strimp = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(sparse_output=False),
                       LogisticRegression(max_iter=300)).fit(xcat, ycat)
a = export_artifact(strimp, ["c", "s"])
assert a["input_kinds"] == ["categorical", "categorical"]
assert a["steps"][0]["state"]["value_kind"] == "string"
assert a["steps"][1]["kind"] == "one_hot_encoder" and a["steps"][1]["n_features_out"] == 6
assert a["estimator"]["n_features_in"] == 6
for drop in (None, "first", "if_binary"):
    a = export_artifact(make_pipeline(OneHotEncoder(drop=drop, sparse_output=False),
                                          LogisticRegression(max_iter=300)).fit(xcat, ycat), ["c", "s"])
    expected = 4 if drop == "first" else 6  # first drops one category per column; no binary column here
    assert a["steps"][0]["n_features_out"] == expected
for kwargs in (dict(sparse_output=True),  # sparse-only configuration
               dict(sparse_output=False, min_frequency=2),
               dict(sparse_output=False, max_categories=1),
               dict(sparse_output=False, drop="last"),
               dict(sparse_output=False, handle_unknown="infrequent_if_exist")):
    try:
        model = make_pipeline(OneHotEncoder(**kwargs), LogisticRegression(max_iter=300)).fit(xcat, ycat)
        export_artifact(model, ["c", "s"])
    except (ValueError, TypeError):
        pass
    else:
        raise AssertionError("unsupported one-hot encoder exported")
# One-hot on numeric input columns is rejected.
try:
    export_artifact(make_pipeline(OneHotEncoder(sparse_output=False),
                                     LogisticRegression(max_iter=300)).fit(x, yc), ["a", "b"])
except ValueError:
    pass
else:
    raise AssertionError("one-hot on numeric input exported")

# #75: ColumnTransformer with heterogeneous branches, remainder resolution
# and strict rejection of unsupported configurations.
from sklearn.compose import ColumnTransformer
xh = np.array([[25.0, 50000.0, "paris"], [40.0, 70000.0, "lyon"], [52.0, 30000.0, "berlin"],
               [33.0, 61000.0, "madrid"], [61.0, 45000.0, "paris"], [28.0, 80000.0, "lyon"]], dtype=object)
yh = np.array([0, 1, 1, 0, 1, 1])
ct = ColumnTransformer(
    [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
     ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(sparse_output=False)), [2])],
    remainder="drop")
ct_model = make_pipeline(ct, LogisticRegression(max_iter=1000)).fit(xh, yh)
a = export_artifact(ct_model, ["age", "income", "c"])
assert a["input_kinds"] == ["numeric", "numeric", "categorical"]
step = a["steps"][0]
assert step["kind"] == "column_transformer" and step["n_features_in"] == 3
branches = step["state"]["branches"]
assert [b["name"] for b in branches] == ["num", "cat"]
assert branches[0]["columns"] == [0, 1] and branches[1]["columns"] == [2]
assert branches[1]["steps"][-1]["kind"] == "one_hot_encoder"
assert step["n_features_out"] == a["estimator"]["n_features_in"] == 2 + 4
assert step["state"]["remainder"] == "drop" and step["state"]["remainder_columns"] == []
ct_pt = make_pipeline(ColumnTransformer([("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                                OneHotEncoder(sparse_output=False)), [2])],
                                        remainder="passthrough"),
                      LogisticRegression(max_iter=1000)).fit(xh, yh)
a = export_artifact(ct_pt, ["age", "income", "c"])
assert a["steps"][0]["state"]["remainder_columns"] == [0, 1]
assert a["steps"][0]["n_features_out"] == 4 + 2

def rejects_ct(**kwargs):
    try:
        model = make_pipeline(ColumnTransformer(**kwargs), LogisticRegression(max_iter=1000)).fit(xh, yh)
        export_artifact(model, ["age", "income", "c"])
    except (ValueError, TypeError):
        pass
    else:
        raise AssertionError("unsupported column transformer exported")

rejects_ct(transformers=[("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                OneHotEncoder(sparse_output=True)), [2])],
           remainder="drop", sparse_threshold=1.0)  # sparse output
rejects_ct(transformers=[("n", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
                        ("c", ColumnTransformer([("i", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                                     OneHotEncoder(sparse_output=False)), [0])]), [2])],
           remainder="drop")  # nested CT
rejects_ct(transformers=[("n", make_pipeline(SimpleImputer(), StandardScaler()), lambda X: [0, 1]),
                        ("c", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                             OneHotEncoder(sparse_output=False)), [2])], remainder="drop")  # callable selector
rejects_ct(transformers=[("n", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
                        ("c", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                             OneHotEncoder(sparse_output=False)), [2])],
           remainder="drop", transformer_weights={"n": 2.0})  # transformer_weights

# #76: RandomForestClassifier as a v3 terminal estimator; strict rejection of
# unsupported forest variants.
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
yc3 = np.array([0, 1, 2])
forest = make_pipeline(SimpleImputer(), StandardScaler(),
                       RandomForestClassifier(n_estimators=4, max_depth=2, random_state=42)).fit(x, yc3)
a = export_artifact(forest, ["a", "b"])
assert a["estimator"]["kind"] == "random_forest_classifier"
assert a["estimator"]["state"]["classes"] == [0, 1, 2] and len(a["estimator"]["state"]["trees"]) == 4
for tree in a["estimator"]["state"]["trees"]:
    assert tree["n_features"] == 2 and tree["classes"] == [0, 1, 2]
    for node in tree["nodes"]:
        assert (node["probabilities"] != []) == (node["left"] == -1)
ct_forest = make_pipeline(ColumnTransformer(
    [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
     ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(sparse_output=False)), [2])],
    remainder="drop"),
    RandomForestClassifier(n_estimators=3, max_depth=2, random_state=42)).fit(xh, yh)
a = export_artifact(ct_forest, ["age", "income", "c"])
assert a["estimator"]["kind"] == "random_forest_classifier"
assert a["estimator"]["n_features_in"] == a["steps"][0]["n_features_out"] == 6
multi = make_pipeline(SimpleImputer(), StandardScaler(),
                      RandomForestClassifier(n_estimators=2, random_state=42)).fit(x, np.column_stack([yc3, yc3]))
# RandomForestRegressor is supported since #102 (regression forest kind);
# only the multi-output classifier forest stays rejected here.
for model in (multi,):
    try:
        export_artifact(model, ["a", "b"])
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported forest exported")

# #98: exporter breadth. Ridge/Lasso/ElasticNet/SGDRegressor/HuberRegressor/
# LinearSVR reuse the linear operator, SGDClassifier(loss="log_loss") the
# logistic operators, ExtraTreesClassifier the forest operator.
# Parity fixtures evaluate the exported state against the independent
# scikit-learn 1.8.0 oracle, including inside ColumnTransformer pipelines.
from sklearn.linear_model import (Ridge, Lasso, ElasticNet, SGDRegressor,
                                  HuberRegressor, SGDClassifier)
from sklearn.svm import LinearSVR
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from scipy import sparse as sp


def _preprocessed(pipeline, x):
    if len(pipeline.steps) == 1:
        return np.asarray(x, dtype=np.float64)
    return pipeline[:-1].transform(x)


def _eval_linear_state(state, xt):
    return xt @ np.asarray(state["weights"][0]) + state["intercepts"][0]


def _eval_logistic_state(state, xt, kind):
    w = np.asarray(state["weights"])
    b = np.asarray(state["intercepts"])
    if kind == "logistic_binary":
        z = xt @ w[0] + b[0]
        p = 1.0 / (1.0 + np.exp(-z))
        probs = np.column_stack([1.0 - p, p])
    else:
        scores = xt @ w.T + b
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
    labels = [state["classes"][i] for i in np.argmax(probs, axis=1)]
    return labels, probs


def _eval_tree_nodes(nodes, row):
    i = 0
    while nodes[i]["left"] != -1:
        node = nodes[i]
        i = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
    return np.asarray(nodes[i]["probabilities"])


def _eval_forest_state(state, xt):
    classes = state["classes"]
    probs = np.zeros((len(xt), len(classes)))
    xt32 = xt.astype(np.float32)
    for tree in state["trees"]:
        for r in range(len(xt32)):
            probs[r] += _eval_tree_nodes(tree["nodes"], xt32[r])
    probs /= len(state["trees"])
    labels = [classes[i] for i in np.argmax(probs, axis=1)]
    return labels, probs


def _pred_labels(pipeline, x):
    """sklearn predict labels as plain int or str, matching classes_ dtype."""
    pred = pipeline.predict(x)
    cl = np.asarray(pipeline.classes_)
    if cl.dtype.kind in "OUS":
        return [str(v) for v in pred]
    return [int(v) for v in pred]


def _eval_tree_reg_nodes(nodes, row):
    i = 0
    while nodes[i]["left"] != -1:
        node = nodes[i]
        i = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
    return nodes[i]["value"]


def _eval_tree_reg_state(state, xt):
    xt32 = xt.astype(np.float32)
    return np.array([_eval_tree_reg_nodes(state["nodes"], xt32[r]) for r in range(len(xt32))])


def _eval_forest_reg_state(state, xt):
    xt32 = xt.astype(np.float32)
    acc = np.zeros(len(xt32))
    for tree in state["trees"]:
        for r in range(len(xt32)):
            acc[r] += _eval_tree_reg_nodes(tree["nodes"], xt32[r])
    return acc / len(state["trees"])


def _eval_gb_reg_state(state, xt):
    xt32 = xt.astype(np.float32)
    out = np.full(len(xt32), state["init"][0], dtype=np.float64)
    for stage in state["stages"]:
        for r in range(len(xt32)):
            out[r] = out[r] + state["learning_rate"] * _eval_tree_reg_nodes(stage["nodes"], xt32[r])
    return out


def _eval_gb_cls_state(state, xt):
    xt32 = xt.astype(np.float32)
    w = len(state["init"])
    raw = np.tile(np.asarray(state["init"], dtype=np.float64), (len(xt32), 1))
    for stage in state["stages"]:
        for j, tree in enumerate(stage):
            for r in range(len(xt32)):
                raw[r, j] = raw[r, j] + state["learning_rate"] * _eval_tree_reg_nodes(tree["nodes"], xt32[r])
    if w == 1:
        sig = 1.0 / (1.0 + np.exp(-raw[:, 0]))
        probs = np.column_stack([1.0 - sig, sig])
        labels = [state["classes"][1] if z > 0 else state["classes"][0] for z in raw[:, 0]]
    else:
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        labels = [state["classes"][int(np.argmax(row))] for row in raw]
    return labels, probs


def _eval_hist_nodes(nodes, row):
    i = 0
    while nodes[i]["left"] != -1:
        n = nodes[i]
        v = row[n["feature"]]
        if np.isnan(v):
            i = n["left"] if n["missing_go_to_left"] else n["right"]
        elif v <= n["threshold"]:
            i = n["left"]
        else:
            i = n["right"]
    return nodes[i]["value"]


def _eval_hist_reg_state(state, xt):
    out = np.full(len(xt), state["baseline"][0], dtype=np.float64)
    for stage in state["stages"]:
        for r in range(len(xt)):
            out[r] = out[r] + _eval_hist_nodes(stage["nodes"], xt[r])
    return out


def _eval_hist_cls_state(state, xt):
    w = len(state["baseline"])
    raw = np.tile(np.asarray(state["baseline"], dtype=np.float64), (len(xt), 1))
    for stage in state["stages"]:
        for j, tree in enumerate(stage):
            for r in range(len(xt)):
                raw[r, j] = raw[r, j] + _eval_hist_nodes(tree["nodes"], xt[r])
    if w == 1:
        sig = 1.0 / (1.0 + np.exp(-raw[:, 0]))
        probs = np.column_stack([1.0 - sig, sig])
        labels = [state["classes"][1] if z > 0 else state["classes"][0] for z in raw[:, 0]]
    else:
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        labels = [state["classes"][int(np.argmax(row))] for row in raw]
    return labels, probs


def assert_lot1_parity(pipeline, feats, x, kinds=None):
    a = export_artifact(pipeline, feats, kinds)
    est = a["estimator"]
    xt = np.asarray(_preprocessed(pipeline, x), dtype=np.float64)
    if est["kind"] == "linear":
        np.testing.assert_allclose(_eval_linear_state(est["state"], xt),
                                   pipeline.predict(x), rtol=1e-5, atol=1e-7)
    elif est["kind"] == "decision_tree_regressor":
        np.testing.assert_allclose(_eval_tree_reg_state(est["state"], xt),
                                   pipeline.predict(x), rtol=1e-5, atol=1e-7)
    elif est["kind"] == "random_forest_regressor":
        np.testing.assert_allclose(_eval_forest_reg_state(est["state"], xt),
                                   pipeline.predict(x), rtol=1e-5, atol=1e-7)
    elif est["kind"] == "gradient_boosting_regressor":
        np.testing.assert_allclose(_eval_gb_reg_state(est["state"], xt),
                                   pipeline.predict(x), rtol=1e-5, atol=1e-7)
    elif est["kind"] == "gradient_boosting_classifier":
        labels, probs = _eval_gb_cls_state(est["state"], xt)
        np.testing.assert_allclose(probs, pipeline.predict_proba(x), rtol=1e-5, atol=1e-7)
        assert labels == _pred_labels(pipeline, x)
    elif est["kind"] == "hist_gradient_boosting_regressor":
        np.testing.assert_allclose(_eval_hist_reg_state(est["state"], xt),
                                   pipeline.predict(x), rtol=1e-5, atol=1e-7)
    elif est["kind"] == "hist_gradient_boosting_classifier":
        labels, probs = _eval_hist_cls_state(est["state"], xt)
        np.testing.assert_allclose(probs, pipeline.predict_proba(x), rtol=1e-5, atol=1e-7)
        assert labels == _pred_labels(pipeline, x)
    elif est["kind"] in ("logistic_binary", "logistic_multinomial"):
        labels, probs = _eval_logistic_state(est["state"], xt, est["kind"])
        assert labels == _pred_labels(pipeline, x)
        if est["kind"] == "logistic_binary":
            np.testing.assert_allclose(probs, pipeline.predict_proba(x), rtol=1e-5, atol=1e-7)
        else:
            # sklearn 1.8.0 multiclass SGDClassifier predict_proba is OvR-normalized;
            # the artifact emits the logistic_multinomial softmax of the same decision
            # scores, so label parity is exact and proba parity is operator-defined.
            scores = pipeline.decision_function(x)
            e = np.exp(scores - scores.max(axis=1, keepdims=True))
            np.testing.assert_allclose(probs, e / e.sum(axis=1, keepdims=True), rtol=1e-5, atol=1e-7)
    elif est["kind"] == "decision_tree_classifier":
        xt32 = xt.astype(np.float32)
        probs = np.array([_eval_tree_nodes(est["state"]["nodes"], xt32[r]) for r in range(len(xt32))])
        np.testing.assert_allclose(probs, pipeline.predict_proba(x), rtol=1e-5, atol=1e-7)
        assert [est["state"]["classes"][i] for i in np.argmax(probs, axis=1)] == _pred_labels(pipeline, x)
    else:
        assert est["kind"] == "random_forest_classifier", est["kind"]
        labels, probs = _eval_forest_state(est["state"], xt)
        np.testing.assert_allclose(probs, pipeline.predict_proba(x), rtol=1e-5, atol=1e-7)
        assert labels == _pred_labels(pipeline, x)
    return a


rng98 = np.random.default_rng(42)
xb = rng98.normal(size=(48, 3))
yb98 = xb @ np.array([1.5, -2.0, 0.5]) + 0.3 + rng98.normal(scale=0.05, size=48)
ybin98 = (xb[:, 0] + xb[:, 1] > 0).astype(int)
yc3_98 = np.digitize(xb[:, 0] + xb[:, 2], bins=[-0.6, 0.5])
feats3 = ["f0", "f1", "f2"]
xb_miss = xb[:6].copy()
xb_miss[0, 0] = np.nan

LINEAR_REGRESSORS = (Ridge, Lasso, ElasticNet, SGDRegressor, HuberRegressor, LinearSVR)
for reg_cls in LINEAR_REGRESSORS:
    reg = reg_cls(random_state=0) if reg_cls in (SGDRegressor, LinearSVR) else reg_cls()
    p = make_pipeline(SimpleImputer(), StandardScaler(), reg).fit(xb, yb98)
    a = assert_lot1_parity(p, feats3, xb_miss)
    assert a["estimator"]["kind"] == "linear"
    bare = Pipeline([("est", reg_cls(random_state=0) if reg_cls in (SGDRegressor, LinearSVR) else reg_cls())]).fit(xb, yb98)
    a = assert_lot1_parity(bare, feats3, xb[:4])
    assert a["estimator"]["kind"] == "linear" and len(a["steps"]) == 0

p = make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)).fit(xb, ybin98)
a = assert_lot1_parity(p, feats3, xb[:6])
assert a["estimator"]["kind"] == "logistic_binary" and a["estimator"]["state"]["classes"] == [0, 1]

p = make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)).fit(xb, yc3_98)
a = assert_lot1_parity(p, feats3, xb[:6])
assert a["estimator"]["kind"] == "logistic_multinomial"
assert a["estimator"]["state"]["classes"] == [0, 1, 2] and len(a["estimator"]["state"]["weights"]) == 3

p = make_pipeline(SimpleImputer(), StandardScaler(),
                  ExtraTreesClassifier(n_estimators=5, max_depth=3, random_state=0)).fit(xb, yc3_98)
a = assert_lot1_parity(p, feats3, xb_miss)
assert a["estimator"]["kind"] == "random_forest_classifier"
assert a["estimator"]["state"]["classes"] == [0, 1, 2] and len(a["estimator"]["state"]["trees"]) == 5


def _ct_breadth(est):
    return make_pipeline(ColumnTransformer(
        [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop"), est)


yreg98 = np.where(yh == 1, 120.0, 25.0) + np.arange(len(yh)) * 0.5
a = assert_lot1_parity(_ct_breadth(Ridge()).fit(xh, yreg98), ["age", "income", "c"], xh)
assert a["estimator"]["kind"] == "linear"
a = assert_lot1_parity(_ct_breadth(SGDClassifier(loss="log_loss", random_state=0)).fit(xh, yh),
                       ["age", "income", "c"], xh)
assert a["estimator"]["kind"] == "logistic_binary"
yh3 = np.array([0, 1, 2, 1, 2, 0])
a = assert_lot1_parity(_ct_breadth(SGDClassifier(loss="log_loss", random_state=0)).fit(xh, yh3),
                       ["age", "income", "c"], xh)
assert a["estimator"]["kind"] == "logistic_multinomial" and a["estimator"]["state"]["classes"] == [0, 1, 2]
a = assert_lot1_parity(_ct_breadth(ExtraTreesClassifier(n_estimators=4, max_depth=3, random_state=0)).fit(xh, yh),
                       ["age", "income", "c"], xh)
assert a["estimator"]["kind"] == "random_forest_classifier"


def must_reject_lot1(model, feats, x, y):
    model.fit(x, y)
    try:
        export_artifact(model, feats)
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported lot-1 variant exported")


# Multi-output linear regression, non-finite and sparse weights are rejected.
for reg_cls in (Ridge, Lasso, ElasticNet):
    must_reject_lot1(make_pipeline(StandardScaler(), reg_cls()), feats3, xb,
                     np.column_stack([yb98, yb98]))
for reg_cls in LINEAR_REGRESSORS:
    reg = reg_cls(random_state=0) if reg_cls in (SGDRegressor, LinearSVR) else reg_cls()
    p = make_pipeline(StandardScaler(), reg).fit(xb, yb98)
    est = p.steps[-1][1]
    est.coef_ = np.asarray(est.coef_, dtype=np.float64).copy()
    est.coef_[0] = np.nan
    try:
        export_artifact(p, feats3)
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite linear weights exported")
p = make_pipeline(StandardScaler(), Ridge()).fit(xb, yb98)
p.steps[-1][1].coef_ = sp.csr_matrix(p.steps[-1][1].coef_)
try:
    export_artifact(p, feats3)
except ValueError:
    pass
else:
    raise AssertionError("sparse linear weights exported")

# SGDClassifier: only loss="log_loss" converged fits with integer classes are
# exported; other losses, non-converged fits, sparse weights and non-integer
# classes are rejected.
for loss in ("hinge", "modified_huber", "squared_hinge", "perceptron"):
    must_reject_lot1(make_pipeline(StandardScaler(), SGDClassifier(loss=loss, random_state=0)),
                     feats3, xb, ybin98)
must_reject_lot1(make_pipeline(StandardScaler(),
                               SGDClassifier(loss="log_loss", max_iter=1, random_state=0)),
                 feats3, xb, ybin98)
must_reject_lot1(make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)),
                 feats3, xb, np.array(["neg", "pos"])[ybin98])
p = make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)).fit(xb, ybin98)
p.steps[-1][1].coef_ = sp.csr_matrix(p.steps[-1][1].coef_)
try:
    export_artifact(p, feats3)
except ValueError:
    pass
else:
    raise AssertionError("sparse logistic weights exported")

# ExtraTreesClassifier: multi-output forests are rejected.
# (ExtraTreesRegressor is supported since #102 as random_forest_regressor.)
must_reject_lot1(make_pipeline(StandardScaler(), ExtraTreesClassifier(n_estimators=2, random_state=0)),
                 feats3, xb, np.column_stack([yc3_98, yc3_98]))

# #99: affine scalers (MinMax with optional clip, Robust with relaxed flags,
# MaxAbs, StandardScaler with_mean/with_std=False) and column selectors
# (VarianceThreshold, SelectKBest) as typed pipeline operators.
from sklearn.preprocessing import MinMaxScaler, RobustScaler, MaxAbsScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from export_sklearn import export_preprocessor


def _eval_affine_step(kind, state, xt):
    if kind == "standard_scaler":
        y = xt.copy()
        if state["with_mean"]:
            y = y - np.asarray(state["means"])
        if state["with_std"]:
            y = y / np.asarray(state["scales"])
        return y
    if kind == "min_max_scaler":
        y = xt * np.asarray(state["scales"]) + np.asarray(state["offsets"])
        if state["clip"]:
            y = np.clip(y, state["clip_low"], state["clip_high"])
        return y
    if kind == "robust_scaler":
        y = xt.copy()
        if state["with_centering"]:
            y = y - np.asarray(state["centers"])
        if state["with_scaling"]:
            y = y / np.asarray(state["scales"])
        return y
    if kind == "max_abs_scaler":
        return xt / np.asarray(state["scales"])
    if kind == "column_selector":
        return xt[:, np.asarray(state["indices"])]
    raise AssertionError(kind)


rng99 = np.random.default_rng(7)
x99 = rng99.normal(size=(40, 4)) * np.array([2.0, 0.05, 10.0, 1.0]) + np.array([5.0, -1.0, 0.0, 100.0])
y99bin = (x99[:, 0] > 5.0).astype(int)
y99reg = x99 @ np.array([1.0, 2.0, -0.5, 0.25]) + 1.0
kinds4 = ["numeric"] * 4
feats4 = ["a", "b", "c", "d"]

# Standalone step parity: exported state reproduces the sklearn 1.8.0
# transform exactly for every scaler option and both selectors.
scaler_cases = [
    StandardScaler(), StandardScaler(with_mean=False), StandardScaler(with_std=False),
    StandardScaler(with_mean=False, with_std=False),
    MinMaxScaler(), MinMaxScaler(clip=True, feature_range=(-2.0, 3.0)),
    RobustScaler(), RobustScaler(with_centering=False), RobustScaler(with_scaling=False),
    RobustScaler(with_centering=False, with_scaling=False), RobustScaler(quantile_range=(50, 50)),
    MaxAbsScaler(),
]
for sc in scaler_cases:
    sc.fit(x99)
    d, n_out, out_kinds = export_preprocessor(sc, 4, kinds4)
    np.testing.assert_allclose(_eval_affine_step(d["kind"], d["state"], x99[:8]),
                               sc.transform(x99[:8]), rtol=1e-12, atol=1e-12)
    assert n_out == 4 and out_kinds == kinds4

# sklearn uses unit scale for zero and near-zero training columns.
maxabs_train = np.array([[0.0, -1e-18, -2.0], [0.0, 2e-18, 5.0]])
maxabs_input = np.array([[3.0, 2.0, 10.0], [-4.0, -3.0, -10.0]])
maxabs = MaxAbsScaler().fit(maxabs_train)
d, _, _ = export_preprocessor(maxabs, 3, ["numeric"] * 3)
np.testing.assert_array_equal(d["state"]["scales"], [1.0, 1.0, 5.0])
np.testing.assert_array_equal(_eval_affine_step(d["kind"], d["state"], maxabs_input),
                              maxabs.transform(maxabs_input))

for sel in (VarianceThreshold(threshold=0.05), SelectKBest(f_classif, k=2)):
    sel.fit(x99, y99bin) if isinstance(sel, SelectKBest) else sel.fit(x99)
    d, n_out, out_kinds = export_preprocessor(sel, 4, kinds4)
    assert d["kind"] == "column_selector"
    assert d["state"]["indices"] == [int(i) for i in sel.get_support(indices=True)]
    np.testing.assert_array_equal(_eval_affine_step(d["kind"], d["state"], x99[:8]),
                                  sel.transform(x99[:8]))
    assert n_out == len(d["state"]["indices"]) >= 1
    assert out_kinds == [kinds4[i] for i in d["state"]["indices"]]

# StandardScaler relaxed flags are explicit in the wire state.
p = make_pipeline(StandardScaler(with_mean=False, with_std=False), LinearRegression()).fit(x99, y99reg)
a = export_artifact(p, feats4)
assert a["steps"][0]["state"]["with_mean"] is False and a["steps"][0]["state"]["with_std"] is False
assert a["steps"][0]["state"]["means"] == [0.0] * 4 and a["steps"][0]["state"]["scales"] == [1.0] * 4

# Full-pipeline parity (standalone and inside ColumnTransformer), reusing the
# terminal-state evaluation against the sklearn oracle.
p = make_pipeline(SimpleImputer(), MinMaxScaler(clip=True), VarianceThreshold(threshold=0.0),
                  LogisticRegression(max_iter=300)).fit(x99, y99bin)
a = assert_lot1_parity(p, feats4, x99[:8])
assert [s["kind"] for s in a["steps"]] == ["simple_imputer", "min_max_scaler", "column_selector"]

rng99b = np.random.default_rng(11)
n99 = 24
xh99 = np.empty((n99, 4), dtype=object)
xh99[:, 0] = rng99b.normal(size=n99) * 3.0 + 10.0
xh99[:, 1] = rng99b.normal(size=n99)
xh99[:, 2] = rng99b.uniform(0.0, 100.0, n99)
xh99[:, 3] = np.array(["a", "b", "c", "d"], dtype=object)[rng99b.integers(0, 4, n99)]
xh99[3, 3] = np.nan
yh99 = (xh99[:, 0].astype(float) > 10.0).astype(int)
ct99 = make_pipeline(ColumnTransformer(
    [("aff", make_pipeline(VarianceThreshold(threshold=0.0), RobustScaler(with_centering=False)), [0, 1]),
     ("ma", MaxAbsScaler(), [2]),
     ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(sparse_output=False)), [3])],
    remainder="drop"),
    SelectKBest(f_classif, k=3),
    LogisticRegression(max_iter=1000)).fit(xh99, yh99)
a = assert_lot1_parity(ct99, feats4, xh99[:5])
ct_state = a["steps"][0]["state"]
assert [b["name"] for b in ct_state["branches"]] == ["aff", "ma", "cat"]
assert ct_state["branches"][0]["steps"][0]["kind"] == "column_selector"
assert ct_state["branches"][0]["steps"][1]["kind"] == "robust_scaler"
assert ct_state["branches"][0]["steps"][1]["state"]["with_centering"] is False
assert ct_state["branches"][1]["steps"][0]["kind"] == "max_abs_scaler"  # bare branch normalized
assert a["steps"][1]["kind"] == "column_selector"

# Rejection cases: categorical input on numeric scalers, nonpositive scales,
# empty/out-of-range selections, unsupported selector/scaler types.
def must_reject_step(step, x, y=None, kinds=None):
    if y is None:
        step.fit(x)
    else:
        step.fit(x, y)
    try:
        export_preprocessor(step, x.shape[1], kinds or ["numeric"] * x.shape[1])
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported lot-99 step exported")

for sc in (StandardScaler(), MinMaxScaler(), RobustScaler(), MaxAbsScaler()):
    must_reject_step(sc, x99, kinds=["categorical"] * 4)
must_reject_step(MaxAbsScaler(clip=True), x99)
for sc in (MinMaxScaler(), MaxAbsScaler()):
    sc.fit(x99)
    sc.scale_[0] = 0.0
    try:
        export_preprocessor(sc, 4, kinds4)
    except ValueError:
        pass
    else:
        raise AssertionError(f"nonpositive {type(sc).__name__} scale exported")
vt_empty = VarianceThreshold(threshold=0.0).fit(x99)
vt_empty.threshold = 1e18  # support becomes empty without refitting
try:
    export_preprocessor(vt_empty, 4, kinds4)
except ValueError:
    pass
else:
    raise AssertionError("empty column selection exported")
from sklearn.preprocessing import QuantileTransformer, PowerTransformer, Normalizer, PolynomialFeatures
for bad in (QuantileTransformer(), PowerTransformer(), Normalizer(), PolynomialFeatures()):
    must_reject_step(bad, x99, y99bin)
rejects_ct(transformers=[("q", QuantileTransformer(), [0, 1])], remainder="drop")  # unsupported bare branch

# #100: dense OrdinalEncoder — string and integer categories, handle_unknown
# error/use_encoded_value, encoded_missing_value (default NaN and a finite
# sentinel), standalone and inside ColumnTransformer branches.
from sklearn.preprocessing import OrdinalEncoder


def _eval_ordinal_step(state, x):
    """Evaluate an exported ordinal_encoder state against raw batch rows."""
    x = np.asarray(x, dtype=object)
    out = np.empty(x.shape, dtype=np.float64)
    emv = state["encoded_missing_value"]
    emv = np.nan if emv is None else float(emv)
    for j, col in enumerate(state["columns"]):
        for i in range(x.shape[0]):
            v = x[i, j]
            is_missing = v is None or (isinstance(v, float) and np.isnan(v))
            if is_missing and col["has_missing_category"]:
                out[i, j] = emv
                continue
            idx = -1
            if not is_missing:
                if col["kind"] == "string":
                    idx = col["strings"].index(v) if v in col["strings"] else -1
                else:
                    fv = float(v)
                    idx = col["ints"].index(fv) if fv in col["ints"] else -1
            if idx < 0:
                if state["handle_unknown"] == "error":
                    raise ValueError("unseen category")
                out[i, j] = state["unknown_value"]
            else:
                out[i, j] = float(idx)
    return out


cat_kinds2 = ["categorical", "categorical"]
xcat_miss100 = xcat.copy()
xcat_miss100[0, 0] = np.nan
xint100 = np.array([[1, 2], [2, 3], [3, 1], [1, 3], [2, 1], [3, 2], [1, 1], [2, 2], [3, 3]],
                   dtype=np.int64)

# Standalone step parity against the sklearn 1.8.0 oracle: string categories
# with both handle_unknown modes, plus a finite encoded_missing_value sentinel
# fitted with a NaN training cell (the NaN category is covered by emv).
for enc in (OrdinalEncoder(),
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            OrdinalEncoder(encoded_missing_value=-1.0)):
    fit_x = xcat.copy()
    tx = np.array([["red", "S"], ["blue", "L"], ["purple", "XL"]], dtype=object)
    if not np.isnan(enc.encoded_missing_value):
        fit_x[0, 0] = np.nan
        tx[0, 0] = np.nan
    enc.fit(fit_x)
    d, n_out, out_kinds = export_preprocessor(enc, 2, cat_kinds2)
    assert d["kind"] == "ordinal_encoder" and n_out == 2 and out_kinds == ["numeric", "numeric"]
    if enc.handle_unknown == "error":
        try:
            enc.transform(tx)
            raise AssertionError("sklearn oracle accepted an unseen category")
        except ValueError:
            pass
        try:
            _eval_ordinal_step(d["state"], tx)
            raise AssertionError("exported state accepted an unseen category")
        except ValueError:
            pass
        tx = tx[:2]  # keep only known categories for the parity comparison
    np.testing.assert_allclose(_eval_ordinal_step(d["state"], tx), enc.transform(tx),
                               rtol=1e-12, atol=1e-12)

# Default encoded_missing_value stays null on the wire (NaN at runtime); the
# NaN training category is not representable in strings/ints and is covered by
# encoded_missing_value, matching sklearn exactly.
xmiss = xcat.copy()
xmiss[0, 0] = np.nan
enc_nan = OrdinalEncoder().fit(xmiss)
d, _, _ = export_preprocessor(enc_nan, 2, cat_kinds2)
assert d["state"]["encoded_missing_value"] is None and d["state"]["unknown_value"] is None
assert all(not (isinstance(v, float) and np.isnan(v))
           for c in d["state"]["columns"] for v in c["strings"])
tx = np.array([[np.nan, "S"], ["red", "M"]], dtype=object)
np.testing.assert_allclose(_eval_ordinal_step(d["state"], tx), enc_nan.transform(tx),
                           rtol=1e-12, atol=1e-12, equal_nan=True)
assert d["state"]["columns"][0]["has_missing_category"] is True   # NaN was fitted in column 0
assert d["state"]["columns"][1]["has_missing_category"] is False

# has_missing_category=false: a missing cell is an unseen category, exactly
# like sklearn when NaN was not seen during fit — unknown_value in
# use_encoded_value mode, ValueError in error mode.
enc_nm = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(xcat)
d, _, _ = export_preprocessor(enc_nm, 2, cat_kinds2)
assert all(not c["has_missing_category"] for c in d["state"]["columns"])
tx = np.array([[np.nan, "S"], ["red", "M"], ["purple", np.nan]], dtype=object)
np.testing.assert_allclose(_eval_ordinal_step(d["state"], tx), enc_nm.transform(tx),
                           rtol=1e-12, atol=1e-12)
enc_nm_err = OrdinalEncoder().fit(xcat)
d, _, _ = export_preprocessor(enc_nm_err, 2, cat_kinds2)
tx = np.array([[np.nan, "S"]], dtype=object)
for fn in (lambda: enc_nm_err.transform(tx), lambda: _eval_ordinal_step(d["state"], tx)):
    try:
        fn()
        raise AssertionError("missing cell accepted without a fitted NaN category")
    except ValueError:
        pass

# All-NaN training column: empty category list with has_missing_category=true
# is valid and accepted by both the exporter and the runtime validator; null
# cells map to encoded_missing_value, anything else is an unseen category.
x_all_nan = np.array([[np.nan, "S"], [np.nan, "M"], [np.nan, "L"]], dtype=object)
enc_an = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-2,
                        encoded_missing_value=5.0).fit(x_all_nan)
d, n_out, out_kinds = export_preprocessor(enc_an, 2, cat_kinds2)
assert n_out == 2 and out_kinds == ["numeric", "numeric"]
assert d["state"]["columns"][0] == {"kind": "string", "strings": [], "ints": [],
                                    "has_missing_category": True}
tx = np.array([[np.nan, "S"], ["red", "M"]], dtype=object)
np.testing.assert_allclose(_eval_ordinal_step(d["state"], tx), enc_an.transform(tx),
                           rtol=1e-12, atol=1e-12)
enc_an_err = OrdinalEncoder(encoded_missing_value=5.0).fit(x_all_nan)
d, _, _ = export_preprocessor(enc_an_err, 2, cat_kinds2)
tx = np.array([["red", "S"]], dtype=object)
for fn in (lambda: enc_an_err.transform(tx), lambda: _eval_ordinal_step(d["state"], tx)):
    try:
        fn()
        raise AssertionError("unseen value accepted in an all-NaN column under error mode")
    except ValueError:
        pass

# Integer (int64) categories export as exact float64 integers.
enc_int = OrdinalEncoder().fit(xint100)
d, _, _ = export_preprocessor(enc_int, 2, cat_kinds2)
assert d["state"]["columns"][0] == {"kind": "integer", "strings": [], "ints": [1.0, 2.0, 3.0],
                                    "has_missing_category": False}
np.testing.assert_allclose(_eval_ordinal_step(d["state"], np.array([[3, 2], [1, 1]])),
                           enc_int.transform(np.array([[3, 2], [1, 1]])), rtol=1e-12, atol=1e-12)

# Full-pipeline parity (standalone and inside ColumnTransformer) against the
# sklearn oracle, reusing the terminal-state evaluation.
p = make_pipeline(OrdinalEncoder(), LogisticRegression(max_iter=300)).fit(xcat, ycat)
a = assert_lot1_parity(p, ["color", "size"], np.array([["red", "S"], ["blue", "L"]], dtype=object))
assert a["steps"][0]["kind"] == "ordinal_encoder" and a["input_kinds"] == cat_kinds2
p = make_pipeline(SimpleImputer(strategy="most_frequent"),
                  OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                  LogisticRegression(max_iter=300)).fit(xcat_miss100, ycat)
a = assert_lot1_parity(p, ["color", "size"], np.array([[None, "M"], ["purple", "XL"]], dtype=object))
assert [s["kind"] for s in a["steps"]] == ["simple_imputer", "ordinal_encoder"]
xh_ord = xh.copy()
xh_ord[5, 2] = "lyon"  # bare ordinal branch column must be complete at fit
ct_ord_tree = make_pipeline(ColumnTransformer(
    [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
     ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder()), [2])],
    remainder="drop"), DecisionTreeClassifier(max_depth=4, random_state=42)).fit(xh, yh)
a = export_artifact(ct_ord_tree, ["age", "income", "c"])
assert a["steps"][0]["state"]["branches"][1]["steps"][-1]["kind"] == "ordinal_encoder"
xt_ord = np.asarray(_preprocessed(ct_ord_tree, xh), dtype=np.float64)
est = a["estimator"]
assert est["kind"] == "decision_tree_classifier"
probs = np.array([_eval_tree_nodes(est["state"]["nodes"], xt_ord.astype(np.float32)[r]) for r in range(len(xh))])
np.testing.assert_allclose(probs, ct_ord_tree.predict_proba(xh), rtol=1e-5, atol=1e-7)
assert [est["state"]["classes"][i] for i in np.argmax(probs, axis=1)] == [int(v) for v in ct_ord_tree.predict(xh)]
ct_ord_forest = make_pipeline(ColumnTransformer(
    [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
     ("cat", OrdinalEncoder(), [2])],  # bare branch normalized to a 1-step pipeline
    remainder="drop"), RandomForestClassifier(n_estimators=8, max_depth=4, random_state=42)).fit(xh_ord, yh)
a = assert_lot1_parity(ct_ord_forest, ["age", "income", "c"], xh_ord[:5])
assert a["steps"][0]["state"]["branches"][1]["steps"][0]["kind"] == "ordinal_encoder"
assert a["estimator"]["kind"] == "random_forest_classifier"

# Rejection cases: unsupported options/dtypes, non-finite sentinels, numeric
# input, and hand-mutated fitted category lists.
def must_reject_ordinal(step, x, kinds=None):
    step.fit(x)
    try:
        export_preprocessor(step, x.shape[1], kinds or ["categorical"] * x.shape[1])
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported ordinal encoder exported")


must_reject_ordinal(OrdinalEncoder(dtype=np.float32), xcat)
must_reject_ordinal(OrdinalEncoder(min_frequency=2), xcat)
must_reject_ordinal(OrdinalEncoder(max_categories=2), xcat)
must_reject_ordinal(OrdinalEncoder(encoded_missing_value=np.inf), xcat)
must_reject_ordinal(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), xcat)
try:
    OrdinalEncoder(handle_unknown="infrequent_if_exist").fit(xcat)
    raise AssertionError("infrequent_if_exist accepted at fit")
except (ValueError, TypeError):
    pass
try:
    export_preprocessor(OrdinalEncoder().fit(xcat), 2, ["numeric", "numeric"])
    raise AssertionError("ordinal encoder on numeric input exported")
except ValueError:
    pass
for bad_cats in (np.array(["red", "red"], dtype=object),      # duplicate
                 np.array([], dtype=object),                   # empty
                 np.array([1.5, 2.5], dtype=np.float64),        # non-integral
                 np.array([2**60, 1], dtype=np.int64)):         # outside exact float64 range
    enc = OrdinalEncoder().fit(xcat if bad_cats.dtype.kind in "OUS" else xint100)
    enc.categories_ = [bad_cats, np.array(["L", "M", "S"], dtype=object) if bad_cats.dtype.kind in "OUS" else np.array([1, 2, 3], dtype=np.int64)]
    try:
        export_preprocessor(enc, 2, cat_kinds2)
        raise AssertionError(f"bad categories exported: {bad_cats.tolist()}")
    except ValueError:
        pass

# #101: string class labels on classifiers. LogisticRegression,
# DecisionTreeClassifier, RandomForestClassifier and ExtraTreesClassifier
# accept sorted unique string classes_ (ExtraTrees shares the forest
# operator); SGDClassifier stays integer-only. Parity against the sklearn
# 1.8.0 oracle for predict and predict-proba, multiclass and binary.
from sklearn.datasets import load_iris
iris101 = load_iris()
xi101 = iris101.data.copy()
xi101[3, 0] = np.nan
feats101 = list(iris101.feature_names)
rows101 = np.array([[np.nan, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]], dtype=np.float64)
ys101 = np.array(iris101.target_names, dtype=object)[iris101.target]

for est in (LogisticRegression(max_iter=500),
            DecisionTreeClassifier(max_depth=3, random_state=42),
            RandomForestClassifier(n_estimators=8, max_depth=4, random_state=42),
            ExtraTreesClassifier(n_estimators=4, max_depth=3, random_state=0)):
    p = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), est).fit(xi101, ys101)
    a = assert_lot1_parity(p, feats101, rows101)
    assert a["estimator"]["state"]["classes"] == ["setosa", "versicolor", "virginica"]

# Binary string labels (["approved", "rejected"]) on logistic_binary.
ybin_str101 = np.array(["rejected", "approved"], dtype=object)[yc]
p = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=300)).fit(x, ybin_str101)
a = assert_lot1_parity(p, ["a", "b"], x[:4])
assert a["estimator"]["kind"] == "logistic_binary"
assert a["estimator"]["state"]["classes"] == ["approved", "rejected"]

# Rejection cases: boolean/float/mixed/unsorted/duplicate/empty class arrays,
# and SGDClassifier stays integer-only.
def must_reject_classes(model, x, y, feats):
    try:
        model.fit(x, y)
    except (ValueError, TypeError):
        return  # sklearn itself rejects the label type at fit
    try:
        export_artifact(model, feats)
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported class labels exported")


must_reject_classes(make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
                    x, np.array([True, False, True]), ["a", "b"])
must_reject_classes(make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)),
                    x, ybin_str101, ["a", "b"])
for bad_classes in (np.array([True, False], dtype=bool),              # boolean
                    np.array([1.5, 2.5], dtype=np.float64),            # float
                    np.array([0, "one"], dtype=object),               # mixed-type
                    np.array(["rejected", "approved"], dtype=object), # unsorted
                    np.array(["a", "a"], dtype=object),               # duplicate
                    np.array([], dtype=object)):                      # empty
    p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(x, ybin_str101)
    p.steps[-1][1].classes_ = bad_classes
    try:
        export_artifact(p, ["a", "b"])
        raise AssertionError(f"bad classes exported: {bad_classes.tolist()}")
    except ValueError:
        pass

# #102: regression trees and forests. DecisionTreeRegressor exports as
# decision_tree_regressor (flat nodes with scalar leaf value), forests as
# random_forest_regressor (ordered trees, arithmetic mean of leaf values in
# estimator order). Parity against the sklearn 1.8.0 oracle, including
# binary32 threshold boundaries and missing inputs via preprocessing.
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
rng102 = np.random.default_rng(3)
xr = rng102.normal(size=(60, 4)) * np.array([1.0, 100.0, 0.01, 5.0]) + np.array([0.0, 50.0, 2.0, -3.0])
yr = xr @ np.array([2.0, 0.05, -10.0, 1.0]) + 7.0 + rng102.normal(scale=0.1, size=60)
xr_miss = xr[:8].copy()
xr_miss[0, 0] = np.nan
feats102 = ["f0", "f1", "f2", "f3"]
for est in (DecisionTreeRegressor(max_depth=4, random_state=42),
            RandomForestRegressor(n_estimators=8, max_depth=4, random_state=42),
            ExtraTreesRegressor(n_estimators=6, max_depth=4, random_state=0)):
    p = make_pipeline(SimpleImputer(), StandardScaler(), est).fit(xr, yr)
    a = assert_lot1_parity(p, feats102, xr_miss)
    assert a["estimator"]["kind"] in ("decision_tree_regressor", "random_forest_regressor")
    if a["estimator"]["kind"] == "decision_tree_regressor":
        assert list(a["estimator"]["state"].keys()) == ["nodes"]
        for node in a["estimator"]["state"]["nodes"]:
            assert (node["left"] == -1) == (node["feature"] == -2)
    else:
        assert list(a["estimator"]["state"].keys()) == ["trees"]
        for tree in a["estimator"]["state"]["trees"]:
            assert list(tree.keys()) == ["n_features", "nodes"] and tree["n_features"] == 4
            for node in tree["nodes"]:
                assert (node["left"] == -1) == (node["feature"] == -2)
    # 0-step pipeline (bare estimator) parity too.
    params = {k: v for k, v in est.get_params().items() if k in ("max_depth", "random_state", "n_estimators")}
    bare = Pipeline([("est", est.__class__(**params))]).fit(xr, yr)
    a = assert_lot1_parity(bare, feats102, xr[:5])
    assert len(a["steps"]) == 0

# Multi-output regression trees/forests are rejected.
for est in (DecisionTreeRegressor(), RandomForestRegressor(n_estimators=2, random_state=0),
            ExtraTreesRegressor(n_estimators=2, random_state=0)):
    try:
        export_artifact(Pipeline([("est", est)]).fit(xr, np.column_stack([yr, yr])), feats102)
        raise AssertionError("multi-output regression exported")
    except ValueError:
        pass

# Single-node tree (constant target, no split), unconstrained deep tree, and
# binary32 boundary rows: exact threshold goes left (<=), float32-adjacent
# values follow the rounded comparison.
stump = Pipeline([("est", DecisionTreeRegressor(random_state=0))]).fit(xr, np.full(len(xr), 3.5))
a = assert_lot1_parity(stump, feats102, xr[:5])
assert len(a["estimator"]["state"]["nodes"]) == 1
deep = make_pipeline(SimpleImputer(), StandardScaler(), DecisionTreeRegressor(random_state=0)).fit(xr, yr)
assert_lot1_parity(deep, feats102, xr_miss)
bare_tree = Pipeline([("est", DecisionTreeRegressor(max_depth=3, random_state=0))]).fit(xr, yr)
a = assert_lot1_parity(bare_tree, feats102, xr[:5])
t32 = np.float32(a["estimator"]["state"]["nodes"][0]["threshold"])
boundary = np.array([
    [float(t32), 0.0, 0.0, 0.0],
    [float(np.nextafter(t32, np.float32(np.inf))), 0.0, 0.0, 0.0],
    [float(np.nextafter(t32, np.float32(-np.inf))), 0.0, 0.0, 0.0],
], dtype=np.float64)
assert_lot1_parity(bare_tree, feats102, boundary)
# float32 overflow on huge inputs is rejected at inference, not exported.
huge = Pipeline([("est", DecisionTreeRegressor(random_state=0))]).fit(xr, yr)
a = export_artifact(huge, feats102)
assert a["estimator"]["kind"] == "decision_tree_regressor"

# #103: gradient boosting. Parity for the regressor and the binary/multiclass
# classifiers (default constant prior and init="zero"), the exported raw prior
# against sklearn's own _raw_predict_init, binary32 boundary rows on a bare
# estimator, and rejection of unsupported losses, custom non-constant init
# and non-positive learning rates.
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
rng103 = np.random.default_rng(7)
xg = rng103.normal(size=(70, 4)) * np.array([1.0, 50.0, 0.02, 3.0]) + np.array([0.0, 10.0, 1.0, -2.0])
yg = xg @ np.array([1.5, 0.1, -20.0, 2.0]) + 3.0 + rng103.normal(scale=0.2, size=70)
ygb = (yg > np.quantile(yg, 0.7)).astype(int)
ygm = np.clip(((yg - yg.min()) / (yg.max() - yg.min()) * 2.999), 0, 2).astype(int)
xg_miss = xg[:6].copy()
xg_miss[0, 1] = np.nan
feats103 = ["g0", "g1", "g2", "g3"]
xg32_1 = xg[:1].astype(np.float32)
gb_reg = make_pipeline(SimpleImputer(), StandardScaler(),
                       GradientBoostingRegressor(n_estimators=7, max_depth=3, learning_rate=0.1,
                                                 random_state=42)).fit(xg, yg)
a = assert_lot1_parity(gb_reg, feats103, xg_miss)
assert a["estimator"]["kind"] == "gradient_boosting_regressor"
assert list(a["estimator"]["state"].keys()) == ["init", "learning_rate", "stages"]
np.testing.assert_allclose(a["estimator"]["state"]["init"],
                           gb_reg.steps[-1][1]._raw_predict_init(xg32_1).ravel(), rtol=1e-12, atol=1e-12)
gb_reg0 = Pipeline([("est", GradientBoostingRegressor(n_estimators=4, max_depth=2, init="zero",
                                                       random_state=0))]).fit(xg, yg)
a = assert_lot1_parity(gb_reg0, feats103, xg[:5])
assert a["estimator"]["state"]["init"] == [0.0]
gb_bin = make_pipeline(SimpleImputer(), StandardScaler(),
                       GradientBoostingClassifier(n_estimators=7, max_depth=3, learning_rate=0.1,
                                                  random_state=42)).fit(xg, ygb)
a = assert_lot1_parity(gb_bin, feats103, xg_miss)
assert a["estimator"]["kind"] == "gradient_boosting_classifier"
assert list(a["estimator"]["state"].keys()) == ["init", "learning_rate", "classes", "stages"]
assert len(a["estimator"]["state"]["init"]) == 1 and len(a["estimator"]["state"]["stages"][0]) == 1
np.testing.assert_allclose(a["estimator"]["state"]["init"],
                           gb_bin.steps[-1][1]._raw_predict_init(xg32_1).ravel(), rtol=1e-12, atol=1e-12)
gb_mc = make_pipeline(SimpleImputer(), StandardScaler(),
                      GradientBoostingClassifier(n_estimators=5, max_depth=2, learning_rate=0.1,
                                                 random_state=42)).fit(xg, ygm)
a = assert_lot1_parity(gb_mc, feats103, xg_miss)
assert len(a["estimator"]["state"]["init"]) == 3 and len(a["estimator"]["state"]["stages"][0]) == 3
np.testing.assert_allclose(a["estimator"]["state"]["init"],
                           gb_mc.steps[-1][1]._raw_predict_init(xg32_1).ravel(), rtol=1e-12, atol=1e-12)
# binary32 boundary rows on a bare regressor (exact threshold goes left).
bare_gb = Pipeline([("est", GradientBoostingRegressor(n_estimators=3, max_depth=2, random_state=0))]).fit(xg, yg)
a = assert_lot1_parity(bare_gb, feats103, xg[:5])
t32 = np.float32(a["estimator"]["state"]["stages"][0]["nodes"][0]["threshold"])
boundary = np.array([
    [float(t32), 0.0, 0.0, 0.0],
    [float(np.nextafter(t32, np.float32(np.inf))), 0.0, 0.0, 0.0],
    [float(np.nextafter(t32, np.float32(-np.inf))), 0.0, 0.0, 0.0],
], dtype=np.float64)
assert_lot1_parity(bare_gb, feats103, boundary)
# Rejections: unsupported losses, custom non-constant init, non-positive lr.
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression as _LinReg
for bad, yy in ((GradientBoostingRegressor(loss="absolute_error", random_state=0), yg),
                (GradientBoostingRegressor(loss="huber", random_state=0), yg),
                (GradientBoostingRegressor(loss="quantile", random_state=0), yg),
                (GradientBoostingClassifier(loss="exponential", random_state=0), ygb)):
    try:
        export_artifact(Pipeline([("est", bad)]).fit(xg, yy), feats103)
        raise AssertionError("unsupported boosting loss exported")
    except ValueError:
        pass
try:
    export_artifact(Pipeline([("est", GradientBoostingRegressor(init=_LinReg(), n_estimators=2, random_state=0))]).fit(xg, yg), feats103)
    raise AssertionError("custom non-constant init exported")
except ValueError:
    pass
p = Pipeline([("est", GradientBoostingRegressor(n_estimators=2, random_state=0))]).fit(xg, yg)
p.steps[-1][1].learning_rate = 0.0
try:
    export_artifact(p, feats103)
    raise AssertionError("non-positive learning_rate exported")
except ValueError:
    pass
# Constant custom Dummy priors are exported with their fitted raw constant.
pc = Pipeline([("est", GradientBoostingRegressor(init=DummyRegressor(strategy="constant", constant=5.0),
                                                 n_estimators=2, random_state=0))]).fit(xg, yg)
a = assert_lot1_parity(pc, feats103, xg[:5])
assert a["estimator"]["state"]["init"] == [5.0]

# P1 review fix on #103: only provably constant inits are exported. For every
# supported constant strategy the serialized prior must equal sklearn's own
# _raw_predict_init on every probe row (constancy + value); stratified
# DummyClassifier (random per-row one-hot predict_proba) and subclasses of
# the Dummy types (arbitrary behavior under isinstance) are rejected.
from sklearn.dummy import DummyClassifier


class _SubDummyClassifier(DummyClassifier):
    pass


class _SubDummyRegressor(DummyRegressor):
    pass


xg_probe32 = xg[:5].astype(np.float32)
for strat, kw in (("prior", {}), ("most_frequent", {}), ("constant", {"constant": 1}), ("uniform", {})):
    m = Pipeline([("est", GradientBoostingClassifier(init=DummyClassifier(strategy=strat, random_state=0, **kw),
                                                     n_estimators=3, max_depth=2, random_state=0))]).fit(xg, ygb)
    a = assert_lot1_parity(m, feats103, xg[:5])
    raw = m.steps[-1][1]._raw_predict_init(xg_probe32)
    assert np.allclose(raw, raw[0]), f"binary strategy {strat} is not constant"
    np.testing.assert_allclose(a["estimator"]["state"]["init"], raw[0], rtol=1e-12, atol=1e-12)
for strat in ("prior", "most_frequent", "constant", "uniform"):
    kw = {"constant": 2} if strat == "constant" else {}
    m = Pipeline([("est", GradientBoostingClassifier(init=DummyClassifier(strategy=strat, random_state=0, **kw),
                                                     n_estimators=3, max_depth=2, random_state=0))]).fit(xg, ygm)
    a = assert_lot1_parity(m, feats103, xg[:5])
    raw = m.steps[-1][1]._raw_predict_init(xg_probe32)
    assert np.allclose(raw, raw[0]), f"multiclass strategy {strat} is not constant"
    np.testing.assert_allclose(a["estimator"]["state"]["init"], raw[0], rtol=1e-12, atol=1e-12)
for strat, kw in (("mean", {}), ("median", {}), ("quantile", {"quantile": 0.3}), ("constant", {"constant": 5.0})):
    m = Pipeline([("est", GradientBoostingRegressor(init=DummyRegressor(strategy=strat, **kw),
                                                     n_estimators=3, max_depth=2, random_state=0))]).fit(xg, yg)
    a = assert_lot1_parity(m, feats103, xg[:5])
    raw = m.steps[-1][1]._raw_predict_init(xg_probe32)
    assert np.allclose(raw, raw[0]), f"regressor strategy {strat} is not constant"
    np.testing.assert_allclose(a["estimator"]["state"]["init"], raw[0], rtol=1e-12, atol=1e-12)
for bad in (DummyClassifier(strategy="stratified", random_state=0),
            _SubDummyClassifier(strategy="prior")):
    try:
        export_artifact(Pipeline([("est", GradientBoostingClassifier(init=bad, n_estimators=2,
                                                                    random_state=0))]).fit(xg, ygb), feats103)
        raise AssertionError(f"non-constant or subclass classifier init exported: {type(bad).__name__} {getattr(bad, 'strategy', '')}")
    except ValueError:
        pass
try:
    export_artifact(Pipeline([("est", GradientBoostingRegressor(init=_SubDummyRegressor(strategy="mean"),
                                                                n_estimators=2, random_state=0))]).fit(xg, yg), feats103)
    raise AssertionError("subclass regressor init exported")
except ValueError:
    pass
# #104: histogram gradient boosting with native NaN routing (0-step
# pipelines, no imputer). Parity for regressor / binary / multiclass with NaN
# cells routed by missing_go_to_left, float64 threshold boundary rows, and
# rejection of categorical splits, unsupported losses and interaction
# constraints.
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
rng104 = np.random.default_rng(11)
xh104 = rng104.normal(size=(80, 4))
xh104[3, 1] = np.nan  # native NaN in training
yh104 = np.nan_to_num(xh104 @ np.array([1.0, 2.0, -1.0, 0.5])) + 0.2
yhb104 = (yh104 > np.median(yh104)).astype(int)
yhm104 = np.clip(((yh104 - yh104.min()) / (yh104.max() - yh104.min()) * 2.999), 0, 2).astype(int)
xh104_test = xh104[:8].copy()
xh104_test[0, 0] = np.nan
xh104_test[2, 3] = np.nan
feats104 = ["h0", "h1", "h2", "h3"]
hgb104_reg = Pipeline([("est", HistGradientBoostingRegressor(max_iter=7, max_depth=3, learning_rate=0.1,
                                                           random_state=42, early_stopping=False))]).fit(xh104, yh104)
a = assert_lot1_parity(hgb104_reg, feats104, xh104_test)
assert a["estimator"]["kind"] == "hist_gradient_boosting_regressor"
assert list(a["estimator"]["state"].keys()) == ["baseline", "stages"]
np.testing.assert_allclose(a["estimator"]["state"]["baseline"],
                           hgb104_reg.steps[-1][1]._baseline_prediction.ravel(), rtol=1e-12, atol=1e-12)
assert any(n["missing_go_to_left"] for s in a["estimator"]["state"]["stages"] for n in s["nodes"])
hgb104_bin = Pipeline([("est", HistGradientBoostingClassifier(max_iter=7, max_depth=3,
                                                            random_state=42, early_stopping=False))]).fit(xh104, yhb104)
a = assert_lot1_parity(hgb104_bin, feats104, xh104_test)
assert a["estimator"]["kind"] == "hist_gradient_boosting_classifier"
assert len(a["estimator"]["state"]["baseline"]) == 1 and len(a["estimator"]["state"]["stages"][0]) == 1
hgb104_mc = Pipeline([("est", HistGradientBoostingClassifier(max_iter=5, max_depth=3,
                                                           random_state=42, early_stopping=False))]).fit(xh104, yhm104)
a = assert_lot1_parity(hgb104_mc, feats104, xh104_test)
assert len(a["estimator"]["state"]["baseline"]) == 3 and len(a["estimator"]["state"]["stages"][0]) == 3
# float64 boundary rows on a bare regressor: exact threshold goes left (<=),
# nextafter float64 neighbors follow the float64 comparison (no binary32 cast).
t64h = a2 = None
bare_hist104 = Pipeline([("est", HistGradientBoostingRegressor(max_iter=3, max_depth=2, random_state=0,
                                                              early_stopping=False))]).fit(xh104, yh104)
a = assert_lot1_parity(bare_hist104, feats104, xh104[:5])
root = a["estimator"]["state"]["stages"][0]["nodes"][0]
t64h = float(root["threshold"])
boundary = np.array([
    [t64h, 0.0, 0.0, 0.0],
    [np.nextafter(t64h, np.inf), 0.0, 0.0, 0.0],
    [np.nextafter(t64h, -np.inf), 0.0, 0.0, 0.0],
    [np.nan, 0.0, 0.0, 0.0],
], dtype=np.float64)
assert_lot1_parity(bare_hist104, feats104, boundary)
# Rejections: native categorical splits, unsupported losses, interaction cst.
for bad, yy in ((HistGradientBoostingRegressor(loss="absolute_error", max_iter=2, early_stopping=False, random_state=0), np.abs(yh104)),
                (HistGradientBoostingRegressor(loss="poisson", max_iter=2, early_stopping=False, random_state=0), np.abs(yh104) + 1.0)):
    try:
        export_artifact(Pipeline([("est", bad)]).fit(xh104, yy), feats104)
        raise AssertionError("unsupported hist loss exported")
    except ValueError:
        pass
xh104_cat = xh104.copy()
xh104_cat[:, 0] = rng104.integers(0, 3, size=len(xh104)).astype(float)
try:
    export_artifact(Pipeline([("est", HistGradientBoostingClassifier(max_iter=5, max_depth=3, categorical_features=[0],
                                                                    early_stopping=False, random_state=0))]).fit(xh104_cat, yhb104), feats104)
    raise AssertionError("native categorical hist model exported")
except ValueError:
    pass
try:
    export_artifact(Pipeline([("est", HistGradientBoostingRegressor(max_iter=3, interaction_cst=[[0, 1]],
                                                                    early_stopping=False, random_state=0))]).fit(xh104, yh104), feats104)
    raise AssertionError("interaction-constrained hist model exported")
except ValueError:
    pass

# Review regressions: output-name propagation across chained ColumnTransformers,
# explicit passthrough branches, remainder complement and zero-width one-hot blocks.
import pandas as pd
from sklearn.preprocessing import FunctionTransformer
from export_sklearn import _resolve_columns

# Named selectors require known output names and resolve against them.
for cols, names in ((["age"], None), (["nope"], ["age", "income", "city"])):
    try:
        _resolve_columns(cols, 6, names)
    except ValueError:
        pass
    else:
        raise AssertionError("unresolvable named selector accepted")

df = pd.DataFrame({"age": xh[:, 0].astype(float), "income": xh[:, 1].astype(float), "city": xh[:, 2]})
ct1 = ColumnTransformer(
    [("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(sparse_output=False)), ["city"])],
    remainder="passthrough", verbose_feature_names_out=False)
ct2 = ColumnTransformer(
    [("scaled_age", make_pipeline(SimpleImputer(), StandardScaler()), ["age"])], remainder="drop")
chained = Pipeline([("ct1", ct1), ("ct2", ct2), ("est", LogisticRegression(max_iter=1000))])
chained.set_output(transform="pandas")
chained.fit(df, yh)
a = export_artifact(chained, ["age", "income", "city"])
ct1_out = a["steps"][0]["state"]
assert ct1_out["remainder"] == "passthrough" and ct1_out["remainder_columns"] == [0, 1]
ct2_out = a["steps"][1]["state"]
# "age" resolves against ct1's actual output names, landing at index 4.
assert ct2_out["branches"][0]["columns"] == [4], ct2_out["branches"][0]["columns"]
assert ct2_out["remainder_columns"] == [0, 1, 2, 3, 5]
assert a["steps"][1]["n_features_out"] == a["estimator"]["n_features_in"] == 1

# Explicit "passthrough" exports as passthrough even though sklearn fits it as
# an identity FunctionTransformer; arbitrary FunctionTransformer branches are rejected.
ct_ept = make_pipeline(ColumnTransformer(
    [("keep", "passthrough", [0]),
     ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(sparse_output=False)), [2])],
    remainder="drop"), LogisticRegression(max_iter=1000)).fit(xh, yh)
a = export_artifact(ct_ept, ["age", "income", "c"])
branches = a["steps"][0]["state"]["branches"]
assert branches[0]["name"] == "keep" and branches[0]["mode"] == "passthrough" and branches[0]["columns"] == [0]
fn_ct = make_pipeline(ColumnTransformer(
    [("f", FunctionTransformer(), [0, 1]),
     ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(sparse_output=False)), [2])],
    remainder="drop"), LogisticRegression(max_iter=1000)).fit(xh, yh)
try:
    export_artifact(fn_ct, ["age", "income", "c"])
except ValueError:
    pass
else:
    raise AssertionError("FunctionTransformer branch exported")

# drop="first" on a singleton category is a valid zero-width block; an
# all-singleton encoder has zero total width and is rejected at export.
xs2 = np.array([["a", "x"], ["b", "x"], ["a", "x"], ["b", "x"], ["a", "x"], ["b", "x"]], dtype=object)
ys2 = np.array([0, 1, 0, 1, 0, 1])
a = export_artifact(make_pipeline(OneHotEncoder(drop="first", sparse_output=False),
                                      LogisticRegression(max_iter=300)).fit(xs2, ys2), ["c0", "c1"])
assert a["steps"][0]["n_features_out"] == a["estimator"]["n_features_in"] == 1
xs_all = np.array([["x", "y"], ["x", "y"], ["x", "y"], ["x", "y"], ["x", "y"], ["x", "y"]], dtype=object)
try:
    export_artifact(make_pipeline(OneHotEncoder(drop="first", sparse_output=False),
                                     LogisticRegression(max_iter=300)).fit(xs_all, ys2), ["c0", "c1"])
except ValueError:
    pass
else:
    raise AssertionError("zero-width one-hot encoder exported")
# #85: bare supported preprocessors inside ColumnTransformer branches normalize
# to 1-step mode="pipeline" branches, with a wire artifact identical to the
# equivalent make_pipeline(...) branches; unsupported bare transformers stay
# rejected.
ct_bare = make_pipeline(ColumnTransformer(
    [("num", StandardScaler(), [0, 1]),
     ("cat", OneHotEncoder(sparse_output=False), [2])], remainder="drop"),
    LogisticRegression(max_iter=1000)).fit(xh, yh)
ct_pipe = make_pipeline(ColumnTransformer(
    [("num", make_pipeline(StandardScaler()), [0, 1]),
     ("cat", make_pipeline(OneHotEncoder(sparse_output=False)), [2])], remainder="drop"),
    LogisticRegression(max_iter=1000)).fit(xh, yh)
a_bare = export_artifact(ct_bare, ["age", "income", "c"])
a_pipe = export_artifact(ct_pipe, ["age", "income", "c"])
ab, ap = dict(a_bare), dict(a_pipe)
ab.pop("model_id")
ap.pop("model_id")
ew_b = ab["estimator"]["state"].pop("weights")
ew_p = ap["estimator"]["state"].pop("weights")
ei_b = ab["estimator"]["state"].pop("intercepts")
ei_p = ap["estimator"]["state"].pop("intercepts")
assert ab == ap
np.testing.assert_allclose(ew_b, ew_p, rtol=1e-9, atol=1e-12)
np.testing.assert_allclose(ei_b, ei_p, rtol=1e-9, atol=1e-12)
branches = a_bare["steps"][0]["state"]["branches"]
assert branches[0]["mode"] == "pipeline" and len(branches[0]["steps"]) == 1
assert branches[0]["steps"][0]["kind"] == "standard_scaler"
assert branches[1]["mode"] == "pipeline" and branches[1]["steps"][0]["kind"] == "one_hot_encoder"
assert a_bare["input_kinds"] == ["numeric", "numeric", "categorical"]
rejects_ct(transformers=[("n", Normalizer(), [0, 1])], remainder="drop")  # unsupported bare transformer

ct_duplicate = make_pipeline(
    ColumnTransformer([("num", StandardScaler(), [0, 0])], remainder="drop"),
    LogisticRegression(max_iter=1000),
).fit(xh, yh)
try:
    export_artifact(ct_duplicate, ["age", "income", "c"])
except ValueError as exc:
    assert str(exc) == "overlapping branch columns"
else:
    raise AssertionError("duplicate positions in a ColumnTransformer branch were exported")

# #85: input_kinds inference walks the whole chain (bare one-hot branch plus a
# following scaler step), not only pre[0].
xmix = np.array([[25.0, "paris"], [40.0, "lyon"], [52.0, "berlin"],
                 [33.0, "madrid"], [61.0, "paris"], [28.0, "lyon"]], dtype=object)
ct_chain = make_pipeline(
    ColumnTransformer([("cat", OneHotEncoder(sparse_output=False), [1])], remainder="passthrough"),
    StandardScaler(), LogisticRegression(max_iter=1000)).fit(xmix, yh)
a = export_artifact(ct_chain, ["age", "c"])
assert a["input_kinds"] == ["numeric", "categorical"]
assert a["steps"][0]["state"]["branches"][0]["mode"] == "pipeline"
assert a["steps"][0]["n_features_out"] == 4 + 1
assert a["steps"][1]["kind"] == "standard_scaler"
assert a["estimator"]["n_features_in"] == 5

# The canonical versionless API is the only export API.
a_canon = export_artifact(ct_model, ["age", "income", "c"])
assert export_artifact(ct_model, ["age", "income", "c"],
                       input_kinds=["numeric", "numeric", "categorical"]) == a_canon
import os
import tempfile
with tempfile.TemporaryDirectory() as td:
    p1 = os.path.join(td, "a.json")
    write_artifact_json(ct_model, ["age", "income", "c"], p1)
    with open(p1) as f1:
        assert json.load(f1) == a_canon
    previous_artifact = Path(p1).read_bytes()
    try:
        write_artifact_json(None, ["age", "income", "c"], p1)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid pipeline was written")
    assert Path(p1).read_bytes() == previous_artifact

# Importing from the repository root is also supported by the facade.
subprocess.run(
    [
        sys.executable, "-E", "-c",
        "from artifacts.export_sklearn import export_artifact, write_artifact_json; "
        "assert callable(export_artifact) and callable(write_artifact_json)",
    ],
    cwd=Path(__file__).resolve().parents[1],
    check=True,
)
print("Exporter contract and regenerated reference fixtures passed.")
