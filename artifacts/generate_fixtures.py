"""Regenerate all committed fixtures through the canonical exporter; sklearn 1.8.0.

Usage:
  python artifacts/generate_fixtures.py [output_dir]
      Regenerate the committed layout under output_dir (default
      artifacts/fixtures): the reference artifacts iris.json, diabetes.json,
      binary.json and tree-smoke.json, the shared reference.json, the
      per-sample <name>_reference.json files (generated directory only) and
      the canonical v3/ fixtures with their oracle.json.
  python artifacts/generate_fixtures.py --tree-pipeline DIR
      Write the independent tree-pipeline parity pair (tree-pipeline.json and
      tree-pipeline-oracle.json) into DIR, used by the CI oracle probe.

Every artifact is produced by the single canonical export API
(export_artifact / write_artifact_json); the reference values are computed
independently with scikit-learn 1.8.0.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, OneHotEncoder, OrdinalEncoder
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor

assert sklearn.__version__ == "1.8.0", sklearn.__version__

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_sklearn import export_artifact, write_artifact_json

IRIS_FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
DIABETES_FEATURES = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]


def build_reference_fixtures():
    """The three reference models: 80/20 seed-42 split, one missing training
    cell, two held-out rows (one missing, one complete)."""
    out = {}
    for name in ("iris", "diabetes", "binary"):
        d = load_diabetes() if name == "diabetes" else load_iris()
        x, y = d.data.copy(), d.target.copy()
        if name == "binary":
            x, y = x[y < 2], y[y < 2]
        train, test, yt, _ = train_test_split(x, y, test_size=0.2, random_state=42,
                                             stratify=None if name == "diabetes" else y)
        for missing in (False, True):
            xt, xs = train.copy(), test[:2].copy()
            if missing:
                xt[0, 0] = np.nan
                xs[0, 0] = np.nan
            est = LinearRegression() if name == "diabetes" else LogisticRegression(max_iter=10000, tol=1e-10)
            p = make_pipeline(SimpleImputer(), StandardScaler(), est).fit(xt, yt)
            stem = name if missing else name + "_clean"
            imputed = p[0].transform(xs)
            scaled = p[1].transform(imputed)
            reference = dict(input=[[None if np.isnan(v) else float(v) for v in row] for row in xs],
                             imputed=imputed.tolist(), scaled=scaled.tolist(),
                             prediction=p.predict(xs).tolist(),
                             probs=None if name == "diabetes" else p.predict_proba(xs).tolist())
            out[stem] = (p, d.feature_names, reference)
    return out


def build_tree_smoke():
    """Tiny deterministic tree pipeline: one feature, identity preprocessing,
    root split at 0 with a mixed left leaf and a pure right leaf."""
    x = np.array([[-1.0], [1.0], [1.0], [-1.0]])
    # Left of the root split (x <= 0) holds one sample per class -> [0.5, 0.5];
    # right holds two class-7 samples -> [0, 1]. Mean 0 and population std 1
    # keep the fitted imputer/scaler at 0/1.
    y = np.array([-3, 7, 7, 7])
    p = make_pipeline(SimpleImputer(), StandardScaler(),
                      DecisionTreeClassifier(max_depth=1, random_state=42)).fit(x, y)
    return p, ["x"]


def generate_tree_pipeline(out: Path):
    """Independent sklearn pipeline parity fixture (including imputation/scaling)."""
    x = np.array([[-3.,0.],[-2.,1.],[-1.,2.],[0.,np.nan],[1.,4.],[2.,5.],[3.,6.]])
    y = np.array([-3,-3,2,2,7,7,7])
    p = make_pipeline(SimpleImputer(),StandardScaler(),DecisionTreeClassifier(max_depth=2,random_state=42)).fit(x,y)
    features = ["a","b"]
    rows = [[None,1.],[-3.,0.],[-0.5,2.],[1.,None],[3.,6.]]
    test = np.array(rows,dtype=np.float64)
    write_artifact_json(p,features,out/"tree-pipeline.json")
    (out/"tree-pipeline-oracle.json").write_text(json.dumps(dict(input_json=json.dumps(dict(features=features,rows=rows)),labels=p.predict(test).tolist(),probs=p.predict_proba(test).tolist()),allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=None)
    parser.add_argument("--tree-pipeline", type=Path, default=None)
    args = parser.parse_args()
    if args.tree_pipeline is not None:
        args.tree_pipeline.mkdir(parents=True, exist_ok=True)
        generate_tree_pipeline(args.tree_pipeline)
        print(f"wrote {args.tree_pipeline / 'tree-pipeline.json'} and tree-pipeline-oracle.json")
        return
    out = args.out if args.out is not None else Path("artifacts/fixtures")
    out.mkdir(parents=True, exist_ok=True)

    reference = {}
    for stem, (p, features, ref) in build_reference_fixtures().items():
        write_artifact_json(p, features, out / (stem + ".json"))
        (out / (stem + "_reference.json")).write_text(json.dumps(ref, indent=2, allow_nan=False) + "\n")
        if stem in ("iris", "diabetes", "binary"):
            reference[stem] = {k: v for k, v in ref.items() if k != "input"}
        print(f"wrote {out / (stem + '.json')}")
    (out / "reference.json").write_text(json.dumps(reference, indent=2, allow_nan=False) + "\n")
    print(f"wrote {out / 'reference.json'}")

    p, features = build_tree_smoke()
    write_artifact_json(p, features, out / "tree-smoke.json")
    print(f"wrote {out / 'tree-smoke.json'}")

    v3 = out / "v3"
    v3.mkdir(parents=True, exist_ok=True)
    oracle = {}
    for name, (pipeline, feats, kinds, batch) in build_fixtures().items():
        artifact = export_artifact(pipeline, feats, kinds)
        with open(v3 / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(artifact, f, indent=2, allow_nan=False)
            f.write("\n")
        if hasattr(pipeline, "feature_names_in_"):
            import pandas as pd
            x = pd.DataFrame([[np.nan if v is None else v for v in row] for row in batch["rows"]],
                             columns=feats)
        else:
            x = _batch_matrix(batch)
        pred = pipeline.predict(x)
        entry = {"input": batch, "is_classifier": hasattr(pipeline, "predict_proba")}
        if entry["is_classifier"]:
            cl = np.asarray(pipeline.classes_)
            if cl.dtype.kind in "OUS":
                entry["predict_labels"] = [str(v) for v in pred]
            else:
                entry["predict_labels"] = [int(v) for v in pred]
            entry["predict_proba"] = pipeline.predict_proba(x).tolist()
        else:
            entry["predict_values"] = [float(v) for v in pred]
        oracle[name] = entry
        print(f"wrote {v3 / (name + '.json')}")
    with open(v3 / "oracle.json", "w", encoding="utf-8") as f:
        json.dump(oracle, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"wrote {v3 / 'oracle.json'}")


def _iris_with_missing():
    x, y = load_iris(return_X_y=True)
    rng = np.random.default_rng(42)
    x_train, y_train = x.copy(), y.copy()
    x_train[3, 0] = np.nan
    x_train[17, 2] = np.nan
    return x_train, y_train, rng


def _diabetes_with_missing():
    x, y = load_diabetes(return_X_y=True)
    x_train, y_train = x.copy(), y.copy()
    x_train[5, 2] = np.nan
    return x_train, y_train


def build_fixtures():
    fixtures = {}

    # 0-step pipeline: bare LinearRegression on complete numeric data.
    xd, yd = _diabetes_with_missing()
    xd = np.delete(xd, 5, axis=0)
    yd = np.delete(yd, 5)
    lin = Pipeline([("est", LinearRegression())]).fit(xd, yd)
    rows = [[float(v) for v in xd[0]], [float(v) for v in xd[1]]]
    fixtures["v3-linear-nosteps"] = (
        lin, DIABETES_FEATURES, None,
        {"features": DIABETES_FEATURES, "rows": rows},
    )

    # 1-step pipeline: StandardScaler -> LogisticRegression on clean Iris.
    xi_clean, yi_clean = load_iris(return_X_y=True)
    xi, yi, _ = _iris_with_missing()
    scaler_logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(xi_clean, yi_clean)
    rows = [[float(v) for v in xi_clean[0]], [float(v) for v in xi_clean[50]]]
    fixtures["v3-logreg-scaler"] = (
        scaler_logreg, IRIS_FEATURES, None,
        {"features": IRIS_FEATURES, "rows": rows},
    )

    # Multi-step pipeline: SimpleImputer(mean) -> StandardScaler -> LogisticRegression.
    imp_scale_logreg = make_pipeline(
        SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression(max_iter=500)
    ).fit(xi, yi)
    rows = [[None, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]]
    fixtures["v3-logreg-impute-scale"] = (
        imp_scale_logreg, IRIS_FEATURES, None,
        {"features": IRIS_FEATURES, "rows": rows},
    )

    # 1-step pipeline without a scaler: SimpleImputer -> DecisionTreeClassifier.
    imp_tree = make_pipeline(SimpleImputer(strategy="mean"),
                             DecisionTreeClassifier(max_depth=3, random_state=42)).fit(xi, yi)
    rows = [[None, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]]
    fixtures["v3-tree-impute"] = (
        imp_tree, IRIS_FEATURES, None,
        {"features": IRIS_FEATURES, "rows": rows},
    )

    # 1-step pipeline: SimpleImputer -> LinearRegression on diabetes.
    xd2, yd2 = _diabetes_with_missing()
    imp_lin = make_pipeline(SimpleImputer(strategy="mean"), LinearRegression()).fit(xd2, yd2)
    rows = [[None] + [float(v) for v in xd2[0, 1:]], [float(v) for v in xd2[1]]]
    fixtures["v3-linreg-impute"] = (
        imp_lin, DIABETES_FEATURES, None,
        {"features": DIABETES_FEATURES, "rows": rows},
    )

    # Extended numeric imputer strategies (#74).
    med = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        LogisticRegression(max_iter=500)).fit(xi, yi)
    fixtures["v3-impute-median-scale-logreg"] = (
        med, IRIS_FEATURES, None, {"features": IRIS_FEATURES, "rows": [[None, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]]},
    )
    mf_tree = make_pipeline(SimpleImputer(strategy="most_frequent"),
                            DecisionTreeClassifier(max_depth=3, random_state=42)).fit(xi, yi)
    fixtures["v3-impute-most-frequent-tree"] = (
        mf_tree, IRIS_FEATURES, None, {"features": IRIS_FEATURES, "rows": [[None, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]]},
    )
    const_lin = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1.0),
                              LinearRegression()).fit(xd2, yd2)
    fixtures["v3-impute-constant-linreg"] = (
        const_lin, DIABETES_FEATURES, None,
        {"features": DIABETES_FEATURES, "rows": [[None] + [float(v) for v in xd2[0, 1:]], [float(v) for v in xd2[1]]]},
    )

    # Categorical data with a missing training cell (#74 string imputer + OHE).
    colors = ["red", "green", "blue", "red", "green", "blue", "red", "green", "blue", "red", "green", "blue"]
    sizes = ["S", "M", "L", "M", "L", "S", "S", "M", "L", "M", "L", "S"]
    ycat = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1])
    xcat = np.array([[c, s] for c, s in zip(colors, sizes)], dtype=object)
    xcat_miss = xcat.copy()
    xcat_miss[0, 0] = np.nan
    cat_features = ["color", "size"]
    str_imp_ohe = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(sparse_output=False), LogisticRegression(max_iter=500)
    ).fit(xcat_miss, ycat)
    fixtures["v3-strimpute-ohe-logreg"] = (
        str_imp_ohe, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [[None, "M"], ["blue", "L"], ["red", None]]},
    )
    ohe_drop = make_pipeline(OneHotEncoder(drop="first", sparse_output=False), LogisticRegression(max_iter=500)).fit(xcat, ycat)
    fixtures["v3-ohe-drop-first"] = (
        ohe_drop, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [["red", "S"], ["blue", "L"]]},
    )
    ohe_bin = make_pipeline(OneHotEncoder(drop="if_binary", sparse_output=False), LogisticRegression(max_iter=500)).fit(xcat, ycat)
    fixtures["v3-ohe-if-binary"] = (
        ohe_bin, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [["green", "M"], ["red", "S"]]},
    )
    ohe_ignore = make_pipeline(OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                               LogisticRegression(max_iter=500)).fit(xcat, ycat)
    fixtures["v3-ohe-ignore-unseen"] = (
        ohe_ignore, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [["purple", "XL"], ["red", "S"]]},
    )
    ohe_error = make_pipeline(OneHotEncoder(handle_unknown="error", sparse_output=False),
                              LogisticRegression(max_iter=500)).fit(xcat, ycat)
    fixtures["v3-ohe-error"] = (
        ohe_error, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [["red", "S"], ["blue", "L"]]},
    )
    xint = np.array([[1, 2], [2, 3], [3, 1], [1, 3], [2, 1], [3, 2], [1, 1], [2, 2], [3, 3], [1, 2], [2, 3], [3, 1]],
                    dtype=np.int64)
    ohe_int = make_pipeline(OneHotEncoder(sparse_output=False), LogisticRegression(max_iter=500)).fit(xint, ycat)
    fixtures["v3-ohe-int-categories"] = (
        ohe_int, ["code_a", "code_b"], ["categorical", "categorical"],
        {"features": ["code_a", "code_b"], "rows": [[1, 2], [3, 3]]},
    )

    # #75: heterogeneous numeric + categorical ColumnTransformer pipelines.
    rng = np.random.default_rng(7)
    n = 24
    age = rng.uniform(20.0, 60.0, n)
    income = rng.uniform(30.0, 90.0, n) * 1000.0
    cities = np.array(["paris", "lyon", "berlin", "madrid"], dtype=object)[rng.integers(0, 4, n)]
    xh = np.empty((n, 3), dtype=object)
    xh[:, 0] = age
    xh[:, 1] = income
    xh[:, 2] = cities
    xh[2, 0] = np.nan
    xh[5, 2] = np.nan
    yh = (age + income / 1000.0 > 80.0).astype(int)
    hetero_features = ["age", "income", "city"]
    hetero_kinds = ["numeric", "numeric", "categorical"]
    ct = ColumnTransformer(
        [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop",
    )
    hetero_rows = [[None, 55000.0, "paris"], [30.0, None, None], [45.0, 60000.0, "berlin"]]
    ct_logreg = Pipeline([("ct", ct), ("est", LogisticRegression(max_iter=1000))]).fit(xh, yh)
    fixtures["v3-ct-hetero-logreg"] = (
        ct_logreg, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": hetero_rows},
    )
    ct_tree = Pipeline([("ct", ColumnTransformer(
        [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop")),
        ("est", DecisionTreeClassifier(max_depth=4, random_state=42))]).fit(xh, yh)
    fixtures["v3-ct-hetero-tree"] = (
        ct_tree, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": hetero_rows},
    )
    xh_pt = xh.copy()
    xh_pt[2, 0] = 35.0  # passthrough remainder column must be complete
    xh_pt[3, 1] = np.nan  # dropped column may hold missing values
    ct_pt = Pipeline([("ct", ColumnTransformer(
        [("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2]),
         ("dropme", "drop", [1])],
        remainder="passthrough")),
        ("est", LogisticRegression(max_iter=1000))]).fit(xh_pt, yh)
    # The passthrough remainder column (age) must be complete in the batch.
    pt_rows = [[25.0, None, "lyon"], [None if False else 40.0, 70000.0, None], [52.0, 30000.0, "madrid"]]
    fixtures["v3-ct-passthrough-remainder"] = (
        ct_pt, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": pt_rows},
    )
    ct_scale = Pipeline([("ct", ColumnTransformer(
        [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop")),
        ("scale", StandardScaler()),
        ("est", LogisticRegression(max_iter=1000))]).fit(xh, yh)
    fixtures["v3-ct-then-scaler-logreg"] = (
        ct_scale, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": hetero_rows},
    )

    # #76: end-to-end heterogeneous pipelines feeding a RandomForestClassifier.
    ct_forest = Pipeline([("ct", ColumnTransformer(
        [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop")),
        ("est", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=42))]).fit(xh, yh)
    fixtures["v3-ct-hetero-forest"] = (
        ct_forest, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": hetero_rows},
    )
    forest = make_pipeline(SimpleImputer(), StandardScaler(),
                           RandomForestClassifier(n_estimators=8, max_depth=4, random_state=42)).fit(xi, yi)
    fixtures["v3-forest-impute-scale"] = (
        forest, IRIS_FEATURES, None,
        {"features": IRIS_FEATURES, "rows": [[None, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]]},
    )
    # A second forest (different seed) for shadow disagreement/delta checks.
    forest_b = make_pipeline(SimpleImputer(), StandardScaler(),
                             RandomForestClassifier(n_estimators=8, max_depth=3, random_state=7)).fit(xi, yi)
    fixtures["v3-forest-impute-scale-b"] = (
        forest_b, IRIS_FEATURES, None,
        {"features": IRIS_FEATURES, "rows": [[None, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]]},
    )

    # Review regressions: two independent scaler branches (Adaptive z-score
    # aggregation must not depend on branch order).
    ct_two = Pipeline([("ct", ColumnTransformer(
        [("a", make_pipeline(SimpleImputer(), StandardScaler()), [0]),
         ("b", make_pipeline(SimpleImputer(), StandardScaler()), [1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop")),
        ("est", LogisticRegression(max_iter=1000))]).fit(xh, yh)
    fixtures["v3-ct-two-scalers"] = (
        ct_two, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": [[1e9, 55000.0, "paris"], [30.0, 40000.0, "lyon"]]},
    )

    # Review regression: explicit "passthrough" branch (fitted as an identity
    # FunctionTransformer by sklearn) must export as passthrough.
    xh_ept = xh.copy()
    xh_ept[2, 0] = 35.0  # explicit passthrough column must be complete
    ct_explicit_pt = Pipeline([("ct", ColumnTransformer(
        [("keep", "passthrough", [0]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop")),
        ("est", LogisticRegression(max_iter=1000))]).fit(xh_ept, yh)
    # The passthrough column (age) must be complete in the batch.
    ept_rows = [[25.0, None, "lyon"], [40.0, 70000.0, None], [52.0, 30000.0, "madrid"]]
    fixtures["v3-ct-explicit-passthrough"] = (
        ct_explicit_pt, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": ept_rows},
    )

    # Review regression: drop="first" on a singleton category is a valid
    # zero-width block when the total output width stays positive.
    xs = np.array([["a", "x"], ["b", "x"], ["a", "x"], ["b", "x"], ["a", "x"], ["b", "x"]], dtype=object)
    ys = np.array([0, 1, 0, 1, 0, 1])
    ohe_singleton = make_pipeline(OneHotEncoder(drop="first", sparse_output=False),
                                  LogisticRegression(max_iter=500)).fit(xs, ys)
    fixtures["v3-ohe-drop-singleton"] = (
        ohe_singleton, ["c0", "c1"], ["categorical", "categorical"],
        {"features": ["c0", "c1"], "rows": [["a", "x"], ["b", "x"]]},
    )

    # Review regression: chained ColumnTransformers with named selectors after
    # a reordering first CT; names must resolve against the actual output
    # feature names of the preceding step (age lands at output index 4).
    import pandas as pd
    df = pd.DataFrame({"age": age, "income": income, "city": cities})
    df.loc[2, "age"] = np.nan
    df.loc[5, "city"] = np.nan
    ct1 = ColumnTransformer(
        [("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), ["city"])],
        remainder="passthrough", verbose_feature_names_out=False)
    ct2 = ColumnTransformer(
        [("scaled_age", make_pipeline(SimpleImputer(), StandardScaler()), ["age"])],
        remainder="drop")
    chained = Pipeline([("ct1", ct1), ("ct2", ct2),
                        ("est", LogisticRegression(max_iter=1000))])
    chained.set_output(transform="pandas")
    chained.fit(df, yh)
    fixtures["v3-ct-chained"] = (
        chained, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": [[None, None, "paris"], [30.0, 55000.0, None]]},
    )

    # #99: affine scalers (MinMax with clip, Robust with relaxed flags,
    # MaxAbs, StandardScaler with_mean/with_std=False) and column selectors
    # (VarianceThreshold, SelectKBest), standalone and inside ColumnTransformer.
    iris_rows = {"features": IRIS_FEATURES, "rows": [[None, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]]}
    diab_rows = {"features": DIABETES_FEATURES,
                 "rows": [[None] + [float(v) for v in xd2[0, 1:]], [float(v) for v in xd2[1]]]}
    mm_logreg = make_pipeline(SimpleImputer(strategy="mean"), MinMaxScaler(),
                              LogisticRegression(max_iter=500)).fit(xi, yi)
    fixtures["v3-minmax-scaler-logreg"] = (mm_logreg, IRIS_FEATURES, None, iris_rows)
    mm_clip = make_pipeline(SimpleImputer(strategy="mean"),
                            MinMaxScaler(feature_range=(-1.0, 2.0), clip=True),
                            LinearRegression()).fit(xd2, yd2)
    fixtures["v3-minmax-clip-linreg"] = (mm_clip, DIABETES_FEATURES, None, diab_rows)
    ss_nomean = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(with_mean=False),
                              LogisticRegression(max_iter=500)).fit(xi, yi)
    fixtures["v3-standard-nomean-logreg"] = (ss_nomean, IRIS_FEATURES, None, iris_rows)
    ss_nostd = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(with_std=False),
                             LinearRegression()).fit(xd2, yd2)
    fixtures["v3-standard-nostd-linreg"] = (ss_nostd, DIABETES_FEATURES, None, diab_rows)
    rb = make_pipeline(SimpleImputer(strategy="mean"), RobustScaler(),
                       LogisticRegression(max_iter=500)).fit(xi, yi)
    fixtures["v3-robust-scaler-logreg"] = (rb, IRIS_FEATURES, None, iris_rows)
    rb_nc = make_pipeline(SimpleImputer(strategy="mean"),
                          RobustScaler(with_centering=False, with_scaling=False), MaxAbsScaler(),
                          LogisticRegression(max_iter=500)).fit(xi, yi)
    fixtures["v3-robust-nocenter-maxabs-logreg"] = (rb_nc, IRIS_FEATURES, None, iris_rows)
    vt = make_pipeline(SimpleImputer(strategy="mean"), VarianceThreshold(threshold=0.05),
                       LogisticRegression(max_iter=500)).fit(xi, yi)
    fixtures["v3-variance-selector-logreg"] = (vt, IRIS_FEATURES, None, iris_rows)
    skb = make_pipeline(SimpleImputer(strategy="mean"), SelectKBest(f_classif, k=2),
                        LogisticRegression(max_iter=500)).fit(xi, yi)
    fixtures["v3-selectkbest-logreg"] = (skb, IRIS_FEATURES, None, iris_rows)
    xh99 = xh.copy()
    xh99[2, 0] = 35.0  # bare MinMaxScaler branch columns must be complete
    hetero_rows99 = {"features": hetero_features, "rows": [[25.0, 55000.0, "paris"], [30.0, 40000.0, None]]}
    ct_aff = Pipeline([("ct", ColumnTransformer(
        [("mm", MinMaxScaler(), [0, 1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop")),
        ("sel", VarianceThreshold(threshold=0.0)),
        ("est", LogisticRegression(max_iter=1000))]).fit(xh99, yh)
    fixtures["v3-ct-minmax-selector-logreg"] = (ct_aff, hetero_features, hetero_kinds, hetero_rows99)
    ct_sel = Pipeline([("ct", ColumnTransformer(
        [("sel", make_pipeline(VarianceThreshold(threshold=0.0), StandardScaler()), [0, 1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(sparse_output=False)), [2])],
        remainder="drop")),
        ("est", LogisticRegression(max_iter=1000))]).fit(xh99, yh)
    fixtures["v3-ct-branch-selector-logreg"] = (ct_sel, hetero_features, hetero_kinds, hetero_rows99)

    # #100: dense OrdinalEncoder — string and integer categories,
    # handle_unknown error/use_encoded_value, encoded_missing_value sentinel,
    # standalone and inside ColumnTransformer branches.
    ord_logreg = make_pipeline(OrdinalEncoder(), LogisticRegression(max_iter=500)).fit(xcat, ycat)
    fixtures["v3-ordinal-logreg"] = (
        ord_logreg, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [["red", "S"], ["blue", "L"]]},
    )
    # Fitted without NaN (has_missing_category=false): the null batch row is an
    # unseen category and maps to unknown_value (-1), exactly like sklearn.
    ord_ue = make_pipeline(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                           LogisticRegression(max_iter=500)).fit(xcat, ycat)
    fixtures["v3-ordinal-use-encoded"] = (
        ord_ue, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [["purple", "XL"], ["red", "S"], [None, "M"]]},
    )
    ord_int = make_pipeline(OrdinalEncoder(), LogisticRegression(max_iter=500)).fit(xint, ycat)
    fixtures["v3-ordinal-int-categories"] = (
        ord_int, ["code_a", "code_b"], ["categorical", "categorical"],
        {"features": ["code_a", "code_b"], "rows": [[1, 2], [3, 3]]},
    )
    strimp_ord = make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder(),
                               LogisticRegression(max_iter=500)).fit(xcat_miss, ycat)
    fixtures["v3-strimpute-ordinal-logreg"] = (
        strimp_ord, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [[None, "M"], ["blue", "L"], ["red", None]]},
    )
    # encoded_missing_value sentinel: the encoder is fitted with a NaN cell (the
    # NaN category is covered by encoded_missing_value), and the batch holds a
    # null row.
    xcat_emv = xcat.copy()
    xcat_emv[0, 0] = np.nan
    ord_emv = make_pipeline(OrdinalEncoder(encoded_missing_value=-1.0),
                            LogisticRegression(max_iter=500)).fit(xcat_emv, ycat)
    fixtures["v3-ordinal-missing-sentinel"] = (
        ord_emv, cat_features, ["categorical", "categorical"],
        {"features": cat_features, "rows": [[None, "M"], ["green", "L"]]},
    )
    # ColumnTransformer: string-imputed ordinal branch -> decision tree, and a
    # bare OrdinalEncoder branch -> random forest.
    ct_ord = Pipeline([("ct", ColumnTransformer(
        [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
         ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder()), [2])],
        remainder="drop")),
        ("est", DecisionTreeClassifier(max_depth=4, random_state=42))]).fit(xh, yh)
    fixtures["v3-ct-ordinal-tree"] = (
        ct_ord, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": hetero_rows},
    )
    xh_ord = xh.copy()
    xh_ord[5, 2] = "lyon"  # bare ordinal branch columns must be complete
    ct_ord_f = Pipeline([("ct", ColumnTransformer(
        [("num", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
         ("cat", OrdinalEncoder(), [2])],
        remainder="drop")),
        ("est", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=42))]).fit(xh_ord, yh)
    fixtures["v3-ct-ordinal-forest"] = (
        ct_ord_f, hetero_features, hetero_kinds,
        {"features": hetero_features, "rows": [[25.0, 55000.0, "paris"], [30.0, 40000.0, "berlin"]]},
    )

    # #101: string class labels on LogisticRegression, DecisionTreeClassifier
    # and RandomForestClassifier — multiclass (iris names) and binary
    # (approved/rejected).
    iris_names = np.array(["setosa", "versicolor", "virginica"], dtype=object)
    ys = iris_names[yi]
    str_logreg = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                               LogisticRegression(max_iter=500)).fit(xi, ys)
    fixtures["v3-strlabels-logreg"] = (str_logreg, IRIS_FEATURES, None, iris_rows)
    str_tree = make_pipeline(SimpleImputer(strategy="mean"),
                             DecisionTreeClassifier(max_depth=3, random_state=42)).fit(xi, ys)
    fixtures["v3-strlabels-tree"] = (str_tree, IRIS_FEATURES, None, iris_rows)
    str_forest = make_pipeline(SimpleImputer(), StandardScaler(),
                               RandomForestClassifier(n_estimators=8, max_depth=4, random_state=42)).fit(xi, ys)
    fixtures["v3-strlabels-forest"] = (str_forest, IRIS_FEATURES, None, iris_rows)
    mask = yi < 2
    ybin_str = np.array(["rejected", "approved"], dtype=object)[yi[mask]]
    str_bin = make_pipeline(SimpleImputer(), StandardScaler(),
                            LogisticRegression(max_iter=300)).fit(xi[mask], ybin_str)
    fixtures["v3-strlabels-binary-logreg"] = (str_bin, IRIS_FEATURES, None, iris_rows)

    # #102: regression trees and forests (DecisionTreeRegressor,
    # RandomForestRegressor, ExtraTreesRegressor) on diabetes.
    tree_reg = make_pipeline(SimpleImputer(strategy="mean"),
                             DecisionTreeRegressor(max_depth=3, random_state=42)).fit(xd2, yd2)
    fixtures["v3-tree-regressor"] = (tree_reg, DIABETES_FEATURES, None, diab_rows)
    forest_reg = make_pipeline(SimpleImputer(), StandardScaler(),
                               RandomForestRegressor(n_estimators=8, max_depth=4, random_state=42)).fit(xd2, yd2)
    fixtures["v3-forest-regressor"] = (forest_reg, DIABETES_FEATURES, None, diab_rows)
    et_reg = make_pipeline(SimpleImputer(strategy="mean"),
                           ExtraTreesRegressor(n_estimators=6, max_depth=4, random_state=0)).fit(xd2, yd2)
    fixtures["v3-extratrees-regressor"] = (et_reg, DIABETES_FEATURES, None, diab_rows)

    # #103: gradient boosting — regressor on diabetes, binary and multiclass
    # classifiers on iris (constant prior init, stage trees reuse the
    # regression-tree core).
    gb_reg = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                           GradientBoostingRegressor(n_estimators=6, max_depth=2, learning_rate=0.1,
                                                     random_state=42)).fit(xd2, yd2)
    fixtures["v3-gb-regressor"] = (gb_reg, DIABETES_FEATURES, None, diab_rows)
    mask2 = yi < 2
    gb_bin = make_pipeline(SimpleImputer(), StandardScaler(),
                           GradientBoostingClassifier(n_estimators=6, max_depth=2, learning_rate=0.1,
                                                      random_state=42)).fit(xi[mask2], yi[mask2])
    fixtures["v3-gb-binary"] = (gb_bin, IRIS_FEATURES, None, iris_rows)
    gb_multi = make_pipeline(SimpleImputer(), StandardScaler(),
                             GradientBoostingClassifier(n_estimators=5, max_depth=2, learning_rate=0.1,
                                                        random_state=42)).fit(xi, yi)
    fixtures["v3-gb-multiclass"] = (gb_multi, IRIS_FEATURES, None, iris_rows)

    # #104: HistGradientBoosting with native NaN routing — 0-step pipelines
    # (no imputer); training data and batches contain NaN/null cells.
    hist_reg = Pipeline([("est", HistGradientBoostingRegressor(max_iter=6, max_depth=3,
                                                               learning_rate=0.1, random_state=42,
                                                               early_stopping=False))]).fit(xd2, yd2)
    fixtures["v3-histgb-regressor"] = (hist_reg, DIABETES_FEATURES, None, diab_rows)
    hist_bin = Pipeline([("est", HistGradientBoostingClassifier(max_iter=6, max_depth=3,
                                                                 random_state=42,
                                                                 early_stopping=False))]).fit(xi[mask2], yi[mask2])
    fixtures["v3-histgb-binary"] = (hist_bin, IRIS_FEATURES, None, iris_rows)
    hist_multi = Pipeline([("est", HistGradientBoostingClassifier(max_iter=5, max_depth=3,
                                                                   random_state=42,
                                                                   early_stopping=False))]).fit(xi, yi)
    fixtures["v3-histgb-multiclass"] = (hist_multi, IRIS_FEATURES, None, iris_rows)
    return fixtures




def _batch_matrix(batch):
    has_string = any(isinstance(v, str) for row in batch["rows"] for v in row)
    rows = [[np.nan if v is None else v for v in row] for row in batch["rows"]]
    if has_string:
        return np.array(rows, dtype=object)
    return np.array(rows, dtype=np.float64)


if __name__ == "__main__":
    main()


