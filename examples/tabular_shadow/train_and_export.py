"""Train and export the cross-family shadow demo (scikit-learn 1.8.0).

Generates a small deterministic synthetic "churn" dataset (two numeric
columns, one categorical column, string class labels), fits a heterogeneous
champion (ColumnTransformer: SimpleImputer+StandardScaler on numeric,
SimpleImputer(most_frequent)+OneHotEncoder on categorical -> LogisticRegression)
and a cross-family challenger (SimpleImputer+RobustScaler on numeric,
SimpleImputer(most_frequent)+OrdinalEncoder on categorical ->
GradientBoostingClassifier), and exports both through the canonical exporter
into this directory as data-only `champion.json` / `challenger.json`.

It also writes `batch.json`: a curated mixed batch whose rows are verified
against a Python mirror of the default AdaptivePolicy trigger semantics, so
that running `shadow` on the batch triggers at least one `label_disagreement`,
one `missing_input` and one `extreme_zscore` while the healthy rows stay
un-escalated.

Usage:
  python3 examples/tabular_shadow/train_and_export.py [--out-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

assert sklearn.__version__ == "1.8.0", sklearn.__version__

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "artifacts"))
from export_sklearn import export_artifact, write_artifact_json  # noqa: E402

FEATURES = ["tenure_months", "monthly_charges", "plan"]
INPUT_KINDS = ["numeric", "numeric", "categorical"]
PLANS = ["free", "pro", "business"]
CLASSES = ["churn", "stay"]

# Default AdaptivePolicy thresholds mirrored for batch curation.
MAX_ABS_Z = 4.0
MIN_PROBA_MARGIN = 0.2
MAX_PROBA_DELTA = 0.15


def make_dataset():
    rng = np.random.default_rng(42)
    n = 96
    plan = np.array(PLANS, dtype=object)[rng.choice(3, n, p=[0.5, 0.35, 0.15])]
    base = {"free": 20.0, "pro": 55.0, "business": 120.0}
    monthly = np.array([base[p] + rng.normal(0.0, 6.0) for p in plan])
    tenure = np.clip(rng.normal(24.0, 14.0, n), 1.0, 72.0)
    logit = -2.2 + 0.045 * monthly + 2.0 * (plan == "free") - 0.06 * tenure
    p = 1.0 / (1.0 + np.exp(-logit))
    y = np.where(rng.uniform(size=n) < p, "churn", "stay").astype(object)
    x = np.empty((n, 3), dtype=object)
    x[:, 0] = tenure
    x[:, 1] = monthly
    x[:, 2] = plan
    x[3, 0] = np.nan
    x[7, 2] = np.nan
    return x, y


def build_champion(x, y):
    return Pipeline([
        ("ct", ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="mean"), StandardScaler()), [0, 1]),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(sparse_output=False)), [2]),
        ], remainder="drop")),
        ("est", LogisticRegression(max_iter=2000)),
    ]).fit(x, y)


def build_challenger(x, y):
    return Pipeline([
        ("ct", ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="mean"), RobustScaler()), [0, 1]),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OrdinalEncoder()), [2]),
        ], remainder="drop")),
        ("est", GradientBoostingClassifier(n_estimators=40, max_depth=3,
                                           learning_rate=0.1, random_state=42)),
    ]).fit(x, y)


def _as_batch_value(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, float, np.floating)):
        return round(float(v), 1)
    return str(v)


def candidate_rows(x):
    rows = [[_as_batch_value(v) for v in row] for row in x]
    for tenure in (6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0, 54.0, 60.0, 66.0, 72.0):
        for monthly in (15.0, 20.0, 25.0, 35.0, 45.0, 55.0, 65.0, 80.0, 95.0, 110.0, 125.0, 140.0):
            for plan in PLANS:
                rows.append([tenure, monthly, plan])
    for plan in PLANS:
        rows.append([48.0, 44.0, None])
        rows.append([None, 55.0, plan])
        rows.append([24.0, None, plan])
    for tenure in (85.7, 92.6, 99.5, -45.5):
        for plan in PLANS:
            rows.append([tenure, 55.0, plan])
    return rows


def trigger_set(row, champ_label, chall_label, champ_probs, chall_probs, mean, scale):
    t = set()
    if any(v is None for v in row):
        t.add("missing_input")
    z = max(0.0 if row[j] is None else abs((row[j] - mean[j]) / scale[j]) for j in range(2))
    if z >= MAX_ABS_Z:
        t.add("extreme_zscore")
    for probs in (champ_probs, chall_probs):
        top = np.sort(probs)[::-1]
        if len(top) >= 2 and top[0] - top[1] <= MIN_PROBA_MARGIN:
            t.add("low_margin")
    if champ_label != chall_label:
        t.add("label_disagreement")
    if float(np.max(np.abs(np.asarray(champ_probs) - np.asarray(chall_probs)))) >= MAX_PROBA_DELTA:
        t.add("score_delta")
    return t


def curate_batch(champion, challenger, x):
    scaler = champion.named_steps["ct"].named_transformers_["num"].named_steps["standardscaler"]
    mean, scale = scaler.mean_, scaler.scale_
    rows = candidate_rows(x)
    matrix = np.array([[np.nan if v is None else v for v in row] for row in rows], dtype=object)
    champ_label = champion.predict(matrix)
    chall_label = challenger.predict(matrix)
    champ_probs = champion.predict_proba(matrix)
    chall_probs = challenger.predict_proba(matrix)
    triggers = [trigger_set(rows[i], champ_label[i], chall_label[i], champ_probs[i], chall_probs[i], mean, scale)
                for i in range(len(rows))]

    def margins(i):
        out = []
        for probs in (champ_probs[i], chall_probs[i]):
            top = np.sort(probs)[::-1]
            out.append(float(top[0] - top[1]) if len(top) >= 2 else 1.0)
        return min(out)

    def delta(i):
        return float(np.max(np.abs(champ_probs[i] - chall_probs[i])))

    healthy, missing, extreme, disagreement = [], [], [], []
    for i in range(len(rows)):
        t = triggers[i]
        row = rows[i]
        if not t and margins(i) >= 0.3 and delta(i) <= 0.1:
            healthy.append(i)
        if t == {"missing_input"}:
            missing.append(i)
        if t == {"extreme_zscore"}:
            extreme.append(i)
        if "label_disagreement" in t and not ({"missing_input", "extreme_zscore"} & t):
            disagreement.append(i)

    def pick(candidates, predicate):
        for i in candidates:
            if predicate(i):
                return i
        raise SystemExit("curation failed: no candidate for %r" % (predicate,))

    chosen_healthy = []
    seen_plans, seen_labels = set(), set()
    for i in healthy:
        row = rows[i]
        if len(chosen_healthy) >= 4:
            break
        if row[2] in seen_plans and len(seen_plans) < 2:
            continue
        if champ_label[i] in seen_labels and len(seen_labels) < len(CLASSES):
            continue
        chosen_healthy.append(i)
        seen_plans.add(row[2])
        seen_labels.add(champ_label[i])
    if len(chosen_healthy) < 4 or len(seen_plans) < 2 or len(seen_labels) < 2:
        raise SystemExit("curation failed: not enough diverse healthy rows")

    batch = [rows[i] for i in chosen_healthy]
    batch.append(rows[pick(missing, lambda i: rows[i][2] is None)])
    batch.append(rows[pick(extreme, lambda i: True)])
    batch.append(rows[pick(disagreement, lambda i: "low_margin" not in triggers[i])])

    report = []
    for pos, row in enumerate(batch):
        i = rows.index(row)
        report.append({
            "row_index": pos,
            "row": row,
            "triggers": sorted(triggers[i]),
            "champion": str(champ_label[i]),
            "challenger": str(chall_label[i]),
        })
    counts = {"missing_input": 0, "extreme_zscore": 0, "low_margin": 0,
              "label_disagreement": 0, "score_delta": 0}
    disagreements = 0
    for r in report:
        for t in r["triggers"]:
            counts[t] += 1
        if "label_disagreement" in r["triggers"]:
            disagreements += 1
    expected = {
        "total_rows": len(batch),
        "triggered_rows": sum(1 for r in report if r["triggers"]),
        "label_disagreements": disagreements,
        "triggers": counts,
    }
    assert expected["triggered_rows"] == 3, expected
    assert counts["missing_input"] >= 1 and counts["extreme_zscore"] >= 1 and counts["label_disagreement"] >= 1, expected
    assert expected["label_disagreements"] >= 1, expected
    return batch, report, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    x, y = make_dataset()
    champion = build_champion(x, y)
    challenger = build_challenger(x, y)

    champion_artifact = export_artifact(champion, FEATURES, INPUT_KINDS)
    challenger_artifact = export_artifact(challenger, FEATURES, INPUT_KINDS)
    for artifact in (champion_artifact, challenger_artifact):
        assert artifact["features"] == FEATURES
        assert artifact["input_kinds"] == INPUT_KINDS
        assert artifact["estimator"]["state"]["classes"] == CLASSES

    write_artifact_json(champion, FEATURES, out / "champion.json", INPUT_KINDS)
    write_artifact_json(challenger, FEATURES, out / "challenger.json", INPUT_KINDS)

    batch, report, expected = curate_batch(champion, challenger, x)
    with open(out / "batch.json", "w", encoding="utf-8") as f:
        json.dump({"features": FEATURES, "rows": batch}, f, indent=2, allow_nan=False)
        f.write("\n")

    print(f"champion:   {champion_artifact['estimator']['kind']} model_id={champion_artifact['model_id']}")
    print(f"challenger: {challenger_artifact['estimator']['kind']} model_id={challenger_artifact['model_id']}")
    print(f"classes:    {CLASSES}")
    print(f"wrote {out / 'champion.json'}, {out / 'challenger.json'}, {out / 'batch.json'}")
    print("curated batch (default policy expectation):")
    print(json.dumps(expected, indent=2))
    for r in report:
        print(f"  row {r['row_index']}: {r['row']} -> {r['triggers']} champ={r['champion']} chall={r['challenger']}")


if __name__ == "__main__":
    main()
