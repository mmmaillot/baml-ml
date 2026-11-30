"""Assertions and forensic queries for the unmodified native runtime."""

import copy
import math
from pathlib import Path

SPAN_QUERY = """SELECT span_id, parent_span_id, span_name, status,
       input_args, output_value, error_value, context_metadata
FROM spans ORDER BY start_time"""
SPAN_FIELDS = ("id", "parent", "name", "status", "inputs", "output", "error", "metadata")
HERE = Path(__file__).resolve().parent


def spans(rows):
    return [dict(zip(SPAN_FIELDS, row, strict=True)) for row in rows]


def named(records, name):
    return [span for span in records if span["name"] == f"user.{name}"]


def one(records, name):
    match = named(records, name)
    assert len(match) == 1, (name, len(match))
    return match[0]


def tagged(span, key):
    return span["metadata"].get(f"baml_ml.{key}")


def payload_free(span):
    return all(span[field] is None for field in ("inputs", "output", "error"))


def snapshot_ids(records, expected):
    loads = named(records, expected)
    snapshots = [span for span in loads if tagged(span, "lazy_snapshot") is True]
    assert all(payload_free(span) for span in loads if span not in snapshots)
    assert all(s["inputs"]["artifact"]["model_id"] == tagged(s, "model_id") for s in snapshots)
    return [(tagged(span, "model_id"), tagged(span, "shadow_role")) for span in snapshots]


def row_reasons(records, name):
    escalations = named(records, name)
    assert all(tagged(row, "escalated") is True and payload_free(row) for row in escalations)
    return [(tagged(row, "row_index"), tagged(row, "trigger_reasons")) for row in escalations]


def adaptive_calls(records):
    calls = []
    for root in named(records, "RunAdaptiveCells"):
        children = [span for span in records if span["parent"] == root["id"]]
        assert payload_free(root)
        assert tagged(root, "model_id")
        rows = row_reasons(children, "EscalatedRow")
        summaries = named(children, "AdaptiveSummary")
        assert len(summaries) <= 1
        summary = None
        if summaries:
            span = summaries[0]
            assert payload_free(span)
            summary = {key: tagged(span, key) for key in ("triggered_rows", "escalated_rows", "capped")}
            summary["triggers"] = {
                reason: tagged(span, f"triggers.{reason}") for reason in
                ("missing_input", "extreme_zscore", "low_margin", "label_disagreement", "score_delta",
                 "tree_disagreement")
            }
            assert summary["escalated_rows"] == len(rows)
        calls.append({"rows": rows, "summary": summary})
    assert sum(len(call["rows"]) for call in calls) == len(named(records, "EscalatedRow"))
    assert sum(call["summary"] is not None for call in calls) == len(named(records, "AdaptiveSummary"))
    return calls


def verify_adaptive_batch(records, expected, model_id, operation):
    names = ["ObservedImputeStep", "ObservedScaleStep", "ObservedDecisionScores",
             "ObservedLabels" if operation == "predict" else "ObservedSoftmax"]
    assert not named(records, "ObservedSoftmax" if operation == "predict" else "ObservedLabels")
    rows = named(records, "EscalatedRow")
    assert row_reasons(records, "EscalatedRow") == expected
    if expected:
        assert snapshot_ids(records, "PipelineModelLoaded") == [(model_id, None)]
        assert len(named(records, "PipelineModelLoaded")) == 2
    else:
        assert not snapshot_ids(records, "PipelineModelLoaded")
        assert len(named(records, "PipelineModelLoaded")) == 1
    root = one(records, "RunAdaptiveCells")
    main = one(records, "RunSelectiveModel")
    assert main["parent"] == root["id"] and payload_free(main)
    for name in names:
        calls = named(records, name)
        assert len(calls) == 1 + len(rows), name
        assert calls[0]["parent"] == main["id"] and payload_free(calls[0])
        for stage, row in zip(calls[1:], rows, strict=True):
            assert stage["parent"] == row["id"]
            assert tagged(stage, "model_id") == model_id
            assert tagged(stage, "row_index") == tagged(row, "row_index")
            assert tagged(stage, "trigger_reasons") == tagged(row, "trigger_reasons")
            assert_redacted(stage["inputs"])
            assert stage["output"] is not None


def assert_redacted(inputs):
    if "state" in inputs:
        assert inputs["state"]["value"] == {"$redacted": "declared"}


def strip_type_info(value):
    # Retain the encoded NaN/redaction markers, omit BTEL type definitions.
    if isinstance(value, dict):
        return {key: strip_type_info(item) for key, item in value.items()
                if key not in ("$class", "$def_id", "$definition")}
    if isinstance(value, list):
        return [strip_type_info(item) for item in value]
    return value


def canonical_artifact(kind, weights, intercepts, classes, model_id, nodes=None):
    """Single-feature versionless pipeline artifact with typed operators
    (imputer -> scaler -> estimator)."""
    if kind == "linear":
        state = {"weights": weights, "intercepts": intercepts}
    elif kind.startswith("logistic"):
        state = {"weights": weights, "intercepts": intercepts, "classes": classes}
    else:  # decision_tree_classifier
        state = {"classes": classes, "nodes": nodes or []}
    return {
        "source": "scikit-learn",
        "source_version": "1.8.0",
        "model_id": model_id,
        "features": ["x"],
        "input_kinds": [],
        "steps": [
            {"kind": "simple_imputer", "n_features_in": 1, "n_features_out": 1,
             "state": {"strategy": "mean", "value_kind": "numeric",
                       "statistics": [0.0], "fill_strings": []}},
            {"kind": "standard_scaler", "n_features_in": 1, "n_features_out": 1,
             "state": {"means": [0.0], "scales": [1.0], "with_mean": True, "with_std": True}},
        ],
        "estimator": {"kind": kind, "n_features_in": 1, "state": state},
    }


def verify_diffs(records, sql_rows, champion, challenger, operation):
    model_ids = {"champion": champion["model_id"], "challenger": challenger["model_id"]}
    kind = champion["estimator"]["kind"]
    tree = kind == "decision_tree_classifier"
    root = one(records, "ShadowBatch")
    for key, value in (("champion_model_id", model_ids["champion"]),
                       ("challenger_model_id", model_ids["challenger"]),
                       ("operation", operation), ("estimator_kind", kind),
                       ("champion_estimator_kind", kind),
                       ("challenger_estimator_kind", challenger["estimator"]["kind"])):
        assert tagged(root, key) == value
    assert payload_free(root)
    parent = one(records, "ShadowEscalatedRow")
    assert parent["parent"] == root["id"]
    assert row_reasons(records, "ShadowEscalatedRow")[0][0] == 0
    assert snapshot_ids(records, "PipelineModelLoaded") == [
        (model_ids[role], role) for role in model_ids
    ]
    main_passes = [span for span in named(records, "RunSelectiveModel") if span["parent"] == root["id"]]
    assert [tagged(span, "shadow_role") for span in main_passes] == list(model_ids)
    assert all(payload_free(span) for span in main_passes)
    for main in main_passes:
        stages = [span for span in records if span["parent"] == main["id"] and span["name"].startswith("user.Observed")]
        assert stages and all(payload_free(stage) for stage in stages)

    values = {}
    for index, name, role, model_id, inputs, output in sql_rows:
        assert index == 0 and model_id == model_ids[role]
        assert_redacted(inputs)
        stage = name.removeprefix("user.")
        assert stage not in values.setdefault(role, {})
        values[role][stage] = {"inputs": strip_type_info(inputs), "output": strip_type_info(output)}

    stages = ["ObservedImputeStep", "ObservedScaleStep"]
    if tree:
        stages.append("ObservedTreeTraversal")
    elif kind == "linear":
        stages.append("ObservedLinear")
    else:
        stages.extend(("ObservedDecisionScores", "ObservedSoftmax"))
    for role, expected in (("champion", 0.0), ("challenger", 2.0)):
        result = values[role]
        assert set(result) == set(stages)
        imputed = result["ObservedImputeStep"]
        scaled = result["ObservedScaleStep"]
        assert imputed["inputs"]["batch"]["dense"] == [[{"$float": "NaN"}]]
        assert (imputed["output"]["dense"] == scaled["inputs"]["batch"]["dense"]
                == scaled["output"]["dense"] == [[expected]])
        assert result[stages[2]]["inputs"]["x"] == [[expected]]
        if tree:
            traversal = result["ObservedTreeTraversal"]["output"]
            leaf = 1 if role == "champion" else 2
            assert traversal["paths"] == [[0, leaf]] and traversal["leaves"] == [leaf]
            assert traversal["probs"] == ([[0.5, 0.5]] if role == "champion" else [[0.0, 1.0]])
        elif kind == "linear":
            assert result["ObservedLinear"]["output"]["value"] == ([0.0] if role == "champion" else [-1.0])
        else:
            logit = -2.0 if role == "champion" else 2.0
            scores = result["ObservedDecisionScores"]["output"]
            softmax = result["ObservedSoftmax"]
            assert scores == softmax["inputs"]["scores"] == [[0.0, logit]]
            probability = 1.0 / (1.0 + math.exp(-logit))
            assert all(math.isclose(a, b, rel_tol=0, abs_tol=1e-15)
                       for a, b in zip(softmax["output"]["probs"][0], (1-probability, probability), strict=True))
    return {"row_index": 0, "traces": values}


def verify_runtime(out, execute, query, repeat_probe, fixture, write_json, predict, shadow):
    policy = write_json(out / "cap-one.json", {"max_escalated_rows": 1})
    cap_zero = write_json(out / "cap-zero.json", {"max_escalated_rows": 0})
    invalid_policy = out / "bad-policy.json"
    invalid_policy.write_text("{")
    logistic = canonical_artifact("logistic_binary", [[2.0]], [0.0], [0, 1], "adaptive-binary")
    model = write_json(out / "adaptive-model.json", logistic)
    healthy = write_json(out / "adaptive-healthy.json", dict(features=["x"], rows=[[2]]))
    mixed = write_json(out / "adaptive-mixed.json", dict(features=["x"], rows=[[2], [None], [5], [0], [1]]))
    mixed_reasons = [(1, "missing_input,low_margin"), (2, "extreme_zscore"), (3, "low_margin")]
    adaptive = {}
    for name, data, overrides, expected in (
        ("healthy", healthy, None, []),
        ("mixed", mixed, None, mixed_reasons),
        ("capped", mixed, policy, mixed_reasons[:1]),
        ("zero-cap", mixed, cap_zero, []),
    ):
        result, _ = execute(f"adaptive-{name}", predict(model, data, "adaptive", overrides, "predict"))
        assert result["predictions"] == ([1] if name == "healthy" else [1, 0, 1, 0, 1])
        records = spans(query(f"adaptive-{name}"))
        verify_adaptive_batch(records, expected, logistic["model_id"], "predict")
        summary = None if name == "healthy" else {
            "triggered_rows": 3, "escalated_rows": len(expected), "capped": len(expected) < 3,
            "triggers": {"missing_input": 1, "extreme_zscore": 1, "low_margin": 2,
                         "label_disagreement": 0, "score_delta": 0, "tree_disagreement": 0},
        }
        calls = adaptive_calls(records)
        assert calls == [{"rows": expected, "summary": summary}]
        adaptive[name] = {**calls[0], "snapshots": snapshot_ids(records, "PipelineModelLoaded")}

    outputs, records = repeat_probe(model)
    assert [row["labels"] for row in outputs] == [[1], [1, 0, 1, 0, 1], [0]]
    records = spans(records)
    assert row_reasons(records, "EscalatedRow") == [*mixed_reasons, (0, "low_margin")]
    assert snapshot_ids(records, "PipelineModelLoaded") == [(logistic["model_id"], None)]
    assert len(named(records, "PipelineModelLoaded")) == 2
    calls = adaptive_calls(records)
    assert [call["rows"] for call in calls] == [[], mixed_reasons, [(0, "low_margin")]]
    adaptive["repeated_handle"] = {"calls": calls, "snapshots": snapshot_ids(records, "PipelineModelLoaded")}
    bad_features = write_json(out / "adaptive-wrong-features.json", dict(features=["y"], rows=[[2]]))
    execute("adaptive-wrong-features", predict(model, bad_features, "adaptive"), expected_exit=1)
    records = spans(query("adaptive-wrong-features"))
    failure = one(records, "RunAdaptiveCells")
    assert failure["status"] == "user_error" and payload_free(failure)
    assert tagged(failure, "model_id") == logistic["model_id"]
    assert not named(records, "RunSelectiveModel")
    adaptive["invalid_feature_order"] = {"status": failure["status"], "metadata": failure["metadata"]}
    _, sizes = execute("adaptive-off", predict(model, mixed, "adaptive"), telemetry="off")
    assert not any(sizes[f"{kind}_bytes"] for kind in ("btel", "cas"))
    execute("invalid-policy", predict(model, healthy, "adaptive", invalid_policy), expected_exit=1)
    execute("misapplied-policy", predict(model, healthy, "semantic", policy), expected_exit=1)

    # tree_disagreement (#106): a 3-tree forest where one tree votes against
    # the ensemble on row 0 only; consensus rows stay un-escalated.
    def f_tree(threshold, left_probs, right_probs):
        return {"n_features": 1, "classes": [0, 1], "nodes": [
            {"left": 1, "right": 2, "feature": 0, "threshold": threshold, "probabilities": []},
            {"left": -1, "right": -1, "feature": -2, "threshold": -2.0, "probabilities": left_probs},
            {"left": -1, "right": -1, "feature": -2, "threshold": -2.0, "probabilities": right_probs},
        ]}
    forest = canonical_artifact("linear", [[1.0]], [0.0], [], "forest-td")
    forest["estimator"] = {"kind": "random_forest_classifier", "n_features_in": 1,
                           "state": {"classes": [0, 1], "trees": [
                               f_tree(0.0, [0.9, 0.1], [0.1, 0.9]),
                               f_tree(0.0, [0.9, 0.1], [0.1, 0.9]),
                               f_tree(10.0, [0.9, 0.1], [0.1, 0.9])]}}
    fmodel = write_json(out / "forest.json", forest)
    fdata = write_json(out / "forest-data.json", dict(features=["x"], rows=[[5.0], [-5.0]]))
    fpolicy = write_json(out / "forest-policy.json", {
        "enable_tree_disagreement": True, "max_tree_disagreement": 0.3, "max_escalated_rows": 10,
        "enable_missing_input": False, "enable_extreme_zscore": False, "enable_low_margin": False,
        "enable_label_disagreement": False, "enable_score_delta": False})
    result, _ = execute("forest-td", predict(fmodel, fdata, "adaptive", fpolicy, "predict"))
    assert result["predictions"] == [1, 0]
    records = spans(query("forest-td"))
    reasons = row_reasons(records, "EscalatedRow")
    assert reasons == [(0, "tree_disagreement")], reasons
    calls = adaptive_calls(records)
    assert calls[0]["summary"]["triggers"]["tree_disagreement"] == 1
    assert calls[0]["summary"]["escalated_rows"] == 1 and not calls[0]["summary"]["capped"]
    # Default policy: tree_disagreement stays off (other triggers may fire).
    result2, _ = execute("forest-td-off", predict(fmodel, fdata, "adaptive", None, "predict"))
    assert result2["predictions"] == [1, 0]
    records2 = spans(query("forest-td-off"))
    off_reasons = row_reasons(records2, "EscalatedRow")
    assert all("tree_disagreement" not in r for _, r in off_reasons)
    off_calls = adaptive_calls(records2)
    assert all(c["summary"] is None or c["summary"]["triggers"]["tree_disagreement"] == 0 for c in off_calls)
    adaptive["forest_tree_disagreement"] = {
        "rows": reasons, "summary": calls[0]["summary"],
        "default_policy_rows": off_reasons,
    }

    linear = canonical_artifact("linear", [[2.0]], [0.0], [], "linear-base")
    tree = fixture("tree-smoke")
    tree_challenger = copy.deepcopy(tree)
    tree_challenger["estimator"]["state"]["nodes"][0]["threshold"] = 1.0

    def with_estimator(base, **fields):
        estimator = dict(base["estimator"])
        estimator["state"] = {**estimator["state"], **fields}
        return dict(base, estimator=estimator)

    cases = [
        ("linear", linear, with_estimator(linear, weights=[[-1.0]], intercepts=[1.0]), "predict"),
        ("logistic", with_estimator(logistic, weights=[[1.0]], intercepts=[-2.0]),
         with_estimator(logistic, weights=[[1.0]], intercepts=[0.0]), "predict-proba"),
        ("tree", tree, tree_challenger, "predict-proba"),
    ]
    data = write_json(out / "shadow-mixed.json", dict(features=["x"], rows=[[None], [5], [1]]))
    result, _ = execute("shadow-default-policy", shadow(model, model, data, None, "predict"))
    assert result["summary"]["challenger_ok"] and result["summary"]["escalated_rows"] == 2
    sql = (HERE / "semantic-diff.sql").read_text()
    diffs = {}
    for name, champion, challenger, operation in cases:
        champion = dict(champion, model_id=f"{name}-champion")
        challenger = copy.deepcopy(challenger)
        challenger["model_id"] = f"{name}-challenger"
        challenger["steps"][0]["state"]["statistics"] = [2.0]
        challenger["steps"][1]["state"]["means"] = [1.0]
        challenger["steps"][1]["state"]["scales"] = [0.5]
        a = write_json(out / f"{name}-champion.json", champion)
        b = write_json(out / f"{name}-challenger.json", challenger)
        case = f"diff-{name}"
        result, _ = execute(case, shadow(a, b, data, policy, operation))
        baseline, _ = execute(f"champion-{name}", predict(a, data, "semantic", operation=operation))
        assert result["predictions"] == baseline["predictions"]
        assert result["summary"]["challenger_ok"] and result["summary"]["capped"]
        assert result["summary"]["escalated_rows"] == 1
        diffs[name] = verify_diffs(spans(query(case)), query(case, sql), champion, challenger, operation)
        diffs[name]["summary"] = result["summary"]

    # Cross-family shadow (#105): logistic champion vs decision-tree challenger,
    # same task, same features/classes, different estimator families. The SQL
    # diff joins stage spans by row_index and shadow_role across both families.
    cross_champ = dict(logistic, model_id="cross-champion")
    cross_chall = copy.deepcopy(tree)
    cross_chall["estimator"]["state"]["classes"] = [0, 1]
    cross_chall["model_id"] = "cross-challenger"
    cross_chall["steps"][0]["state"]["statistics"] = [2.0]
    cross_chall["steps"][1]["state"]["means"] = [1.0]
    cross_chall["steps"][1]["state"]["scales"] = [0.5]
    ca = write_json(out / "cross-champion.json", cross_champ)
    cb = write_json(out / "cross-challenger.json", cross_chall)
    result, _ = execute("diff-cross", shadow(ca, cb, data, policy, "predict-proba"))
    baseline, _ = execute("champion-cross", predict(ca, data, "semantic", operation="predict-proba"))
    assert result["predictions"] == baseline["predictions"]
    assert result["estimator_kind"] == "logistic_binary"
    assert result["challenger_estimator_kind"] == "decision_tree_classifier"
    assert result["summary"]["challenger_ok"] and result["summary"]["capped"]
    assert result["summary"]["escalated_rows"] == 1
    records = spans(query("diff-cross"))
    root = one(records, "ShadowBatch")
    assert tagged(root, "estimator_kind") == "logistic_binary"
    assert tagged(root, "champion_estimator_kind") == "logistic_binary"
    assert tagged(root, "challenger_estimator_kind") == "decision_tree_classifier"
    roles = {}
    for index, name, role, model_id, inputs, output in query("diff-cross", sql):
        assert index == 0
        assert model_id == {"champion": "cross-champion", "challenger": "cross-challenger"}[role]
        assert_redacted(inputs)
        roles.setdefault(role, set()).add(name.removeprefix("user."))
    assert roles["champion"] == {"ObservedImputeStep", "ObservedScaleStep",
                                "ObservedDecisionScores", "ObservedSoftmax"}
    assert roles["challenger"] == {"ObservedImputeStep", "ObservedScaleStep", "ObservedTreeTraversal"}
    diffs["cross"] = {"row_index": 0, "roles": {r: sorted(s) for r, s in roles.items()},
                      "summary": result["summary"]}

    a = write_json(out / "overflow-champion.json", dict(linear, model_id="overflow-champion"))
    b = write_json(out / "overflow-challenger.json",
                    dict(with_estimator(linear, weights=[[1e308]]), model_id="overflow-challenger"))
    result, _ = execute("isolated-overflow", shadow(a, b, data, cap_zero, "predict"))
    assert result["predictions"] == [0.0, 10.0, 2.0]
    summary = result["summary"]
    assert not summary["challenger_ok"] and summary["challenger_error"]["stage"] == "linear_prediction"
    records = spans(query("isolated-overflow"))
    failure = one(records, "ShadowChallengerFailed")
    assert failure["parent"] == one(records, "ShadowBatch")["id"]
    assert failure["status"] != "return" and tagged(failure, "challenger_isolated") is True
    assert tagged(failure, "source_version") == linear["source_version"]
    assert failure["error"]["error"]["stage"] == summary["challenger_error"]["stage"]
    assert not named(records, "ShadowEscalatedRow")
    snapshots = snapshot_ids(records, "PipelineModelLoaded")
    assert snapshots == [("overflow-champion", "champion"), ("overflow-challenger", "challenger")]
    execute("champion-overflow", shadow(b, a, data, policy, "predict"), expected_exit=1)
    execute("shadow-invalid-policy", shadow(a, b, data, invalid_policy, "predict"), expected_exit=1)
    execute("shadow-incompatible", shadow(a, model, data, policy, "predict"), expected_exit=1)
    failure_evidence = {"status": failure["status"], "metadata": failure["metadata"],
                        "error": summary["challenger_error"], "snapshots": snapshots}
    return {"adaptive": adaptive, "shadow": diffs, "shadow_challenger_failure": failure_evidence}
