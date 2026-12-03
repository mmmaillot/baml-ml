#!/usr/bin/env python3
"""Generate the declarative negative conformance catalog.

Writes artifacts/conformance/invalid_mutations.json plus one JSON file per
mutation under artifacts/conformance/mutations/ and the synthetic canonical
base under artifacts/conformance/bases/. Mutations are derived from the
committed sklearn fixtures (and one hand-built synthetic canonical pipeline)
so every cataloged artifact stays decodable JSON; the strict wire check, the
typed decode and the static validators must reject each one with the
cataloged message.

Covered negative classes: unexpected/missing wire fields, unsupported kinds,
kind/state mismatches, invalid fitted state, malformed feature chains and
nested ColumnTransformers.

Non-finite floats have no JSON form (the BAML JSON decoder rejects NaN and
out-of-range numbers), so non-finite parameter mutations are exercised
in-memory in baml_src/tests/conformance_test.baml instead of here.

Usage: python3 artifacts/conformance/generate.py   (from the repo root)
"""

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "conformance"
FIXTURES = ROOT / "artifacts" / "fixtures"


def synthetic_base() -> dict:
    """Hand-built valid canonical pipeline: numeric branch, categorical branch
    (string imputer + one-hot), passthrough remainder, linear estimator."""
    return {
        "source": "scikit-learn",
        "source_version": "1.8.0",
        "model_id": "conformance-synthetic",
        "features": ["a", "b", "c", "d"],
        "input_kinds": ["numeric", "numeric", "categorical", "numeric"],
        "steps": [
            {
                "kind": "column_transformer",
                "n_features_in": 4,
                "n_features_out": 5,
                "state": {
                    "branches": [
                        {
                            "name": "num",
                            "columns": [0, 1],
                            "mode": "pipeline",
                            "steps": [
                                {
                                    "kind": "standard_scaler",
                                    "n_features_in": 2,
                                    "n_features_out": 2,
                                    "state": {"means": [0.0, 0.0], "scales": [1.0, 1.0],
                                              "with_mean": True, "with_std": True},
                                }
                            ],
                        },
                        {
                            "name": "cat",
                            "columns": [2],
                            "mode": "pipeline",
                            "steps": [
                                {
                                    "kind": "simple_imputer",
                                    "n_features_in": 1,
                                    "n_features_out": 1,
                                    "state": {
                                        "strategy": "most_frequent",
                                        "value_kind": "string",
                                        "statistics": [],
                                        "fill_strings": ["x"],
                                    },
                                },
                                {
                                    "kind": "one_hot_encoder",
                                    "n_features_in": 1,
                                    "n_features_out": 2,
                                    "state": {
                                        "columns": [{"kind": "string", "strings": ["x", "y"], "ints": []}],
                                        "handle_unknown": "error",
                                        "drop": None,
                                    },
                                },
                            ],
                        },
                    ],
                    "remainder": "passthrough",
                    "remainder_columns": [3],
                },
            }
        ],
        "estimator": {
            "kind": "linear",
            "n_features_in": 5,
            "state": {"weights": [[1.0, 0.0, 0.0, 1.0, 2.0]], "intercepts": [0.5]},
        },
    }


def load_fixture(rel: str) -> dict:
    return json.loads((FIXTURES / rel).read_text())


BASES = [
    {"id": "hetero-logreg", "file": "../fixtures/v3/v3-ct-hetero-logreg.json"},
    {"id": "forest", "file": "../fixtures/v3/v3-forest-impute-scale.json"},
    {"id": "tree-regressor", "file": "../fixtures/v3/v3-tree-regressor.json"},
    {"id": "forest-regressor", "file": "../fixtures/v3/v3-forest-regressor.json"},
    {"id": "gb-regressor", "file": "../fixtures/v3/v3-gb-regressor.json"},
    {"id": "gb-multiclass", "file": "../fixtures/v3/v3-gb-multiclass.json"},
    {"id": "histgb-regressor", "file": "../fixtures/v3/v3-histgb-regressor.json"},
    {"id": "histgb-multiclass", "file": "../fixtures/v3/v3-histgb-multiclass.json"},
    {"id": "synthetic", "file": "bases/synthetic.json"},
]

# (id, base id, mutate(doc), expected error substring)
MUTATIONS = []


def mut(id, base, fn, expect):
    MUTATIONS.append(
        {"id": id, "base": base, "file": f"mutations/{id}.json", "expect_error_contains": expect, "_fn": fn}
    )


def mutations():
    syn = "synthetic"
    mut("unexpected-envelope-field", syn, lambda d: d.update(schema_version=3), "artifact: unexpected field 'schema_version' in artifact")

    def bogus_state_field(d):
        d["steps"][0]["state"]["branches"][0]["steps"][0]["state"]["bogus"] = 1

    mut("unexpected-state-field", syn, bogus_state_field, "artifact: unexpected field 'bogus' in scaler state")
    mut("missing-estimator-state", syn, lambda d: d["estimator"].pop("state"), "artifact: missing field 'state' in estimator")

    def null_field_from_other_state(d):
        d["estimator"]["state"]["classes"] = None

    mut("state-unexpected-null-field", syn, null_field_from_other_state, "artifact: estimator kind/state mismatch")

    def missing_nullable_field(d):
        d["steps"][0]["state"]["branches"][1]["steps"][1]["state"].pop("drop")

    mut("state-missing-nullable-field", syn, missing_nullable_field, "artifact: missing field 'drop' in one-hot state")
    mut("bad-provenance", syn, lambda d: d.update(source="xgboost"), "artifact: invalid provenance")
    mut("empty-feature-list", syn, lambda d: d.update(features=[]), "artifact: empty feature list")
    mut("duplicate-feature-name", syn, lambda d: d["features"].__setitem__(1, d["features"][0]), "artifact: duplicate feature name")
    mut("input-kind-count-mismatch", syn, lambda d: d.update(input_kinds=["numeric", "numeric"]), "artifact: input kind count mismatch")
    mut("unsupported-input-kind", syn, lambda d: d["input_kinds"].__setitem__(2, "ordinal"), "artifact: unsupported input kind")
    mut("step-input-dimension-mismatch", syn, lambda d: d["steps"][0].update(n_features_in=3), "artifact: step input dimension mismatch")
    mut("unsupported-step-kind", syn, lambda d: d["steps"][0].update(kind="mystery"), "artifact: unsupported pipeline step kind")

    def step_kind_state_mismatch(d):
        d["steps"][0]["kind"] = "standard_scaler"  # payload is still a column transformer state

    mut("step-kind-state-mismatch", syn, step_kind_state_mismatch, "artifact: step kind/state mismatch")

    def estimator_kind_state_mismatch(d):
        d["estimator"]["kind"] = "linear"
        d["estimator"]["state"]["classes"] = []  # payload is logistic-shaped

    mut("estimator-kind-state-mismatch", syn, estimator_kind_state_mismatch, "artifact: estimator kind/state mismatch")
    mut("unsupported-estimator", syn, lambda d: d["estimator"].update(kind="svm"), "artifact: unsupported estimator")
    mut("estimator-input-dimension-mismatch", syn, lambda d: d["estimator"].update(n_features_in=99), "artifact: estimator input dimension mismatch")

    def invalid_fitted_state(d):
        d["estimator"]["kind"] = "logistic_multinomial"
        d["estimator"]["state"] = {"weights": [[1.0] * 5], "intercepts": [0.5], "classes": [0, 1, 2]}

    mut("invalid-fitted-state", syn, invalid_fitted_state, "artifact: invalid multinomial dimensions")

    def zero_scale(d):
        d["steps"][0]["state"]["branches"][0]["steps"][0]["state"]["scales"][0] = 0.0

    mut("invalid-scaler-parameters", syn, zero_scale, "artifact: invalid scaler parameters")

    def scaler_on_categorical(d):
        d["steps"] = [
            {
                "kind": "standard_scaler",
                "n_features_in": 4,
                "n_features_out": 4,
                "state": {"means": [0.0] * 4, "scales": [1.0] * 4,
                          "with_mean": True, "with_std": True},
            }
        ]
        d["estimator"]["n_features_in"] = 4

    mut("scaler-on-categorical-input", syn, scaler_on_categorical, "artifact: scaler on categorical input")

    # #99: affine scaler and column-selector negative conformance.
    def affine_step(kind, state, n_in=4, n_out=4):
        return {"kind": kind, "n_features_in": n_in, "n_features_out": n_out, "state": state}

    def replace_with_step(d, step, est_n_in):
        d["steps"] = [step]
        d["estimator"]["n_features_in"] = est_n_in

    minmax_ok = {"scales": [1.0] * 4, "offsets": [0.0] * 4, "clip": False,
                 "clip_low": 0.0, "clip_high": 1.0}

    def minmax_bad_scale(d):
        st = dict(minmax_ok)
        st["scales"] = [0.0] + [1.0] * 3
        replace_with_step(d, affine_step("min_max_scaler", st), 4)

    mut("minmax-nonpositive-scale", syn, minmax_bad_scale, "artifact: invalid scaler parameters")

    def minmax_clip_inverted(d):
        st = dict(minmax_ok)
        st["clip"] = True
        st["clip_low"] = 2.0
        st["clip_high"] = 1.0
        replace_with_step(d, affine_step("min_max_scaler", st), 4)

    mut("minmax-clip-inverted", syn, minmax_clip_inverted, "artifact: invalid scaler clip range")

    def robust_bad_scale(d):
        replace_with_step(d, affine_step("robust_scaler", {
            "centers": [0.0] * 4, "scales": [1.0, 0.0, 1.0, 1.0],
            "with_centering": True, "with_scaling": True}), 4)

    mut("robust-nonpositive-scale", syn, robust_bad_scale, "artifact: invalid scaler parameters")

    def maxabs_bad_scale(d):
        replace_with_step(d, affine_step("max_abs_scaler", {"scales": [1.0, -2.0, 1.0, 1.0]}), 4)

    mut("maxabs-nonpositive-scale", syn, maxabs_bad_scale, "artifact: invalid scaler parameters")

    def minmax_on_categorical(d):
        replace_with_step(d, affine_step("min_max_scaler", minmax_ok), 4)

    mut("affine-scaler-on-categorical-input", syn, minmax_on_categorical, "artifact: scaler on categorical input")

    def selector_step(indices, n_out):
        return affine_step("column_selector", {"indices": indices}, 4, n_out)

    mut("selector-out-of-bounds", syn,
        lambda d: replace_with_step(d, selector_step([0, 4], 2), 2),
        "artifact: invalid selector indices")
    mut("selector-unsorted", syn,
        lambda d: replace_with_step(d, selector_step([2, 1], 2), 2),
        "artifact: invalid selector indices")
    mut("selector-empty", syn,
        lambda d: replace_with_step(d, selector_step([], 0), 0),
        "artifact: empty column selection")
    mut("selector-output-mismatch", syn,
        lambda d: replace_with_step(d, selector_step([0, 1], 3), 3),
        "artifact: selector output dimension mismatch")

    def selector_kind_state_mismatch(d):
        replace_with_step(d, affine_step("column_selector", dict(minmax_ok)), 4)

    mut("selector-kind-state-mismatch", syn, selector_kind_state_mismatch, "artifact: step kind/state mismatch")

    # #100: dense ordinal encoder negative conformance.
    def ordinal_columns():
        return [
            {"kind": "string", "strings": ["x", "y"], "ints": [], "has_missing_category": False},
            {"kind": "integer", "strings": [], "ints": [1.0, 2.0], "has_missing_category": True},
            {"kind": "string", "strings": ["a", "b"], "ints": [], "has_missing_category": False},
            {"kind": "string", "strings": ["p", "q"], "ints": [], "has_missing_category": False},
        ]

    def ordinal_state(**over):
        st = {
            "columns": ordinal_columns(),
            "handle_unknown": "error",
            "unknown_value": None,
            "encoded_missing_value": None,
        }
        st.update(over)
        return st

    def replace_with_ordinal(d, state, n_out=4, all_categorical=True):
        if all_categorical:
            d["input_kinds"] = ["categorical"] * 4
        replace_with_step(d, affine_step("ordinal_encoder", state, 4, n_out), n_out)

    mut("ordinal-bad-handle-unknown", syn,
        lambda d: replace_with_ordinal(d, ordinal_state(handle_unknown="warn")),
        "artifact: unsupported ordinal handle_unknown")
    mut("ordinal-unknown-value-in-error-mode", syn,
        lambda d: replace_with_ordinal(d, ordinal_state(unknown_value=-1.0)),
        "artifact: ordinal unknown_value requires use_encoded_value")
    mut("ordinal-use-encoded-null-unknown", syn,
        lambda d: replace_with_ordinal(d, ordinal_state(handle_unknown="use_encoded_value")),
        "artifact: invalid ordinal unknown_value")

    def ordinal_duplicate(d):
        cols = ordinal_columns()
        cols[0] = {"kind": "string", "strings": ["x", "x"], "ints": [], "has_missing_category": False}
        replace_with_ordinal(d, ordinal_state(columns=cols))

    mut("ordinal-duplicate-category", syn, ordinal_duplicate, "artifact: duplicate ordinal category")

    def ordinal_empty(d):
        cols = ordinal_columns()
        cols[0] = {"kind": "string", "strings": [], "ints": [], "has_missing_category": False}
        replace_with_ordinal(d, ordinal_state(columns=cols))

    mut("ordinal-empty-categories", syn, ordinal_empty, "artifact: empty ordinal categories")

    def ordinal_non_integral(d):
        cols = ordinal_columns()
        cols[1] = {"kind": "integer", "strings": [], "ints": [1.5, 2.0], "has_missing_category": False}
        replace_with_ordinal(d, ordinal_state(columns=cols))

    mut("ordinal-non-integral-category", syn, ordinal_non_integral, "artifact: invalid ordinal integer category")

    def ordinal_missing_column_field(d):
        cols = ordinal_columns()
        cols[0].pop("has_missing_category")
        replace_with_ordinal(d, ordinal_state(columns=cols))

    mut("ordinal-missing-column-field", syn, ordinal_missing_column_field,
        "artifact: missing field 'has_missing_category' in ordinal column")
    mut("ordinal-on-numeric-input", syn,
        lambda d: replace_with_ordinal(d, ordinal_state(), all_categorical=False),
        "artifact: ordinal encoder on numeric input")
    mut("ordinal-output-mismatch", syn,
        lambda d: replace_with_ordinal(d, ordinal_state(), n_out=3),
        "artifact: ordinal encoder must preserve feature count")

    def ordinal_kind_state_mismatch(d):
        ohe_state = {"columns": [{"kind": "string", "strings": ["x"], "ints": [], "has_missing_category": False}],
                     "handle_unknown": "error", "drop": None}
        replace_with_step(d, affine_step("ordinal_encoder", ohe_state), 4)

    mut("ordinal-kind-state-mismatch", syn, ordinal_kind_state_mismatch, "artifact: step kind/state mismatch")

    def ordinal_missing_state_field(d):
        st = ordinal_state()
        st.pop("encoded_missing_value")
        replace_with_ordinal(d, st)

    mut("ordinal-missing-state-field", syn, ordinal_missing_state_field,
        "artifact: missing field 'encoded_missing_value' in ordinal state")

    def remainder_wrong_order(d):
        d["steps"][0]["state"]["remainder_columns"] = [2]

    mut("remainder-not-ordered-complement", syn, remainder_wrong_order, "artifact: remainder columns are not the ordered branch complement")

    def remainder_wrong_set(d):
        d["steps"][0]["state"]["remainder_columns"] = [0, 3]

    mut("remainder-not-complement", syn, remainder_wrong_set, "artifact: remainder columns are not the branch complement")

    def terminal_not_numeric(d):
        d["steps"] = []
        d["estimator"]["n_features_in"] = 4
        d["estimator"]["state"]["weights"] = [[1.0, 0.0, 0.0, 1.0]]

    mut("terminal-estimator-input-not-numeric", syn, terminal_not_numeric, "artifact: terminal estimator input is not numeric")

    def ohe_zero_width(d):
        ohe = d["steps"][0]["state"]["branches"][1]["steps"][1]["state"]
        ohe["columns"][0]["strings"] = ["x"]
        ohe["drop"] = "first"

    mut("one-hot-zero-width", syn, ohe_zero_width, "artifact: one-hot output has zero width")

    def nested_ct(d):
        d["steps"][0]["state"]["branches"][0]["steps"].append(
            {"kind": "column_transformer", "n_features_in": 2, "n_features_out": 2,
             "state": {"branches": [], "remainder": "drop", "remainder_columns": []}}
        )

    mut("nested-column-transformer", syn, nested_ct, "artifact: nested column transformer")

    def passthrough_categorical(d):
        branch = d["steps"][0]["state"]["branches"][1]
        branch["mode"] = "passthrough"
        branch["steps"] = []

    mut("passthrough-branch-on-categorical", syn, passthrough_categorical, "artifact: passthrough branch on categorical input")
    mut("real-fixture-bad-provenance", "hetero-logreg", lambda d: d.update(source="other"), "artifact: invalid provenance")

    # Nested strictness must reject unknown fields at every forest level.
    def forest_node_bogus(d):
        d["estimator"]["state"]["trees"][0]["nodes"][0]["bogus"] = 1

    mut("forest-node-unexpected-field", "forest", forest_node_bogus, "artifact: unexpected field 'bogus' in tree node")

    def forest_tree_bogus(d):
        d["estimator"]["state"]["trees"][0]["bogus"] = 1

    mut("forest-tree-unexpected-field", "forest", forest_tree_bogus, "artifact: unexpected field 'bogus' in forest tree")

    # #101: class label arrays are homogeneous (all int or all string),
    # non-empty, sorted and unique; mixed/float arrays fail at the wire check,
    # unsorted/duplicate ones at semantic validation.
    def set_classes(d, classes):
        d["estimator"]["state"]["classes"] = classes

    mut("classes-empty", "hetero-logreg", lambda d: set_classes(d, []), "artifact: empty classes")
    mut("classes-mixed-type", "hetero-logreg", lambda d: set_classes(d, [0, "one"]),
        "artifact: mixed-type class labels")
    mut("classes-non-integer", "hetero-logreg", lambda d: set_classes(d, [1.5, 2.0]),
        "artifact: non-integer class labels")
    mut("classes-unsorted-int", "hetero-logreg", lambda d: set_classes(d, [1, 0]),
        "artifact: invalid binary dimensions")
    mut("classes-unsorted-strings", "hetero-logreg", lambda d: set_classes(d, ["b", "a"]),
        "artifact: invalid binary dimensions")
    mut("classes-duplicate-strings", "hetero-logreg", lambda d: set_classes(d, ["a", "a"]),
        "artifact: invalid binary dimensions")

    # #102: regression trees/forests. Wire strictness at every tree level,
    # kind/state mismatches, and semantic node-topology errors. Regression
    # leaf nodes carry "value" (not "probabilities").
    def reg_leaf(d, tree_nodes):
        for node in tree_nodes:
            if node["left"] == -1:
                return node
        raise AssertionError("no leaf node")

    def tree_reg_node_bogus(d):
        d["estimator"]["state"]["nodes"][0]["bogus"] = 1

    mut("tree-reg-node-unexpected-field", "tree-regressor", tree_reg_node_bogus,
        "artifact: unexpected field 'bogus' in tree node")

    def tree_reg_leaf_probabilities(d):
        node = reg_leaf(d, d["estimator"]["state"]["nodes"])
        node["probabilities"] = node.pop("value")

    mut("tree-reg-leaf-probabilities", "tree-regressor", tree_reg_leaf_probabilities,
        "artifact: unexpected field 'probabilities' in tree node")

    def tree_reg_missing_nodes(d):
        del d["estimator"]["state"]["nodes"]

    mut("tree-reg-missing-nodes", "tree-regressor", tree_reg_missing_nodes,
        "artifact: missing field 'nodes' in regression tree state")

    def tree_reg_kind_mismatch(d):
        d["estimator"]["kind"] = "random_forest_regressor"

    mut("tree-reg-kind-state-mismatch", "tree-regressor", tree_reg_kind_mismatch,
        "artifact: estimator kind/state mismatch")

    def tree_reg_leaf_bad_sentinel(d):
        reg_leaf(d, d["estimator"]["state"]["nodes"])["feature"] = 0

    mut("tree-reg-leaf-bad-sentinel", "tree-regressor", tree_reg_leaf_bad_sentinel,
        "tree: malformed leaf")

    def tree_reg_split_out_of_range(d):
        d["estimator"]["state"]["nodes"][0]["feature"] = 999

    mut("tree-reg-split-out-of-range", "tree-regressor", tree_reg_split_out_of_range,
        "tree: malformed split")

    def tree_reg_bad_child_edge(d):
        d["estimator"]["state"]["nodes"][0]["left"] = 0

    mut("tree-reg-bad-child-edge", "tree-regressor", tree_reg_bad_child_edge,
        "tree: invalid child edge")

    def forest_reg_tree_bogus(d):
        d["estimator"]["state"]["trees"][0]["bogus"] = 1

    mut("forest-reg-tree-unexpected-field", "forest-regressor", forest_reg_tree_bogus,
        "artifact: unexpected field 'bogus' in forest tree")

    def forest_reg_tree_missing_nodes(d):
        del d["estimator"]["state"]["trees"][0]["nodes"]

    mut("forest-reg-tree-missing-nodes", "forest-regressor", forest_reg_tree_missing_nodes,
        "artifact: missing field 'nodes' in forest tree")

    def forest_reg_node_probabilities(d):
        node = reg_leaf(d, d["estimator"]["state"]["trees"][0]["nodes"])
        node["probabilities"] = node.pop("value")

    mut("forest-reg-node-probabilities", "forest-regressor", forest_reg_node_probabilities,
        "artifact: unexpected field 'probabilities' in tree node")

    def forest_reg_missing_trees(d):
        del d["estimator"]["state"]["trees"]

    mut("forest-reg-missing-trees", "forest-regressor", forest_reg_missing_trees,
        "artifact: missing field 'trees' in regression forest state")

    def forest_reg_tree_dim_mismatch(d):
        d["estimator"]["state"]["trees"][0]["n_features"] = 999

    mut("forest-reg-tree-dim-mismatch", "forest-regressor", forest_reg_tree_dim_mismatch,
        "forest: tree 0 dimensions differ from the forest")

    def forest_reg_kind_mismatch(d):
        d["estimator"]["kind"] = "decision_tree_regressor"

    mut("forest-reg-kind-state-mismatch", "forest-regressor", forest_reg_kind_mismatch,
        "artifact: estimator kind/state mismatch")

    # #103: gradient boosting negative conformance — wire fields, stage trees,
    # kind/state mismatches, and semantic prior/learning-rate/dimension errors.
    mut("gb-reg-missing-init", "gb-regressor", lambda d: d["estimator"]["state"].pop("init"),
        "artifact: missing field 'init' in boosting regressor state")
    mut("gb-reg-unexpected-field", "gb-regressor", lambda d: d["estimator"]["state"].update(bogus=1),
        "artifact: unexpected field 'bogus' in boosting regressor state")
    mut("gb-reg-lr-zero", "gb-regressor", lambda d: d["estimator"]["state"].update(learning_rate=0.0),
        "boosting: invalid dimensions")
    mut("gb-reg-init-width", "gb-regressor", lambda d: d["estimator"]["state"].update(init=[0.0, 1.0]),
        "boosting: invalid dimensions")
    mut("gb-reg-stages-empty", "gb-regressor", lambda d: d["estimator"]["state"].update(stages=[]),
        "boosting: invalid dimensions")

    def gb_reg_stage_bogus(d):
        d["estimator"]["state"]["stages"][0]["bogus"] = 1

    mut("gb-reg-stage-tree-unexpected-field", "gb-regressor", gb_reg_stage_bogus,
        "artifact: unexpected field 'bogus' in boosting stage tree")
    mut("gb-reg-stage-missing-nodes", "gb-regressor",
        lambda d: d["estimator"]["state"]["stages"][0].pop("nodes"),
        "artifact: missing field 'nodes' in boosting stage tree")

    def gb_reg_leaf_probabilities(d):
        node = reg_leaf(d, d["estimator"]["state"]["stages"][0]["nodes"])
        node["probabilities"] = node.pop("value")

    mut("gb-reg-leaf-probabilities", "gb-regressor", gb_reg_leaf_probabilities,
        "artifact: unexpected field 'probabilities' in tree node")
    mut("gb-reg-stage-dim-mismatch", "gb-regressor",
        lambda d: d["estimator"]["state"]["stages"][0].update(n_features=999),
        "boosting: stage 0 dimensions differ")
    mut("gb-reg-kind-state-mismatch", "gb-regressor",
        lambda d: d["estimator"].update(kind="random_forest_regressor"),
        "artifact: estimator kind/state mismatch")
    # Removing "classes" leaves exactly the regressor state key set, so the
    # wire check reports a kind/state mismatch.
    mut("gb-cls-missing-classes", "gb-multiclass", lambda d: d["estimator"]["state"].pop("classes"),
        "artifact: estimator kind/state mismatch")
    mut("gb-cls-stage-not-array", "gb-multiclass", lambda d: d["estimator"]["state"]["stages"].__setitem__(0, {}),
        "artifact: boosting stage must be an array of trees")
    mut("gb-cls-stage-tree-count", "gb-multiclass",
        lambda d: d["estimator"]["state"]["stages"].__setitem__(0, d["estimator"]["state"]["stages"][0][:1]),
        "boosting: stage 0 tree count differs from the prior width")
    mut("gb-cls-init-width", "gb-multiclass", lambda d: d["estimator"]["state"].update(init=[0.0]),
        "boosting: invalid dimensions")
    mut("gb-cls-kind-state-mismatch", "gb-multiclass",
        lambda d: d["estimator"].update(kind="gradient_boosting_regressor"),
        "artifact: estimator kind/state mismatch")

    # #104: histogram gradient boosting negative conformance — wire fields,
    # hist node keys (missing_go_to_left), kind/state mismatches and semantic
    # baseline/dimension/topology errors.
    mut("histgb-reg-missing-baseline", "histgb-regressor", lambda d: d["estimator"]["state"].pop("baseline"),
        "artifact: missing field 'baseline' in hist boosting regressor state")
    mut("histgb-reg-unexpected-field", "histgb-regressor", lambda d: d["estimator"]["state"].update(bogus=1),
        "artifact: unexpected field 'bogus' in hist boosting regressor state")
    mut("histgb-reg-baseline-width", "histgb-regressor", lambda d: d["estimator"]["state"].update(baseline=[0.0, 1.0]),
        "hist boosting: invalid dimensions")
    mut("histgb-reg-stages-empty", "histgb-regressor", lambda d: d["estimator"]["state"].update(stages=[]),
        "hist boosting: invalid dimensions")

    def histgb_node_bogus(d):
        d["estimator"]["state"]["stages"][0]["nodes"][0]["bogus"] = 1

    mut("histgb-node-unexpected-field", "histgb-regressor", histgb_node_bogus,
        "artifact: unexpected field 'bogus' in hist tree node")

    def histgb_node_missing_key(d):
        node = d["estimator"]["state"]["stages"][0]["nodes"][0]
        node["missing_left"] = node.pop("missing_go_to_left")

    mut("histgb-node-missing-go-to-left", "histgb-regressor", histgb_node_missing_key,
        "artifact: unexpected field 'missing_left' in hist tree node")

    def histgb_leaf_value_missing(d):
        for node in d["estimator"]["state"]["stages"][0]["nodes"]:
            if node["left"] == -1:
                node["probabilities"] = node.pop("value")
                return
        raise AssertionError("no leaf")

    mut("histgb-leaf-probabilities", "histgb-regressor", histgb_leaf_value_missing,
        "artifact: unexpected field 'probabilities' in hist tree node")
    mut("histgb-stage-dim-mismatch", "histgb-regressor",
        lambda d: d["estimator"]["state"]["stages"][0].update(n_features=999),
        "hist boosting: stage 0 dimensions differ")
    mut("histgb-kind-state-mismatch", "histgb-regressor",
        lambda d: d["estimator"].update(kind="gradient_boosting_regressor"),
        "artifact: estimator kind/state mismatch")
    mut("histgb-cls-stage-tree-count", "histgb-multiclass",
        lambda d: d["estimator"]["state"]["stages"].__setitem__(0, d["estimator"]["state"]["stages"][0][:1]),
        "hist boosting: stage 0 tree count differs from the baseline width")
    mut("histgb-cls-baseline-width", "histgb-multiclass", lambda d: d["estimator"]["state"].update(baseline=[0.0]),
        "hist boosting: invalid dimensions")
    mut("histgb-cls-kind-state-mismatch", "histgb-multiclass",
        lambda d: d["estimator"].update(kind="hist_gradient_boosting_regressor"),
        "artifact: estimator kind/state mismatch")


def main():
    mutations()
    bases = {b["id"]: (synthetic_base() if b["id"] == "synthetic" else load_fixture(b["file"].replace("../fixtures/", ""))) for b in BASES}

    (OUT / "bases").mkdir(parents=True, exist_ok=True)
    (OUT / "mutations").mkdir(parents=True, exist_ok=True)
    (OUT / "bases" / "synthetic.json").write_text(json.dumps(bases["synthetic"], indent=2) + "\n")

    catalog = {"schema": 1, "bases": [{k: b[k] for k in ("id", "file")} for b in BASES], "mutations": []}
    for m in MUTATIONS:
        doc = copy.deepcopy(bases[m["base"]])
        m["_fn"](doc)
        (OUT / m["file"]).write_text(json.dumps(doc, indent=2) + "\n")
        catalog["mutations"].append({k: m[k] for k in ("id", "file", "expect_error_contains")})

    (OUT / "invalid_mutations.json").write_text(json.dumps(catalog, indent=2) + "\n")
    print(f"wrote {len(catalog['bases'])} bases and {len(catalog['mutations'])} mutations under {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
