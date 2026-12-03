function ImputerStepOf(stat: float) -> PipelineStep {
    PipelineStep {
        kind: "simple_imputer",
        n_features_in: 1,
        n_features_out: 1,
        state: SimpleImputerStep { strategy: "mean", value_kind: "numeric", statistics: [stat], fill_strings: [] },
    }
}

function ScalerStepOf(mean: float, scale: float) -> PipelineStep {
    PipelineStep {
        kind: "standard_scaler",
        n_features_in: 1,
        n_features_out: 1,
        state: ScalerStep { means: [mean], scales: [scale], with_mean: true, with_std: true },
    }
}

function EstimatorOf(kind: string) -> PipelineEstimator {
    if (kind == "linear") {
        return PipelineEstimator { kind: "linear", n_features_in: 1, state: LinearState { weights: [[2.0]], intercepts: [0.0] } };
    }
    if (kind == "logistic_binary") {
        return PipelineEstimator { kind: "logistic_binary", n_features_in: 1, state: LogisticState { weights: [[2.0]], intercepts: [0.0], classes: [0,1] } };
    }
    if (kind == "logistic_multinomial") {
        return PipelineEstimator { kind: "logistic_multinomial", n_features_in: 1, state: LogisticState { weights: [[-2.0],[0.0],[2.0]], intercepts: [0.0,-2.0,0.0], classes: [0,1,2] } };
    }
    if (kind == "decision_tree_regressor") {
        return PipelineEstimator {
            kind: "decision_tree_regressor",
            n_features_in: 1,
            state: TreeRegressorWireState {
                nodes: [
                    TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 0.0, value: 0.0 },
                    TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 1.0 },
                    TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 3.0 },
                ],
            },
        };
    }
    if (kind == "gradient_boosting_regressor") {
        return PipelineEstimator {
            kind: "gradient_boosting_regressor",
            n_features_in: 1,
            state: GBRegressorWireState {
                init: [0.0],
                learning_rate: 1.0,
                stages: [
                    TreeRegressorState { n_features: 1, nodes: [
                        TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 0.0, value: 0.0 },
                        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 1.0 },
                        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 3.0 },
                    ] },
                ],
            },
        };
    }
    if (kind == "gradient_boosting_classifier") {
        return PipelineEstimator {
            kind: "gradient_boosting_classifier",
            n_features_in: 1,
            state: GBClassifierWireState {
                init: [0.0],
                learning_rate: 1.0,
                classes: [0, 1],
                stages: [
                    [TreeRegressorState { n_features: 1, nodes: [
                        TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 0.0, value: 0.0 },
                        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 0.2 },
                        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 0.8 },
                    ] }],
                ],
            },
        };
    }
    if (kind == "hist_gradient_boosting_regressor") {
        return PipelineEstimator {
            kind: "hist_gradient_boosting_regressor",
            n_features_in: 1,
            state: HistGBRegressorWireState {
                baseline: [0.0],
                stages: [
                    HistTreeState { n_features: 1, nodes: [
                        HistNode { left: 1, right: 2, feature: 0, threshold: 0.0, missing_go_to_left: true, value: 0.0 },
                        HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: 1.0 },
                        HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: 3.0 },
                    ] },
                ],
            },
        };
    }
    if (kind == "hist_gradient_boosting_classifier") {
        return PipelineEstimator {
            kind: "hist_gradient_boosting_classifier",
            n_features_in: 1,
            state: HistGBClassifierWireState {
                baseline: [0.0],
                classes: [0, 1],
                stages: [
                    [HistTreeState { n_features: 1, nodes: [
                        HistNode { left: 1, right: 2, feature: 0, threshold: 0.0, missing_go_to_left: true, value: 0.0 },
                        HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: 0.2 },
                        HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: 0.8 },
                    ] }],
                ],
            },
        };
    }
    if (kind == "random_forest_regressor") {
        return PipelineEstimator {
            kind: "random_forest_regressor",
            n_features_in: 1,
            state: ForestRegressorWireState {
                trees: [
                    TreeRegressorState {
                        n_features: 1,
                        nodes: [
                            TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 0.0, value: 0.0 },
                            TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 1.0 },
                            TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 3.0 },
                        ],
                    },
                    TreeRegressorState {
                        n_features: 1,
                        nodes: [
                            TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 0.0, value: 0.0 },
                            TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 2.0 },
                            TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 4.0 },
                        ],
                    },
                ],
            },
        };
    }
    PipelineEstimator {
        kind: "decision_tree_classifier",
        n_features_in: 1,
        state: TreeState {
            classes: [-3,7],
            nodes: [
                TreeNode { left: 1, right: 2, feature: 0, threshold: 0.0, probabilities: [] },
                TreeNode { left: -1, right: -1, feature: -2, threshold: -2.0, probabilities: [0.5,0.5] },
                TreeNode { left: -1, right: -1, feature: -2, threshold: -2.0, probabilities: [0.0,1.0] },
            ],
        },
    }
}

function ObservationFixture(kind: string) -> FittedPipelineArtifact {
    FittedPipelineArtifact {
        source: "scikit-learn",
        source_version: "1.8.0",
        model_id: "champion-" + kind,
        features: ["x"],
        input_kinds: [],
        steps: [ImputerStepOf(0.0), ScalerStepOf(0.0, 1.0)],
        estimator: EstimatorOf(kind),
    }
}

function ChallengerFixture(kind: string) -> FittedPipelineArtifact {
    let a = ObservationFixture(kind);
    a.model_id = "challenger-" + kind;
    let imp = a.steps[0].state;
    if (imp is SimpleImputerStep) { imp.statistics = [0.5]; }
    let sc = a.steps[1].state;
    if (sc is ScalerStep) { sc.means = [0.5]; sc.scales = [0.5]; }
    let est = a.estimator.state;
    if (est is LogisticState) {
        if (kind == "logistic_multinomial") {
            est.weights = [[2.0],[0.0],[-2.0]];
        } else if (kind == "logistic_binary") {
            est.weights = [[-2.0]];
        }
    } else if (est is LinearState) {
        est.intercepts = [2.0];
    } else if (est is TreeState) {
        est.nodes[0].threshold = 1.0;
    } else if (est is TreeRegressorWireState) {
        est.nodes[0].threshold = 1.0;
    } else if (est is ForestRegressorWireState) {
        est.trees[0].nodes[2].value = 100.0;
    } else if (est is GBRegressorWireState) {
        est.stages[0].nodes[2].value = 100.0;
    } else if (est is GBClassifierWireState) {
        est.stages[0][0].nodes[2].value = -5.0;
    } else if (est is HistGBRegressorWireState) {
        est.stages[0].nodes[2].value = 100.0;
    } else if (est is HistGBClassifierWireState) {
        est.stages[0][0].nodes[2].value = -5.0;
    }
    a
}

test "adaptive_matches_semantic_and_full_for_each_operation" {
    let model_paths = [
        "artifacts/fixtures/diabetes.json",
        "artifacts/fixtures/binary.json",
        "artifacts/fixtures/iris.json",
        "artifacts/fixtures/tree-smoke.json",
    ];
    for (let i = 0; i < model_paths.length(); i += 1) {
        let model = baml.fs.read(model_paths[i]);
        let features = DecodePipelineArtifact(model).features;
        let row: (float | string | null)[] = [];
        for (let name in features) {
            row.push(null);
        }
        let raw = baml.json.stringify(TabularBatchInput {
            features: features,
            rows: [row, row],
        });
        let policy = DecodeAdaptivePolicy(`{"max_escalated_rows":1}`);
        let operations = if (i == 0) {
            ["predict"]
        } else {
            ["predict", "predict-proba"]
        };
        for (let operation in operations) {
            let semantic = RunBatch(model, raw, operation, ObservationMode.Semantic);
            let full = RunBatch(model, raw, operation, ObservationMode.Full);
            let adaptive = RunBatch(
                model,
                raw,
                operation,
                ObservationMode.Adaptive,
                policy = policy,
            );
            assert.equal(adaptive, semantic);
            assert.equal(adaptive, full)
        }
    }
}

test "loaded_adaptive_reuses_handle_and_rejects_misapplied_policy" {
    let policy = DefaultAdaptivePolicy();
    let model = LoadPipelineModel(
        "artifacts/fixtures/iris.json",
        observation = ObservationMode.Adaptive,
        policy = policy,
    );
    let a = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/iris.json"));
    let rows = [[float.nan(), 3.0, 1.3, 0.2]];
    assert.equal(model.predict_proba(NumericCells(rows), a.features).probs, [
        ImportedIrisProbe().probs[0],
    ]);
    assert.equal(model.predict(NumericCells(rows), a.features).labels, [0]);
    assert.equal(model.predict_proba(NumericCells(rows), a.features).probs, [
        ImportedIrisProbe().probs[0],
    ]);
    assert.equal(
        model.predict(NumericCells(rows), ["wrong"]).error,
        "artifact: feature order mismatch",
    );
    let wrong = LoadPipelineModel("artifacts/fixtures/iris.json", policy = policy) catch (e) {
        let f: AdaptivePolicyError => null,
    };
    assert.equal(wrong, null);
    policy.max_escalated_rows = -1;
    let invalid = LoadPipelineModel(
        "artifacts/fixtures/iris.json",
        observation = ObservationMode.Adaptive,
        policy = policy,
    ) catch (e) {
        let f: AdaptivePolicyError => null,
    };
    assert.equal(invalid, null);
    assert.equal(model.predict(NumericCells(rows), a.features).labels, [0])
}

test "shadow_linear_binary_multinomial_and_tree_preserve_champion" {
    let kinds = [
        "linear",
        "logistic_binary",
        "logistic_multinomial",
        "decision_tree_classifier",
        "decision_tree_regressor",
        "random_forest_regressor",
        "gradient_boosting_regressor",
        "gradient_boosting_classifier",
        "hist_gradient_boosting_regressor",
        "hist_gradient_boosting_classifier",
    ];
    let healthy = `{"features":["x"],"rows":[[1],[1.5]]}`;
    let mixed = `{"features":["x"],"rows":[[null],[5],[1]]}`;
    let policy = DecodeAdaptivePolicy(`{"max_escalated_rows":1}`);
    for (let kind in kinds) {
        let a = baml.json.stringify(ObservationFixture(kind));
        let b = baml.json.stringify(ChallengerFixture(kind));
        let ops = if (IsClassifierKind(kind)) {
            ["predict", "predict-proba"]
        } else {
            ["predict"]
        };
        for (let op in ops) {
            let same = RunShadow(a, a, healthy, op, DefaultAdaptivePolicy());
            assert.is_true(same.summary.challenger_ok);
            assert.equal(same.summary.triggered_rows, 0);
            assert.equal(same.summary.label_disagreements, 0);
            assert.equal(same.summary.max_score_delta, 0.0);
            let diff = RunShadow(a, b, mixed, op, policy);
            let expected = RunBatch(a, mixed, op, ObservationMode.Semantic);
            assert.equal(diff.predictions, expected.predictions);
            assert.equal(diff.classes, expected.classes);
            assert.equal(diff.champion_model_id, expected.model_id);
            assert.is_true(diff.challenger_model_id != diff.champion_model_id);
            assert.equal(diff.schema_version, 1);
            assert.equal(diff.estimator_kind, kind);
            assert.equal(diff.operation, op);
            assert.equal(diff.summary.total_rows, 3);
            assert.is_true(diff.summary.triggered_rows >= 2);
            assert.equal(diff.summary.escalated_rows, 1);
            assert.is_true(diff.summary.capped);
            assert.equal(diff.summary.triggers.missing_input, 1);
            assert.is_true(diff.summary.triggers.extreme_zscore >= 1);
            assert.is_true(diff.summary.triggers.score_delta >= 1);
            if (IsClassifierKind(kind)) {
                assert.is_true(diff.summary.label_disagreements > 0)
            }
        }
    }
}

test "shadow_strict_model_input_and_operation_compatibility" {
    let a = ObservationFixture("logistic_binary");
    let input = `{"features":["x"],"classes":[0,1],"rows":[[1]]}`;
    let b = ChallengerFixture("logistic_binary");
    let p = DefaultAdaptivePolicy();
    let raw = baml.json.stringify(a);
    assert.is_true(
        RunShadow(raw, baml.json.stringify(b), input, "predict", p).summary.challenger_ok,
    );
    let invalid_pairs = [
        baml.json.stringify(ObservationFixture("linear")),
        baml.json.stringify(ObservationFixture("logistic_multinomial")),
        baml.json.stringify(ObservationFixture("decision_tree_classifier")),
        "{",
    ];
    b.features = ["z"];
    invalid_pairs.push(baml.json.stringify(b));
    b.features = ["x"];
    let est = b.estimator.state;
    if (est is LogisticState) { est.classes = [2, 3]; }
    invalid_pairs.push(baml.json.stringify(b));
    for (let other in invalid_pairs) {
        let output: ShadowOutput? = RunShadow(raw, other, input, "predict", p) catch_all (e) {
            _ => null,
        };
        assert.equal(output, null)
    }
    for (
        let wrong_input in [
            `{"features":["z"],"rows":[[1]]}`,
            `{"features":["x"],"classes":[1,0],"rows":[[1]]}`,
        ]
    ) {
        let output: ShadowOutput? = RunShadow(raw, raw, wrong_input, "predict", p) catch_all (e) {
            _ => null,
        };
        assert.equal(output, null)
    }
    let linear = baml.json.stringify(ObservationFixture("linear"));
    let linear_input = `{"features":["x"],"rows":[[1]]}`;
    for (let op in ["predict-proba", "fit"]) {
        let output: ShadowOutput? = RunShadow(linear, linear, linear_input, op, p) catch_all (e) {
            _ => null,
        };
        assert.equal(output, null)
    }
    // Regression kinds are predict-only: predict-proba is rejected on them.
    for (let reg_kind in ["decision_tree_regressor", "random_forest_regressor", "gradient_boosting_regressor", "hist_gradient_boosting_regressor"]) {
        let reg = baml.json.stringify(ObservationFixture(reg_kind));
        let reg_input = `{"features":["x"],"rows":[[1]]}`;
        for (let op in ["predict-proba", "fit"]) {
            let output: ShadowOutput? = RunShadow(reg, reg, reg_input, op, p) catch_all (e) {
                _ => null,
            };
            assert.equal(output, null)
        }
    }
}

test "shadow_isolates_challenger_overflow_and_champion_failures_are_fatal" {
    let a = ObservationFixture("linear");
    let b = ChallengerFixture("linear");
    let sc = b.steps[1].state;
    if (sc is ScalerStep) { sc.means = [0.0]; sc.scales = [1.0]; }
    let est_b = b.estimator.state;
    if (est_b is LinearState) { est_b.weights = [[1e308]]; }
    let raw_a = baml.json.stringify(a);
    let raw_b = baml.json.stringify(b);
    let input = `{"features":["x"],"rows":[[2]]}`;
    let p = DecodeAdaptivePolicy(`{"max_escalated_rows":0}`);
    let r = RunShadow(raw_a, raw_b, input, "predict", p);
    assert.equal(r.predictions, [4.0]);
    assert.is_true(!r.summary.challenger_ok);
    assert.equal(r.summary.escalated_rows, 0);
    let error = r.summary.challenger_error;
    assert.is_true(error != null && error.stage == "linear_prediction");
    let output: ShadowOutput? = RunShadow(raw_b, raw_a, input, "predict", p) catch_all (e) {
        _ => null,
    };
    assert.equal(output, null);

    let est_a = a.estimator.state;
    if (est_a is LinearState) { est_a.weights = [[0.0]]; est_a.intercepts = [1e308]; }
    let est_b2 = b.estimator.state;
    if (est_b2 is LinearState) { est_b2.weights = [[0.0]]; est_b2.intercepts = [-1e308]; }
    let wide = RunShadow(
        baml.json.stringify(a),
        baml.json.stringify(b),
        input,
        "predict",
        p,
    );
    assert.is_true(wide.summary.challenger_ok);
    assert.equal(wide.summary.triggers.score_delta, 1);
    assert.is_true(IsFinite(wide.summary.max_score_delta));
    assert.is_true(baml.json.stringify(wide).length() > 0)
}

test "adaptive_snapshot_guard_stays_lazy_until_a_row_is_replayed" {
    let model = ExecutablePipeline(ObservationFixture("linear"));
    let policy = DefaultAdaptivePolicy();
    assert.equal(
        RunAdaptive(model, [[1.0]], ["x"], Operation.Predict, policy).values,
        [2.0],
    );
    assert.is_true(!model.guard.captured);
    policy.max_escalated_rows = 0;
    assert.equal(
        RunAdaptive(model, [[float.nan()]], ["x"], Operation.Predict, policy).values,
        [0.0],
    );
    assert.is_true(!model.guard.captured);
    policy.max_escalated_rows = 1;
    assert.equal(
        RunAdaptive(model, [[float.nan()]], ["x"], Operation.Predict, policy).values,
        [0.0],
    );
    assert.is_true(model.guard.captured);
    assert.equal(
        RunAdaptive(model, [[5.0]], ["x"], Operation.Predict, policy).values,
        [10.0],
    );
    assert.is_true(model.guard.captured)
}


test "shadow_rejects_int_vs_string_class_mismatch_and_accepts_string_classes" {
    let a = ObservationFixture("logistic_binary");
    let p = DefaultAdaptivePolicy();
    let raw = baml.json.stringify(a);
    let b = ChallengerFixture("logistic_binary");
    let input = `{"features":["x"],"rows":[[1]]}`;
    // String classes on the challenger against the int-class champion: rejected.
    let est = b.estimator.state;
    if (est is LogisticState) { est.classes = ["zero", "one"]; }
    let out: ShadowOutput? = RunShadow(raw, baml.json.stringify(b), input, "predict", p) catch_all (e) {
        _ => null,
    };
    assert.equal(out, null)
    // String classes in the input against the int-class champion: rejected too.
    let str_input = `{"features":["x"],"classes":["0","1"],"rows":[[1]]}`;
    let out2: ShadowOutput? = RunShadow(raw, raw, str_input, "predict", p) catch_all (e) {
        _ => null,
    };
    assert.equal(out2, null)
    // String-class champion vs itself with matching ordered string classes works.
    let s = PipelineFixture("v3-strlabels-binary-logreg");
    let o = PipelineOracle()["v3-strlabels-binary-logreg"];
    let sout = RunShadow(s, s, baml.json.stringify(o.input), "predict", p);
    assert.is_true(sout.summary.challenger_ok)
    assert.equal(sout.classes, ["approved", "rejected"])
    let exp = o.predict_labels;
    if (exp != null) { assert.equal(sout.predictions, exp) }
}

test "shadow_cross_family_same_task_and_task_mismatch_rejected" {
    let p = DefaultAdaptivePolicy();
    let input = `{"features":["x"],"rows":[[1],[2]]}`;
    // Classifier cross-family: logistic_binary champion vs decision tree
    // challenger with aligned ordered classes.
    let a = ObservationFixture("logistic_binary");
    let b = ObservationFixture("decision_tree_classifier");
    let est = b.estimator.state;
    if (est is TreeState) { est.classes = [0, 1]; }
    let out = RunShadow(baml.json.stringify(a), baml.json.stringify(b), input, "predict-proba", p);
    assert.equal(out.estimator_kind, "logistic_binary")
    assert.equal(out.challenger_estimator_kind, "decision_tree_classifier")
    assert.equal(out.schema_version, 1)
    assert.is_true(out.summary.challenger_ok)
    assert.equal(out.summary.total_rows, 2)
    let preds = out.predictions;
    assert.is_true(preds is float[][])
    // Regressor cross-family: linear champion vs regression tree challenger.
    let la = ObservationFixture("linear");
    let lb = ObservationFixture("decision_tree_regressor");
    let rout = RunShadow(baml.json.stringify(la), baml.json.stringify(lb), input, "predict", p);
    assert.equal(rout.estimator_kind, "linear")
    assert.equal(rout.challenger_estimator_kind, "decision_tree_regressor")
    let vals = rout.predictions;
    assert.is_true(vals is float[] && vals.length() == 2)
    // Task mismatch (classifier vs regressor) is rejected, both directions.
    let mm1: ShadowOutput? = RunShadow(baml.json.stringify(a), baml.json.stringify(la), input, "predict", p) catch_all (e) { _ => null };
    assert.equal(mm1, null)
    let mm2: ShadowOutput? = RunShadow(baml.json.stringify(la), baml.json.stringify(a), input, "predict", p) catch_all (e) { _ => null };
    assert.equal(mm2, null)
    // predict-proba on a regressor pair is still rejected.
    let rp: ShadowOutput? = RunShadow(baml.json.stringify(la), baml.json.stringify(lb), input, "predict-proba", p) catch_all (e) { _ => null };
    assert.equal(rp, null)
    // Cross-family challenger failure isolation: tree champion vs overflowing
    // linear challenger returns champion values with challenger_ok = false.
    let bad = ChallengerFixture("linear");
    let est2 = bad.estimator.state;
    if (est2 is LinearState) { est2.weights = [[1e308]]; est2.intercepts = [1e308]; }
    let iso = RunShadow(baml.json.stringify(lb), baml.json.stringify(bad), input, "predict", p);
    assert.is_true(!iso.summary.challenger_ok)
    assert.equal(iso.estimator_kind, "decision_tree_regressor")
    let ivals = iso.predictions;
    assert.is_true(ivals is float[])
    if (ivals is float[]) { assert.equal(ivals, [3.0, 3.0]) }
}
