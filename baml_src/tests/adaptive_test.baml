test "adaptive_policy_defaults_and_optional_json_fields" {
    let d = DefaultAdaptivePolicy();
    assert.is_true(
        d.enable_missing_input
            && d.enable_extreme_zscore
            && d.enable_low_margin
            && d.enable_label_disagreement
            && d.enable_score_delta,
    );
    assert.equal(
        [
            d.max_abs_z,
            d.min_proba_margin,
            d.max_proba_delta,
            d.max_pred_delta,
        ],
        [4.0, 0.2, 0.15, 1.0],
    );
    assert.equal(d.max_escalated_rows, 64);
    let fields = DecodeAdaptivePolicyOverride(
        `{"enable_low_margin":false,"max_abs_z":null,"max_escalated_rows":0}`,
    );
    assert.equal(fields.enable_low_margin, false);
    assert.equal(fields.enable_missing_input, null);
    assert.equal(fields.max_abs_z, null);
    let p = DecodeAdaptivePolicy(
        `{"enable_low_margin":false,"max_abs_z":null,"max_escalated_rows":0}`,
    );
    assert.equal(p.enable_low_margin, false);
    assert.equal(p.enable_missing_input, true);
    assert.equal(p.max_abs_z, 4.0);
    assert.equal(p.max_escalated_rows, 0);
    let boundary = DecodeAdaptivePolicy(
        `{"min_proba_margin":0,"max_proba_delta":1,"max_pred_delta":0}`,
    );
    assert.equal(boundary.min_proba_margin, 0.0);
    assert.equal(boundary.max_proba_delta, 1.0);
    assert.equal(boundary.max_pred_delta, 0.0)
}

test "adaptive_policy_rejects_bad_json_and_thresholds" {
    let invalid = [
        "{",
        "null",
        "[]",
        `{"unknown":true}`,
        `{"enable_low_margin":1}`,
        `{"max_abs_z":"4"}`,
        `{"max_escalated_rows":1.5}`,
        `{"max_escalated_rows":1.0}`,
        `{"max_abs_z":0}`,
        `{"max_abs_z":-1}`,
        `{"max_abs_z":1e309}`,
        `{"min_proba_margin":-0.1}`,
        `{"min_proba_margin":1.1}`,
        `{"max_proba_delta":-0.1}`,
        `{"max_proba_delta":1.1}`,
        `{"max_pred_delta":-1}`,
        `{"max_escalated_rows":-1}`,
    ];
    for (let raw in invalid) {
        let valid = (DecodeAdaptivePolicy(raw) catch (e) {
            let f: AdaptivePolicyError => null,
        }) != null;
        assert.is_true(!valid)
    }
    for (let value in [float.nan(), 1e308 * 2.0, -1e308 * 2.0]) {
        let p = DefaultAdaptivePolicy();
        p.max_abs_z = value;
        assert.is_true(!PolicyIsValid(p));
        p.max_abs_z = 4.0;
        p.min_proba_margin = value;
        assert.is_true(!PolicyIsValid(p));
        p.min_proba_margin = 0.2;
        p.max_proba_delta = value;
        assert.is_true(!PolicyIsValid(p));
        p.max_proba_delta = 0.15;
        p.max_pred_delta = value;
        assert.is_true(!PolicyIsValid(p))
    }
}

function PolicyIsValid(p: AdaptivePolicy) -> bool {
    ValidateAdaptivePolicy(p) catch (e) {
        let f: AdaptivePolicyError => {
            return false;
        },
    };
    true
}

function Signal(
    missing: bool,
    z: float,
    probs: float[],
    label: int?,
    prediction: float,
) -> AdaptiveRowSignals {
    AdaptiveRowSignals {
        has_nan: missing,
        max_abs_z: z,
        probabilities: probs,
        label: label,
        prediction: prediction,
        tree_votes: [],
        tree_values: [],
    }
}

test "adaptive_triggers_are_ordered_inclusive_and_capped" {
    let p = DecodeAdaptivePolicy(`{"min_proba_margin":0.25,"max_proba_delta":0.25}`);
    let a = [
        Signal(false, 0.0, [0.875, 0.125], 0, 0.0),
        Signal(true, 0.0, [0.875, 0.125], 0, 0.0),
        Signal(false, 4.0, [0.875, 0.125], 0, 0.0),
        Signal(false, 0.0, [0.625, 0.375], 0, 0.0),
        Signal(true, 4.0, [0.625, 0.375], 0, 0.0),
        Signal(false, 0.0, [0.875, 0.125], 0, 0.0),
        Signal(false, 0.0, [0.875, 0.125], 0, 0.0),
        Signal(false, 0.0, [0.875, 0.125], 0, 0.0),
    ];
    let b = [
        a[0],
        a[1],
        a[2],
        a[3],
        Signal(true, 4.0, [0.375, 0.625], 1, 0.0),
        Signal(false, 0.0, [0.625, 0.375], 0, 0.0),
        Signal(false, 0.0, [0.875, 0.125], 1, 0.0),
        Signal(false, 4.0, [0.875, 0.125], 0, 0.0),
    ];
    let single = EvaluateTriggers(p, a);
    assert.equal(single.triggered_rows, 4);
    assert.equal(single.rows[0].trigger_reasons, "missing_input");
    assert.equal(single.rows[1].trigger_reasons, "extreme_zscore");
    assert.equal(single.rows[2].trigger_reasons, "low_margin");
    assert.equal(
        single.rows[3].trigger_reasons,
        "missing_input,extreme_zscore,low_margin",
    );
    let all = EvaluateTriggers(p, a, challenger = b);
    assert.equal(all.triggered_rows, 7);
    assert.equal(all.escalated_rows, 7);
    assert.is_true(!all.capped);
    assert.equal(
        all.rows[3].trigger_reasons,
        "missing_input,extreme_zscore,low_margin,label_disagreement,score_delta",
    );
    assert.equal(all.rows[4].trigger_reasons, "low_margin,score_delta");
    assert.equal(all.rows[5].trigger_reasons, "label_disagreement");
    assert.equal(all.rows[6].trigger_reasons, "extreme_zscore");
    assert.equal(all.triggers.missing_input, 2);
    assert.equal(all.triggers.extreme_zscore, 3);
    assert.equal(all.triggers.low_margin, 3);
    assert.equal(all.triggers.label_disagreement, 2);
    assert.equal(all.triggers.score_delta, 2);
    assert.equal(all.label_disagreements, 2);
    assert.equal(all.max_score_delta, 0.25);
    for (let cap in [0, 2, 7, 8]) {
        p.max_escalated_rows = cap;
        let capped = EvaluateTriggers(p, a, challenger = b);
        assert.equal(capped.triggered_rows, 7);
        assert.equal(capped.triggers, all.triggers);
        assert.equal(capped.capped, cap < 7);
        assert.equal(capped.escalated_rows, if (cap < 7) { cap } else { 7 });
        for (let i = 0; i < capped.rows.length(); i += 1) {
            assert.equal(capped.rows[i].row_index, i + 1)
        }
    }
    let disabled = DecodeAdaptivePolicy(
        `{"enable_missing_input":false,"enable_extreme_zscore":false,"enable_low_margin":false,"enable_label_disagreement":false,"enable_score_delta":false}`,
    );
    let off = EvaluateTriggers(disabled, a, challenger = b);
    assert.equal(off.triggered_rows, 0);
    assert.equal(off.label_disagreements, 2);
    assert.equal(off.max_score_delta, 0.25)
}

test "adaptive_regression_score_boundary_and_snapshot_guard" {
    let a = [
        Signal(false, 0.0, [], null, 2.0),
        Signal(false, 0.0, [], null, 2.0),
    ];
    let b = [
        Signal(false, 0.0, [], null, 1.5),
        Signal(false, 0.0, [], null, 3.0),
    ];
    let r = EvaluateTriggers(DefaultAdaptivePolicy(), a, challenger = b);
    assert.equal(r.triggered_rows, 1);
    assert.equal(r.rows[0].row_index, 1);
    assert.equal(r.rows[0].trigger_reasons, "score_delta");
    assert.equal(r.max_score_delta, 1.0);
    assert.is_true(HasMissingInput([0.0, float.nan()]));
    assert.is_true(!HasMissingInput([0.0, 1.0]));
    assert.equal(MaxAbsoluteValue([-4.0, 3.0]), 4.0);
    let guard = SnapshotGuard { captured: false };
    assert.is_true(guard.claim());
    assert.is_true(!guard.claim())
}

test "adaptive_policy_rejected_before_decoding_model_or_batch" {
    let policy = DefaultAdaptivePolicy();
    let linear = PreparePipelineModel("{", policy = policy) catch (e) {
        let failure: AdaptivePolicyError => null,
    };
    let logistic = PreparePipelineModel("{", policy = policy) catch (e) {
        let failure: AdaptivePolicyError => null,
    };
    let tree = PreparePipelineModel("{", policy = policy) catch (e) {
        let failure: AdaptivePolicyError => null,
    };
    let batch = RunBatch(
        "{",
        "{",
        "predict",
        ObservationMode.Semantic,
        policy = policy,
    ) catch (e) {
        let failure: AdaptivePolicyError => null,
    };
    assert.equal(linear, null);
    assert.equal(logistic, null);
    assert.equal(tree, null);
    assert.equal(batch, null);

    policy.max_escalated_rows = -1;
    let invalid = RunBatch(
        "{",
        "{",
        "predict",
        ObservationMode.Adaptive,
        policy = policy,
    ) catch (e) {
        let failure: AdaptivePolicyError => null,
    };
    assert.equal(invalid, null)
}


test "zscore_signal_scoped_to_centered_scaled_standard_scaler" {
    let mk = (with_mean: bool, with_std: bool) -> ExecutableModel {
        let a = FittedPipelineArtifact {
            source: "scikit-learn",
            source_version: "1.8.0",
            model_id: "zscore-test",
            features: ["x"],
            input_kinds: [],
            steps: [PipelineStep {
                kind: "standard_scaler",
                n_features_in: 1,
                n_features_out: 1,
                state: ScalerStep { means: [0.0], scales: [1.0], with_mean: with_mean, with_std: with_std },
            }],
            estimator: PipelineEstimator {
                kind: "linear",
                n_features_in: 1,
                state: LinearState { weights: [[1.0]], intercepts: [0.0] },
            },
        };
        ExecutablePipeline(a)
    };
    let s1: AdaptiveRowSignals[] = [];
    mk(true, true).run(NumericExecutionInput { rows: [[1e6]] }, Operation.Predict, ObservationMode.Timing, signals = s1);
    assert.equal(s1.length(), 1);
    assert.equal(s1[0].max_abs_z, 1e6);
    let s2: AdaptiveRowSignals[] = [];
    mk(true, false).run(NumericExecutionInput { rows: [[1e6]] }, Operation.Predict, ObservationMode.Timing, signals = s2);
    assert.equal(s2[0].max_abs_z, 0.0);
    let s3: AdaptiveRowSignals[] = [];
    mk(false, true).run(NumericExecutionInput { rows: [[1e6]] }, Operation.Predict, ObservationMode.Timing, signals = s3);
    assert.equal(s3[0].max_abs_z, 0.0);
}

function ForestSignal(probs: float[], label: int, votes: int[]) -> AdaptiveRowSignals {
    AdaptiveRowSignals {
        has_nan: false,
        max_abs_z: 0.0,
        probabilities: probs,
        label: label,
        prediction: 0.0,
        tree_votes: votes,
        tree_values: [],
    }
}

function ForestRegSignal(prediction: float, values: float[]) -> AdaptiveRowSignals {
    AdaptiveRowSignals {
        has_nan: false,
        max_abs_z: 0.0,
        probabilities: [],
        label: null,
        prediction: prediction,
        tree_votes: [],
        tree_values: values,
    }
}

test "tree_disagreement_trigger_policy_defaults_validation_and_overrides" {
    // Off by default: existing policies and healthy batches are unchanged.
    let d = DefaultAdaptivePolicy();
    assert.is_true(!d.enable_tree_disagreement);
    assert.equal(d.max_tree_disagreement, 0.3);
    assert.equal(d.max_tree_std, 1.0);
    let decoded = DecodeAdaptivePolicy(`{"enable_tree_disagreement":true,"max_tree_disagreement":0.5,"max_tree_std":2.5,"max_escalated_rows":3}`);
    assert.is_true(decoded.enable_tree_disagreement);
    assert.equal(decoded.max_tree_disagreement, 0.5);
    assert.equal(decoded.max_tree_std, 2.5);
    assert.equal(decoded.max_escalated_rows, 3);
    // Defaults preserved for omitted keys.
    let partial = DecodeAdaptivePolicy(`{"enable_tree_disagreement":true}`);
    assert.equal(partial.max_tree_disagreement, 0.3);
    assert.equal(partial.max_tree_std, 1.0);
    // Validation rejects out-of-range / non-finite thresholds.
    for (let bad in [`{"max_tree_disagreement":1.5}`, `{"max_tree_disagreement":-0.1}`,
                     `{"max_tree_std":-1.0}`, `{"enable_tree_disagreement":"yes"}`,
                     `{"unknown_trigger":true}`]) {
        let failed: AdaptivePolicy? = DecodeAdaptivePolicy(bad) catch (e) {
            let f: AdaptivePolicyError => null,
        };
        assert.equal(failed, null)
    }
}

test "tree_disagreement_classifier_vote_split_and_regressor_std_boundaries" {
    let p = DecodeAdaptivePolicy(`{"enable_tree_disagreement":true,"max_tree_disagreement":0.5,"max_tree_std":1.0,"enable_low_margin":false,"enable_missing_input":false,"enable_extreme_zscore":false,"enable_label_disagreement":false,"enable_score_delta":false}`);
    // 3 trees, 1 disagrees with the ensemble argmax -> rate 1/3 < 0.5: no fire.
    let consensus = [ForestSignal([0.8, 0.2], 0, [0, 0, 1])];
    let r1 = EvaluateTriggers(p, consensus);
    assert.equal(r1.triggers.tree_disagreement, 0);
    assert.equal(r1.triggered_rows, 0);
    // 2 of 4 trees disagree -> rate 0.5 == max_tree_disagreement: fires (inclusive).
    let split = [ForestSignal([0.6, 0.4], 0, [0, 0, 1, 1])];
    let r2 = EvaluateTriggers(p, split);
    assert.equal(r2.triggers.tree_disagreement, 1);
    assert.equal(r2.rows[0].trigger_reasons, "tree_disagreement");
    // Regressor: population std of [1, 3] is 1.0 == max_tree_std: fires.
    let reg = [ForestRegSignal(2.0, [1.0, 3.0])];
    let r3 = EvaluateTriggers(p, reg);
    assert.equal(r3.triggers.tree_disagreement, 1);
    // Consensus regression [2, 2] -> std 0: no fire.
    let reg_ok = [ForestRegSignal(2.0, [2.0, 2.0])];
    assert.equal(EvaluateTriggers(p, reg_ok).triggers.tree_disagreement, 0);
    // Non-forest signals no-op cleanly (empty per-tree arrays).
    let plain = [Signal(false, 0.0, [0.9, 0.1], 0, 0.0)];
    let r4 = EvaluateTriggers(p, plain);
    assert.equal(r4.triggers.tree_disagreement, 0);
    assert.equal(r4.triggered_rows, 0);
    // Disabled by default: same disagreeing forest does not fire.
    let off = DefaultAdaptivePolicy();
    assert.equal(EvaluateTriggers(off, split).triggers.tree_disagreement, 0);
    // Shadow: fires if either side exceeds the threshold.
    let chall = [ForestSignal([0.2, 0.8], 1, [1, 1, 1, 1])];
    let both = EvaluateTriggers(p, split, challenger = chall);
    assert.equal(both.triggers.tree_disagreement, 1);
    // Cap still applies with the new reason last in stable order.
    let cap = DecodeAdaptivePolicy(`{"enable_tree_disagreement":true,"max_tree_disagreement":0.0,"max_escalated_rows":1,"enable_low_margin":false,"enable_missing_input":false,"enable_extreme_zscore":false,"enable_label_disagreement":false,"enable_score_delta":false}`);
    let many = [ForestSignal([0.6, 0.4], 0, [0, 1]), ForestSignal([0.6, 0.4], 0, [0, 1])];
    let r5 = EvaluateTriggers(cap, many);
    assert.equal(r5.triggered_rows, 2);
    assert.equal(r5.escalated_rows, 1);
    assert.is_true(r5.capped);
    assert.equal(r5.rows[0].trigger_reasons, "tree_disagreement");
}

test "tree_disagreement_end_to_end_on_forest_fixture" {
    // v3-forest-impute-scale is an 8-tree random forest classifier: with the
    // trigger enabled, some rows escalate with tree_disagreement; with the
    // default policy, none do. Predictions are identical regardless.
    let model = PipelineFixture("v3-forest-impute-scale");
    let o = PipelineOracle()["v3-forest-impute-scale"];
    let raw = baml.json.stringify(o.input);
    let on = RunShadow(model, model, raw, "predict", DecodeAdaptivePolicy(`{"enable_tree_disagreement":true,"max_tree_disagreement":0.0}`));
    assert.is_true(on.summary.triggers.tree_disagreement >= 1)
    let off = RunShadow(model, model, raw, "predict", DefaultAdaptivePolicy());
    assert.equal(off.summary.triggers.tree_disagreement, 0)
    let semantic = RunBatch(model, raw, "predict", ObservationMode.Semantic);
    assert.equal(on.predictions, semantic.predictions)
    assert.equal(off.predictions, semantic.predictions)
    // Regressor forest: v3-forest-regressor with max_tree_std 0 fires on any variance.
    let reg = PipelineFixture("v3-forest-regressor");
    let ro = PipelineOracle()["v3-forest-regressor"];
    let rraw = baml.json.stringify(ro.input);
    let reg_on = RunShadow(reg, reg, rraw, "predict", DecodeAdaptivePolicy(`{"enable_tree_disagreement":true,"max_tree_std":0.0}`));
    assert.is_true(reg_on.summary.triggers.tree_disagreement >= 1)
    let reg_off = RunShadow(reg, reg, rraw, "predict", DefaultAdaptivePolicy());
    assert.equal(reg_off.summary.triggers.tree_disagreement, 0)
    // Non-forest models never fire tree_disagreement.
    let tree = PipelineFixture("v3-tree-impute");
    let to = PipelineOracle()["v3-tree-impute"];
    let tree_on = RunShadow(tree, tree, baml.json.stringify(to.input), "predict", DecodeAdaptivePolicy(`{"enable_tree_disagreement":true,"max_tree_disagreement":0.0,"max_tree_std":0.0}`));
    assert.equal(tree_on.summary.triggers.tree_disagreement, 0)
}

test "tree_disagreement_per_tree_collection_is_opt_in" {
    // Review #116: per-tree vote/value capture must happen only when the
    // resolved policy enables the trigger, not with generic signal collection.
    let clf = ExecutablePipeline(PreparePipelineArtifact(PipelineFixture("v3-forest-impute-scale")));
    let co = PipelineOracle()["v3-forest-impute-scale"];
    let cin = baml.json.decode<TabularBatchInput>(baml.json.stringify(co.input));
    let cr = BatchRowsNumeric(cin, 4);
    let cexec: ExecutionInput = NumericExecutionInput { rows: cr.value };
    let plain = clf.run(cexec, Operation.Predict, ObservationMode.Semantic);
    // Disabled: signals are collected but carry no per-tree payloads.
    let s_off: AdaptiveRowSignals[] = [];
    let off = clf.run(cexec, Operation.Predict, ObservationMode.Semantic, signals = s_off, collect_tree_disagreement = false);
    assert.equal(off.labels, plain.labels);
    assert.is_true(s_off.length() > 0);
    for (let s in s_off) {
        assert.equal(s.tree_votes.length(), 0);
        assert.equal(s.tree_values.length(), 0);
    }
    // Enabled policy but disabled collection: the trigger still cannot fire.
    let p_on = DecodeAdaptivePolicy(`{"enable_tree_disagreement":true,"max_tree_disagreement":0.0}`);
    assert.equal(EvaluateTriggers(p_on, s_off).triggers.tree_disagreement, 0);
    // Enabled: per-tree votes are collected (8 trees) and predictions unchanged.
    let s_on: AdaptiveRowSignals[] = [];
    let on = clf.run(cexec, Operation.Predict, ObservationMode.Semantic, signals = s_on, collect_tree_disagreement = true);
    assert.equal(on.labels, plain.labels);
    for (let s in s_on) {
        assert.equal(s.tree_votes.length(), 8);
    }
    assert.is_true(EvaluateTriggers(p_on, s_on).triggers.tree_disagreement >= 1);
    // Regressor forest: same gating on per-tree leaf values.
    let reg = ExecutablePipeline(PreparePipelineArtifact(PipelineFixture("v3-forest-regressor")));
    let ro = PipelineOracle()["v3-forest-regressor"];
    let rin = baml.json.decode<TabularBatchInput>(baml.json.stringify(ro.input));
    let rr = BatchRowsNumeric(rin, 10);
    let rexec: ExecutionInput = NumericExecutionInput { rows: rr.value };
    let rplain = reg.run(rexec, Operation.Predict, ObservationMode.Semantic);
    let r_off: AdaptiveRowSignals[] = [];
    let r_off_run = reg.run(rexec, Operation.Predict, ObservationMode.Semantic, signals = r_off, collect_tree_disagreement = false);
    assert.equal(r_off_run.values, rplain.values);
    for (let s in r_off) {
        assert.equal(s.tree_values.length(), 0);
        assert.equal(s.tree_votes.length(), 0);
    }
    let p_reg = DecodeAdaptivePolicy(`{"enable_tree_disagreement":true,"max_tree_std":0.0}`);
    assert.equal(EvaluateTriggers(p_reg, r_off).triggers.tree_disagreement, 0);
    let r_on: AdaptiveRowSignals[] = [];
    let r_on_run = reg.run(rexec, Operation.Predict, ObservationMode.Semantic, signals = r_on, collect_tree_disagreement = true);
    assert.equal(r_on_run.values, rplain.values);
    for (let s in r_on) {
        assert.equal(s.tree_values.length(), 8);
    }
    assert.is_true(EvaluateTriggers(p_reg, r_on).triggers.tree_disagreement >= 1)
}
