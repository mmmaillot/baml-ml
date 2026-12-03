// #104: histogram gradient boosting kernel — float64 thresholds (no binary32
// cast), native NaN routing via missing_go_to_left, exact <= branching,
// finiteness guards and Full stage-score capture.

function TinyHistTree(go_left: bool) -> HistTreeState {
  HistTreeState { n_features: 1, nodes: [
    HistNode { left: 1, right: 2, feature: 0, threshold: 1.0, missing_go_to_left: go_left, value: 0.0 },
    HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: 10.0 },
    HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: 20.0 }
  ] }
}

function TinyHistGBRegressor() -> HistGBRegressorState {
  HistGBRegressorState {
    n_features: 1,
    baseline: [5.0],
    stages: [TinyHistTree(true), TinyHistTree(false)]
  }
}

function TinyHistGBBinary() -> HistGBClassifierState {
  HistGBClassifierState {
    n_features: 1,
    baseline: [0.0],
    classes: [0, 1],
    stages: [[
      HistTreeState { n_features: 1, nodes: [
        HistNode { left: 1, right: 2, feature: 0, threshold: 1.0, missing_go_to_left: true, value: 0.0 },
        HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: 1.0 },
        HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: -1.0 }
      ] }
    ]]
  }
}

test "hist_regressor_nan_routing_and_float64_ties" {
  // NaN routes left in stage 0 (missing_go_to_left=true) and right in stage 1.
  // Finite values compare in float64: 1.0000000596046448 (> 1.0 in float64,
  // would round to 1.0 in binary32) goes right in both stages.
  let r = HistGBRegressorPredictCore([[float.nan()], [0.0], [1.0], [1.0000000596046448]], TinyHistGBRegressor(), true);
  assert.equal(r.values, [35.0, 25.0, 25.0, 45.0])
  assert.equal(r.stage_scores, [[15.0, 35.0], [15.0, 25.0], [15.0, 25.0], [25.0, 45.0]])
  let nocap = HistGBRegressorPredictCore([[0.0]], TinyHistGBRegressor(), false);
  assert.equal(nocap.values, [25.0])
  assert.equal(nocap.stage_scores, [])
  // inf is rejected (the wire already rejects it; the kernel never sees it).
  let inf: HistGBRegressorBatchResult? = HistGBRegressorPredictCore([[float.inf()]], TinyHistGBRegressor(), false) catch_all (e) { _ => null };
  assert.equal(inf, null)
  let ragged: HistGBRegressorBatchResult? = HistGBRegressorPredictCore([[1.0, 2.0]], TinyHistGBRegressor(), false) catch_all (e) { _ => null };
  assert.equal(ragged, null)
  // Finite leaf values can still overflow the accumulated raw score.
  let huge = HistGBRegressorState { n_features: 1, baseline: [1e308],
    stages: [HistTreeState { n_features: 1, nodes: [
      HistNode { left: -1, right: -1, feature: -2, threshold: -2.0, missing_go_to_left: false, value: 1e308 } ] }] };
  assert.equal(HistGBRegressorStateError(huge), "")
  let msg = HistGBRegressorPredictCore([[0.0]], huge, false) catch (e) {
    let f: InferenceFailure => f.message,
  };
  assert.equal(msg, "hist boosting: prediction is not finite")
}

test "hist_classifier_binary_sigmoid" {
  // raw = 0 + leaf(stage0); NaN goes left (+1.0) -> label 1, prob sigmoid(1).
  let b = HistGBClassifierPredictCore([[float.nan()], [0.0], [2.0]], TinyHistGBBinary(), true);
  assert.equal(b.labels, [1, 1, 0])
  assert.is_true(Near(b.probs[0][1], 1.0 / (1.0 + Exp(-1.0))))
  assert.is_true(Near(b.probs[2][1], 1.0 / (1.0 + Exp(1.0))))
  assert.equal(b.stage_scores.length(), 3)
  assert.equal(b.stage_scores[0], [[1.0]])
}

test "hist_state_validation_errors" {
  let r = TinyHistGBRegressor();
  r.baseline = [0.0, 1.0];
  assert.equal(HistGBRegressorStateError(r), "hist boosting: invalid dimensions")
  let r2 = TinyHistGBRegressor();
  r2.stages = [];
  assert.equal(HistGBRegressorStateError(r2), "hist boosting: invalid dimensions")
  let r3 = TinyHistGBRegressor();
  r3.stages[1].n_features = 2;
  assert.equal(HistGBRegressorStateError(r3), "hist boosting: stage 1 dimensions differ")
  let r4 = TinyHistGBRegressor();
  r4.stages[0].nodes[1].feature = 0;
  assert.equal(HistGBRegressorStateError(r4), "hist boosting: stage 0: hist tree: malformed leaf")
  let r5 = TinyHistGBRegressor();
  r5.stages[0].nodes[0].left = 0;
  assert.equal(HistGBRegressorStateError(r5), "hist boosting: stage 0: hist tree: invalid child edge")
  let c = TinyHistGBBinary();
  c.baseline = [0.0, 1.0];
  assert.equal(HistGBClassifierStateError(c), "hist boosting: invalid dimensions")
  let c2 = TinyHistGBBinary();
  c2.stages[0] = [];
  assert.equal(HistGBClassifierStateError(c2), "hist boosting: stage 0 tree count differs from the baseline width")
  let c3 = TinyHistGBBinary();
  c3.baseline[0] = float.nan();
  assert.equal(HistGBClassifierStateError(c3), "hist boosting: non-finite baseline")
}
