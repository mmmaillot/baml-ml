// #103: gradient boosting kernel cores — stage accumulation in stage order on
// binary32-rounded rows, stable sigmoid/softmax, finiteness guards and Full
// stage-score capture.

function TinyGBRegressor() -> GBRegressorState {
  GBRegressorState {
    n_features: 1,
    init: [10.0],
    learning_rate: 0.5,
    stages: [
      TreeRegressorState { n_features: 1, nodes: [
        TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 1.0, value: 0.0 },
        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 4.0 },
        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 8.0 }
      ] },
      TreeRegressorState { n_features: 1, nodes: [
        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 2.0 }
      ] }
    ]
  }
}

function TinyGBBinary() -> GBClassifierState {
  GBClassifierState {
    n_features: 1,
    init: [0.0],
    learning_rate: 1.0,
    classes: [0, 1],
    stages: [
      [TreeRegressorState { n_features: 1, nodes: [
        TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 1.0, value: 0.0 },
        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 1.0 },
        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: -1.0 }
      ] }],
      [TreeRegressorState { n_features: 1, nodes: [
        TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 0.5 }
      ] }]
    ]
  }
}

function TinyGBMulti() -> GBClassifierState {
  GBClassifierState {
    n_features: 1,
    init: [0.2, -0.1, 0.0],
    learning_rate: 2.0,
    classes: [5, 6, 9],
    stages: [
      [
        TreeRegressorState { n_features: 1, nodes: [
          TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 1.0 } ] },
        TreeRegressorState { n_features: 1, nodes: [
          TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 0.0 } ] },
        TreeRegressorState { n_features: 1, nodes: [
          TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: -1.0 } ] }
      ]
    ]
  }
}

test "gb_regressor_stage_accumulation_and_capture" {
  // raw = 10 + 0.5*leaf(s0) + 0.5*2.0 ; float32 tie at 1.0 goes left.
  let r = GBRegressorPredictCore([[0.0],[1.0],[1.0000000596046448],[1.000000059604645]], TinyGBRegressor(), true);
  assert.equal(r.values, [13.0, 13.0, 13.0, 15.0])
  assert.equal(r.stage_scores, [[12.0, 13.0], [12.0, 13.0], [12.0, 13.0], [14.0, 15.0]])
  let nocap = GBRegressorPredictCore([[0.0]], TinyGBRegressor(), false);
  assert.equal(nocap.values, [13.0])
  assert.equal(nocap.stage_scores, [])
  let overflow: GBRegressorBatchResult? = GBRegressorPredictCore([[1e40]], TinyGBRegressor(), false) catch_all (e) { _ => null };
  assert.equal(overflow, null)
  // Finite stage leaves can still overflow the accumulated raw score.
  let huge = GBRegressorState { n_features: 1, init: [1e308], learning_rate: 1.0,
    stages: [TreeRegressorState { n_features: 1, nodes: [
      TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 1e308 } ] }] };
  assert.equal(GBRegressorStateError(huge), "")
  let msg = GBRegressorPredictCore([[0.0]], huge, false) catch (e) {
    let f: InferenceFailure => f.message,
  };
  assert.equal(msg, "boosting: prediction is not finite")
}

test "gb_classifier_binary_sigmoid_and_multiclass_softmax" {
  // raw = 0 + 1*leaf(s0) + 1*0.5 ; probs = sigmoid pair, label = raw > 0.
  let b = GBClassifierPredictCore([[0.0],[2.0]], TinyGBBinary(), true);
  assert.equal(b.labels, [1, 0])
  assert.is_true(Near(b.probs[0][1], 1.0 / (1.0 + Exp(-1.5))))
  assert.is_true(Near(b.probs[1][1], 1.0 / (1.0 + Exp(0.5))))
  assert.equal(b.stage_scores.length(), 2)
  assert.equal(b.stage_scores[0].length(), 2)
  // Multiclass: raw = init + 2*[1, 0, -1]; softmax + argmax label.
  let m = GBClassifierPredictCore([[3.0]], TinyGBMulti(), false);
  assert.equal(m.labels, [5])
  let e0 = Exp(0.2 + 2.0); let e1 = Exp(-0.1); let e2 = Exp(-2.0);
  let s = e0 + e1 + e2;
  assert.is_true(Near(m.probs[0][0], e0 / s) && Near(m.probs[0][1], e1 / s) && Near(m.probs[0][2], e2 / s))
  assert.equal(m.stage_scores, [])
}

test "gb_state_validation_errors" {
  let r = TinyGBRegressor();
  r.learning_rate = -1.0;
  assert.equal(GBRegressorStateError(r), "boosting: invalid dimensions")
  let r2 = TinyGBRegressor();
  r2.stages = [];
  assert.equal(GBRegressorStateError(r2), "boosting: invalid dimensions")
  let r3 = TinyGBRegressor();
  r3.stages[1].n_features = 2;
  assert.equal(GBRegressorStateError(r3), "boosting: stage 1 dimensions differ")
  let r4 = TinyGBRegressor();
  r4.stages[0].nodes[1].feature = 0;
  assert.equal(GBRegressorStateError(r4), "boosting: stage 0: tree: malformed leaf")
  let c = TinyGBBinary();
  c.init = [0.0, 1.0];
  assert.equal(GBClassifierStateError(c), "boosting: invalid dimensions")
  let c2 = TinyGBMulti();
  c2.stages[0] = [c2.stages[0][0], c2.stages[0][1]];
  assert.equal(GBClassifierStateError(c2), "boosting: stage 0 tree count differs from the prior width")
  let c3 = TinyGBMulti();
  c3.classes = [9, 6, 5];
  assert.equal(GBClassifierStateError(c3), "boosting: invalid dimensions")
  let c4 = TinyGBMulti();
  c4.init[0] = float.nan();
  assert.equal(GBClassifierStateError(c4), "boosting: non-finite prior")
}
