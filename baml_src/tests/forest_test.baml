// #76: end-to-end heterogeneous pipelines + RandomForestClassifier.
function ForestFixture(name: string) -> string {
  baml.fs.read("artifacts/fixtures/v3/" + name + ".json")
}

test "v3_forest_sklearn_parity_is_covered_by_oracle" {
  let o = PipelineOracle()["v3-ct-hetero-forest"];
  let raw_input = baml.json.stringify(o.input);
  let model = ForestFixture("v3-ct-hetero-forest");
  let probs = RunBatch(model, raw_input, "predict-proba", ObservationMode.Full);
  let labels = RunBatch(model, raw_input, "predict", ObservationMode.Timing);
  let expected = o.predict_proba;
  let expected_labels = o.predict_labels;
  assert.is_true(expected != null && expected_labels != null)
  let got = probs.predictions;
  assert.is_true(got is float[][])
  if (expected != null && got is float[][]) { assert.is_true(NearMatrix(got, expected)) }
  let got_labels = labels.predictions;
  assert.is_true(got_labels is int[])
  if (expected_labels != null && got_labels is int[]) { assert.equal(got_labels, expected_labels) }
}

test "v3_forest_rejects_malformed_estimators_at_load" {
  let base = ForestFixture("v3-forest-impute-scale");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(base)), "");
  let a = DecodePipelineArtifact(base);
  let st = a.estimator.state;
  if (st is ForestState) { st.trees = []; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  st = a.estimator.state;
  if (st is ForestState) { st.trees[0].classes = [9, 9]; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  st = a.estimator.state;
  if (st is ForestState) { st.trees[0].n_features = 3; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  a.estimator.kind = "gradient_boosting";
  assert.is_true(PipelineArtifactError(a) != "");
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
}

test "v3_forest_adaptive_and_shadow_signals" {
  let champion = ForestFixture("v3-forest-impute-scale");
  let challenger = ForestFixture("v3-forest-impute-scale-b");
  let f = baml.json.stringify(["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]);
  let input = `{"features":${f},"rows":[[null,3.0,1.3,0.2],[6.1,3.0,4.9,1.8]]}`;
  let out = RunShadow(champion, challenger, input, "predict-proba", DefaultAdaptivePolicy());
  assert.equal(out.summary.total_rows, 2)
  assert.equal(out.summary.triggers.missing_input, 1)
  assert.is_true(out.summary.challenger_ok)
  // Champion predictions are returned; forest averaged probabilities match the oracle.
  let probs = out.predictions;
  let o = PipelineOracle()["v3-forest-impute-scale"];
  let expected = o.predict_proba;
  assert.is_true(probs is float[][] && expected != null)
  if (probs is float[][] && expected != null) { assert.is_true(NearMatrix(probs, expected)) }
  // Adaptive mode returns identical predictions to Semantic on the same batch.
  let adaptive = RunBatch(champion, input, "predict-proba", ObservationMode.Adaptive);
  let semantic = RunBatch(champion, input, "predict-proba", ObservationMode.Semantic);
  assert.equal(adaptive.predictions, semantic.predictions)
  // Heterogeneous forest: missing categorical and numeric cells both fire missing_input.
  let ct = ForestFixture("v3-ct-hetero-forest");
  let fc = baml.json.stringify(["age", "income", "city"]);
  let ct_input = `{"features":${fc},"rows":[[null,55000.0,"paris"],[30.0,null,null]]}`;
  let ct_shadow = RunShadow(ct, ct, ct_input, "predict", DefaultAdaptivePolicy());
  assert.equal(ct_shadow.summary.triggers.missing_input, 2)
  assert.equal(ct_shadow.summary.triggered_rows, 2)
}


// #102: regression forest kernel — sequential mean in estimator order with
// per-tree leaf capture.
function TinyForestRegressor() -> ForestRegressorState {
  ForestRegressorState { n_features: 1, trees: [
    TreeRegressorState { n_features: 1, nodes: [
      TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 1.0, value: 0.0 },
      TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 10.0 },
      TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 20.0 }
    ] },
    TreeRegressorState { n_features: 1, nodes: [
      TreeRegressorNode { left: 1, right: 2, feature: 0, threshold: 1.0, value: 0.0 },
      TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 30.0 },
      TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 40.0 }
    ] }
  ] }
}

test "forest_regressor_mean_in_estimator_order_and_capture" {
  let r = ForestRegressorPredictCore([[0.0],[2.0],[1.0000000596046448]], TinyForestRegressor(), true);
  assert.equal(r.values, [20.0, 30.0, 20.0])
  assert.equal(r.leaves, [[1,1],[2,2],[1,1]])
  assert.equal(r.leaf_values, [[10.0,30.0],[20.0,40.0],[10.0,30.0]])
  let nocap = ForestRegressorPredictCore([[0.0]], TinyForestRegressor(), false);
  assert.equal(nocap.values, [20.0])
  assert.equal(nocap.leaves, [])
  assert.equal(nocap.leaf_values, [])
  let overflow: ForestRegressorBatchResult? = ForestRegressorPredictCore([[1e40]], TinyForestRegressor(), false) catch_all (e) { _ => null };
  assert.equal(overflow, null)
  // Finite leaves can still overflow the sequential sum: the prediction must
  // be checked for finiteness like in the linear core.
  let huge = ForestRegressorState { n_features: 1, trees: [
    TreeRegressorState { n_features: 1, nodes: [
      TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 1e308 }
    ] },
    TreeRegressorState { n_features: 1, nodes: [
      TreeRegressorNode { left: -1, right: -1, feature: -2, threshold: -2.0, value: 1e308 }
    ] }
  ] };
  assert.equal(TreeRegressorStateError(huge.trees[0]), "")
  let sum_overflow: ForestRegressorBatchResult? = ForestRegressorPredictCore([[0.0]], huge, false) catch_all (e) { _ => null };
  assert.equal(sum_overflow, null)
  let msg = ForestRegressorPredictCore([[0.0]], huge, false) catch (e) {
    let f: InferenceFailure => f.message,
  };
  assert.equal(msg, "forest: prediction is not finite")
  let bad = TinyForestRegressor();
  bad.trees[1].n_features = 2;
  assert.equal(ForestRegressorStateError(bad), "forest: tree 1 dimensions differ from the forest")
  let empty = TinyForestRegressor();
  empty.trees = [];
  assert.equal(ForestRegressorStateError(empty), "forest: invalid dimensions")
}
