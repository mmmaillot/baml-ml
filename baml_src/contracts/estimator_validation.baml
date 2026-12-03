// Static fitted-state validation for the terminal estimator (no tracing):
// kind resolution, kind/state agreement and per-kind fitted dimensions.
// Called by contracts/pipeline_validation.baml after the step chain;
// exact wire field sets are checked in contracts/artifact_wire.baml.
// Shared invariants (classes, finiteness) live in contracts/invariants.baml
// and kernels/.

function PipelineEstimatorError(e: PipelineEstimator, n: int) -> string {
  if (e.n_features_in != n) { return "artifact: estimator input dimension mismatch"; }
  let st = e.state;
  if (e.kind == "linear") {
    if (!(st is LinearState)) { return "artifact: estimator kind/state mismatch"; }
    if (st.weights.length() != 1 || st.intercepts.length() != 1) { return "artifact: invalid linear dimensions"; }
    return FiniteMatrixParams(st.weights, st.intercepts, n);
  }
  if (e.kind == "logistic_binary") {
    if (!(st is LogisticState)) { return "artifact: estimator kind/state mismatch"; }
    if (ClassListLength(st.classes) != 2 || !SortedUniqueClassList(st.classes) || st.weights.length() != 1 || st.intercepts.length() != 1) { return "artifact: invalid binary dimensions"; }
    return FiniteMatrixParams(st.weights, st.intercepts, n);
  }
  if (e.kind == "logistic_multinomial") {
    if (!(st is LogisticState)) { return "artifact: estimator kind/state mismatch"; }
    if (!SortedUniqueClassListMin(st.classes, 3) || st.weights.length() != ClassListLength(st.classes) || st.intercepts.length() != ClassListLength(st.classes)) { return "artifact: invalid multinomial dimensions"; }
    return FiniteMatrixParams(st.weights, st.intercepts, n);
  }
  if (e.kind == "decision_tree_classifier") {
    if (!(st is TreeState)) { return "artifact: estimator kind/state mismatch"; }
    return TreeStateError(TreeClassifierState { n_features: n, classes: st.classes, nodes: st.nodes });
  }
  if (e.kind == "random_forest_classifier") {
    if (!(st is ForestState)) { return "artifact: estimator kind/state mismatch"; }
    return ForestStateError(ForestClassifierState { n_features: n, classes: st.classes, trees: st.trees });
  }
  if (e.kind == "decision_tree_regressor") {
    if (!(st is TreeRegressorWireState)) { return "artifact: estimator kind/state mismatch"; }
    return TreeRegressorStateError(TreeRegressorState { n_features: n, nodes: st.nodes });
  }
  if (e.kind == "random_forest_regressor") {
    if (!(st is ForestRegressorWireState)) { return "artifact: estimator kind/state mismatch"; }
    return ForestRegressorStateError(ForestRegressorState { n_features: n, trees: st.trees });
  }
  if (e.kind == "gradient_boosting_regressor") {
    if (!(st is GBRegressorWireState)) { return "artifact: estimator kind/state mismatch"; }
    return GBRegressorStateError(GBRegressorState { n_features: n, init: st.init, learning_rate: st.learning_rate, stages: st.stages });
  }
  if (e.kind == "gradient_boosting_classifier") {
    if (!(st is GBClassifierWireState)) { return "artifact: estimator kind/state mismatch"; }
    return GBClassifierStateError(GBClassifierState { n_features: n, init: st.init, learning_rate: st.learning_rate, classes: st.classes, stages: st.stages });
  }
  if (e.kind == "hist_gradient_boosting_regressor") {
    if (!(st is HistGBRegressorWireState)) { return "artifact: estimator kind/state mismatch"; }
    return HistGBRegressorStateError(HistGBRegressorState { n_features: n, baseline: st.baseline, stages: st.stages });
  }
  if (e.kind == "hist_gradient_boosting_classifier") {
    if (!(st is HistGBClassifierWireState)) { return "artifact: estimator kind/state mismatch"; }
    return HistGBClassifierStateError(HistGBClassifierState { n_features: n, baseline: st.baseline, classes: st.classes, stages: st.stages });
  }
  "artifact: unsupported estimator"
}
