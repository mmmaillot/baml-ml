// Frozen BTEL contract span wrappers for the terminal estimator stages.
// Shared by every execution path; the fitted state stays @trace.redacted.
// @contract(btel-v1)
function ObservedLinear(x: float[][], state: TracePrivate<LinearRegressionModel>) -> NumArrayResult throws InferenceFailure {
  let r = LinearRegressionPredictCore(x, state.value, true, validated_state = true);
  if (!r.ok) { throw InferenceFailure { stage: "linear_prediction", message: r.error }; }
  r
}


// @contract(btel-v1)
function ObservedDecisionScores(x: float[][], state: TracePrivate<LogisticRegressionModel>) -> float[][] throws InferenceFailure {
  let scores: float[][] = [];
  for (let i = 0; i < x.length(); i += 1) {
    let row = ModelRowLogits(x[i],state.value);
    for (let k = 0; k < row.length(); k += 1) {
      if (!IsFinite(row[k])) { throw InferenceFailure { stage: "decision_scores", message: "artifact: non-finite decision score" }; }
    }
    scores.push(row);
  }
  scores
}


// @contract(btel-v1)
function ObservedSoftmax(scores: float[][]) -> ProbaResult throws InferenceFailure {
  let probs: float[][] = [];
  for (let i = 0; i < scores.length(); i += 1) {
    let row = SoftmaxRow(scores[i]);
    for (let k = 0; k < row.length(); k += 1) {
      if (!IsFinite(row[k])) { throw InferenceFailure { stage: "softmax", message: "logreg_predict_proba: probability is not finite" }; }
    }
    probs.push(row);
  }
  ProbaResult { ok: true, probs: probs, error: "" }
}


// @contract(btel-v1)
function ObservedLabels(scores: float[][], classes: ClassList) -> ClassArrayResult {
  ClassArrayResult { ok: true, value: ClassLabels(scores, classes), error: "" }
}

// A single semantic batch span, not one full span for every visited node.
// Full mode exposes ordered node IDs and leaf IDs; together with the load
// record and scaled inputs these reconstruct split features and thresholds.

// @contract(btel-v1)
function ObservedTreeTraversal(x: float[][], state: TracePrivate<TreeClassifierState>, capture_path: bool) -> TreeBatchResult throws InferenceFailure {
  TreePredictCore(x,state.value,capture_path, $trace = trace.timing())
}


// @contract(btel-v1)
function ObservedTreeRegression(x: float[][], state: TracePrivate<TreeRegressorState>, capture_path: bool) -> TreeRegressorBatchResult throws InferenceFailure {
  TreeRegressorPredictCore(x, state.value, capture_path, $trace = trace.timing())
}


// @contract(btel-v1)
function ObservedForestRegression(x: float[][], state: TracePrivate<ForestRegressorState>, capture_leaves: bool) -> ForestRegressorBatchResult throws InferenceFailure {
  ForestRegressorPredictCore(x, state.value, capture_leaves, $trace = trace.timing())
}


// Single batch spans for gradient boosting: one span for the whole ensemble,
// never one per stage or per tree. Full mode additionally captures the
// per-row cumulative raw score after each stage.

// @contract(btel-v1)
function ObservedGradientBoostingRegression(x: float[][], state: TracePrivate<GBRegressorState>, capture_stages: bool) -> GBRegressorBatchResult throws InferenceFailure {
  GBRegressorPredictCore(x, state.value, capture_stages, $trace = trace.timing())
}


// @contract(btel-v1)
function ObservedGradientBoostingClassification(x: float[][], state: TracePrivate<GBClassifierState>, capture_stages: bool) -> GBClassifierBatchResult throws InferenceFailure {
  GBClassifierPredictCore(x, state.value, capture_stages, $trace = trace.timing())
}


// Single batch spans for histogram gradient boosting: float64 thresholds with
// native NaN routing, one span for the whole ensemble; Full mode captures the
// per-row cumulative raw score after each stage.

// @contract(btel-v1)
function ObservedHistGradientBoostingRegression(x: float[][], state: TracePrivate<HistGBRegressorState>, capture_stages: bool) -> HistGBRegressorBatchResult throws InferenceFailure {
  HistGBRegressorPredictCore(x, state.value, capture_stages, $trace = trace.timing())
}


// @contract(btel-v1)
function ObservedHistGradientBoostingClassification(x: float[][], state: TracePrivate<HistGBClassifierState>, capture_stages: bool) -> HistGBClassifierBatchResult throws InferenceFailure {
  HistGBClassifierPredictCore(x, state.value, capture_stages, $trace = trace.timing())
}


function ClassLabels(scores: float[][], classes: ClassList) -> ClassList {
  let best: int[] = [];
  for (let i = 0; i < scores.length(); i += 1) {
    let b = 0;
    for (let k = 1; k < scores[i].length(); k += 1) {
      if (scores[i][k] > scores[i][b]) { b = k; }
    }
    best.push(b);
  }
  BestLabels(classes, best)
}

class PipelineRun {
  values float[]
  labels ClassList
  probs float[][]
  tree_votes int[][] // forest classifier: per-row per-tree argmax class index (empty otherwise)
  tree_values float[][] // forest regressor: per-row per-tree leaf value (empty otherwise)
}


class PipelineResult {
  ok bool
  values float[]
  labels ClassList
  probs float[][]
  error string
}


// The estimator consumes a dense finite float64 matrix; missing or
// non-numeric values that survived preprocessing are rejected here.

function RunPipelineEstimator(x: float[][], a: FittedPipelineArtifact, operation: Operation, full: bool, compute_probs: bool, collect_tree_disagreement: bool, opts: trace.Options) -> PipelineRun throws InferenceFailure {
  let e = a.estimator;
  let st = e.state;
  if (st is LinearState) {
    if (operation == Operation.PredictProba) {
      throw InferenceFailure { stage: "input_validation", message: "predict-proba requires a classifier estimator" };
    }
    let r = ObservedLinear(x, TracePrivate<LinearRegressionModel> { value: LinearRegressionModel { coefficients: st.weights[0], intercept: st.intercepts[0], n_features: e.n_features_in } }, $trace = opts);
    return PipelineRun { values: r.value, labels: EmptyClassList(), probs: [] , tree_votes: [], tree_values: [] };
  }
  if (st is LogisticState) {
    let model = PipelineLogisticModel(e);
    let scores = ObservedDecisionScores(x, TracePrivate<LogisticRegressionModel> { value: model }, $trace = opts);
    if (operation == Operation.PredictProba) {
      let p = ObservedSoftmax(scores, $trace = opts);
      return PipelineRun { values: [], labels: ClassLabels(scores, st.classes), probs: p.probs , tree_votes: [], tree_values: [] };
    }
    let l = ObservedLabels(scores, st.classes, $trace = opts);
    let probs: float[][] = [];
    if (compute_probs) {
      for (let i = 0; i < scores.length(); i += 1) { probs.push(SoftmaxRow(scores[i])); }
    }
    return PipelineRun { values: [], labels: l.value, probs: probs , tree_votes: [], tree_values: [] };
  }
  if (st is TreeState) {
    let r = ObservedTreeTraversal(x, TracePrivate<TreeClassifierState> { value: TreeClassifierState { n_features: e.n_features_in, classes: st.classes, nodes: st.nodes } }, full, $trace = opts);
    return PipelineRun { values: [], labels: r.labels, probs: r.probs , tree_votes: [], tree_values: [] };
  }
  if (st is ForestState) {
    let capture = full || collect_tree_disagreement;
    let r = ObservedForestTraversal(x, TracePrivate<ForestClassifierState> { value: ForestClassifierState { n_features: e.n_features_in, classes: st.classes, trees: st.trees } }, capture, $trace = opts);
    let votes: int[][] = [];
    if (collect_tree_disagreement) {
      for (let i = 0; i < x.length(); i += 1) {
        let row_votes: int[] = [];
        for (let t = 0; t < st.trees.length(); t += 1) {
          let probs = st.trees[t].nodes[r.leaves[i][t]].probabilities;
          let b = 0;
          for (let k = 1; k < probs.length(); k += 1) {
            if (probs[k] > probs[b]) { b = k; }
          }
          row_votes.push(b);
        }
        votes.push(row_votes);
      }
    }
    return PipelineRun { values: [], labels: r.labels, probs: r.probs, tree_votes: votes, tree_values: [] };
  }
  if (st is TreeRegressorWireState) {
    if (operation == Operation.PredictProba) {
      throw InferenceFailure { stage: "input_validation", message: "predict-proba requires a classifier estimator" };
    }
    let r = ObservedTreeRegression(x, TracePrivate<TreeRegressorState> { value: TreeRegressorState { n_features: e.n_features_in, nodes: st.nodes } }, full, $trace = opts);
    return PipelineRun { values: r.values, labels: EmptyClassList(), probs: [] , tree_votes: [], tree_values: [] };
  }
  if (st is ForestRegressorWireState) {
    if (operation == Operation.PredictProba) {
      throw InferenceFailure { stage: "input_validation", message: "predict-proba requires a classifier estimator" };
    }
    let capture = full || collect_tree_disagreement;
    let r = ObservedForestRegression(x, TracePrivate<ForestRegressorState> { value: ForestRegressorState { n_features: e.n_features_in, trees: st.trees } }, capture, $trace = opts);
    let leaf_values: float[][] = [];
    if (collect_tree_disagreement) { leaf_values = r.leaf_values; }
    return PipelineRun { values: r.values, labels: EmptyClassList(), probs: [], tree_votes: [], tree_values: leaf_values };
  }
  if (st is GBRegressorWireState) {
    if (operation == Operation.PredictProba) {
      throw InferenceFailure { stage: "input_validation", message: "predict-proba requires a classifier estimator" };
    }
    let r = ObservedGradientBoostingRegression(x, TracePrivate<GBRegressorState> { value: GBRegressorState { n_features: e.n_features_in, init: st.init, learning_rate: st.learning_rate, stages: st.stages } }, full, $trace = opts);
    return PipelineRun { values: r.values, labels: EmptyClassList(), probs: [] , tree_votes: [], tree_values: [] };
  }
  if (st is GBClassifierWireState) {
    let r = ObservedGradientBoostingClassification(x, TracePrivate<GBClassifierState> { value: GBClassifierState { n_features: e.n_features_in, init: st.init, learning_rate: st.learning_rate, classes: st.classes, stages: st.stages } }, full, $trace = opts);
    return PipelineRun { values: [], labels: r.labels, probs: r.probs , tree_votes: [], tree_values: [] };
  }
  if (st is HistGBRegressorWireState) {
    if (operation == Operation.PredictProba) {
      throw InferenceFailure { stage: "input_validation", message: "predict-proba requires a classifier estimator" };
    }
    let r = ObservedHistGradientBoostingRegression(x, TracePrivate<HistGBRegressorState> { value: HistGBRegressorState { n_features: e.n_features_in, baseline: st.baseline, stages: st.stages } }, full, $trace = opts);
    return PipelineRun { values: r.values, labels: EmptyClassList(), probs: [] , tree_votes: [], tree_values: [] };
  }
  if (st is HistGBClassifierWireState) {
    let r = ObservedHistGradientBoostingClassification(x, TracePrivate<HistGBClassifierState> { value: HistGBClassifierState { n_features: e.n_features_in, baseline: st.baseline, classes: st.classes, stages: st.stages } }, full, $trace = opts);
    return PipelineRun { values: [], labels: r.labels, probs: r.probs , tree_votes: [], tree_values: [] };
  }
  throw InferenceFailure { stage: "prediction", message: "artifact: unsupported estimator" };
}


// @contract(btel-v1)
function PipelineModelLoaded(artifact: FittedPipelineArtifact) -> void {}


// Internal: caller owns the validated artifact and resolved policy.

