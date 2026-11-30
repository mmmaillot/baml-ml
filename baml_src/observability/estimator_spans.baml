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
