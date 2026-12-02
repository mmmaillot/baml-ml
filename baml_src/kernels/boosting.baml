// Gradient boosting batch inference core.
// sklearn 1.8.0 GradientBoosting* semantics: the raw score starts from a
// constant prior and accumulates learning_rate * leaf value of one regression
// tree per stage (K trees per stage for multiclass), sequentially in stage
// order, on binary32-rounded rows. Regression predicts the raw score; binary
// classification applies a stable sigmoid ([0, z] softmax); multiclass a
// stable softmax over the K raw scores.

class GBRegressorState {
  n_features int
  init float[] // exactly one entry: constant prior raw score
  learning_rate float
  stages TreeRegressorState[] // one tree per stage
}


class GBRegressorBatchResult {
  values float[]
  stage_scores float[][] // per-row cumulative raw score after each stage (Full capture only)
}


class GBClassifierState {
  n_features int
  init float[] // length 1 (binary) or K (multiclass)
  learning_rate float
  classes ClassList
  stages TreeRegressorState[][] // per stage, one tree per raw-score slot (1 for binary)
}


class GBClassifierBatchResult {
  labels ClassList
  probs float[][]
  stage_scores float[][][] // per-row per-stage cumulative raw scores (Full capture only)
}


function GBRegressorStateError(g: GBRegressorState) -> string {
  let n = g.n_features;
  if (n <= 0 || g.init.length() != 1 || !IsFinite(g.init[0])
      || !(g.learning_rate > 0.0) || !IsFinite(g.learning_rate) || g.stages.length() == 0) {
    return "boosting: invalid dimensions";
  }
  for (let s = 0; s < g.stages.length(); s += 1) {
    let tree = g.stages[s];
    if (tree.n_features != n) { return "boosting: stage " + s.to_string() + " dimensions differ"; }
    let err = TreeRegressorStateError(tree);
    if (err != "") { return "boosting: stage " + s.to_string() + ": " + err; }
  }
  ""
}


function GBClassifierStateError(g: GBClassifierState) -> string {
  let n = g.n_features;
  let k = ClassListLength(g.classes);
  let binary = k == 2 && g.init.length() == 1;
  let multi = k >= 3 && g.init.length() == k;
  if (n <= 0 || k < 2 || !(binary || multi) || !SortedUniqueClassList(g.classes)) {
    return "boosting: invalid dimensions";
  }
  for (let i = 0; i < g.init.length(); i += 1) {
    if (!IsFinite(g.init[i])) { return "boosting: non-finite prior"; }
  }
  if (!(g.learning_rate > 0.0) || !IsFinite(g.learning_rate) || g.stages.length() == 0) {
    return "boosting: invalid dimensions";
  }
  let w = g.init.length();
  for (let s = 0; s < g.stages.length(); s += 1) {
    if (g.stages[s].length() != w) {
      return "boosting: stage " + s.to_string() + " tree count differs from the prior width";
    }
    for (let j = 0; j < w; j += 1) {
      let tree = g.stages[s][j];
      if (tree.n_features != n) {
        return "boosting: stage " + s.to_string() + " tree " + j.to_string() + " dimensions differ";
      }
      let err = TreeRegressorStateError(tree);
      if (err != "") {
        return "boosting: stage " + s.to_string() + " tree " + j.to_string() + ": " + err;
      }
    }
  }
  ""
}


// Internal: dense finite input rounded to binary32 once per row, shared by
// every stage and tree.

function GBRoundRows(x: float[][], n: int) -> float[][] throws InferenceFailure {
  let d = CheckFiniteMatrix(x);
  if (!d.ok || d.cols != n) {
    throw InferenceFailure { stage: "boosting", message: "boosting: invalid finite input matrix" };
  }
  let rows: float[][] = [];
  for (let i = 0; i < x.length(); i += 1) {
    let row: float[] = [];
    for (let j = 0; j < d.cols; j += 1) {
      let v = TreeRoundFloat32(x[i][j]);
      if (!IsFinite(v)) {
        throw InferenceFailure { stage: "boosting", message: "boosting: float32 input overflow" };
      }
      row.push(v);
    }
    rows.push(row);
  }
  rows
}


// Internal: state validated, rows already rounded to binary32.

function GBRegressorPredictCore(x: float[][], g: GBRegressorState, capture_stages: bool) -> GBRegressorBatchResult throws InferenceFailure {
  let rows = GBRoundRows(x, g.n_features);
  let lr = g.learning_rate;
  let values: float[] = [];
  let stage_scores: float[][] = [];
  for (let i = 0; i < rows.length(); i += 1) {
    let raw = g.init[0];
    let cum: float[] = [];
    for (let s = 0; s < g.stages.length(); s += 1) {
      let tree = g.stages[s];
      let leaf = TreeRegressorTraverse(rows[i], tree.nodes, false).leaf;
      raw = raw + lr * tree.nodes[leaf].value;
      if (capture_stages) { cum.push(raw); }
    }
    if (!IsFinite(raw)) {
      throw InferenceFailure { stage: "boosting", message: "boosting: prediction is not finite" };
    }
    values.push(raw);
    if (capture_stages) { stage_scores.push(cum); }
  }
  GBRegressorBatchResult { values: values, stage_scores: stage_scores }
}


function GBClassifierPredictCore(x: float[][], g: GBClassifierState, capture_stages: bool) -> GBClassifierBatchResult throws InferenceFailure {
  let rows = GBRoundRows(x, g.n_features);
  let lr = g.learning_rate;
  let w = g.init.length();
  let probs: float[][] = [];
  let best: int[] = [];
  let stage_scores: float[][][] = [];
  for (let i = 0; i < rows.length(); i += 1) {
    let raw: float[] = [];
    for (let c = 0; c < w; c += 1) { raw.push(g.init[c]); }
    let cum: float[][] = [];
    for (let s = 0; s < g.stages.length(); s += 1) {
      for (let c = 0; c < w; c += 1) {
        let tree = g.stages[s][c];
        let leaf = TreeRegressorTraverse(rows[i], tree.nodes, false).leaf;
        raw[c] = raw[c] + lr * tree.nodes[leaf].value;
      }
      if (capture_stages) {
        let snap: float[] = [];
        for (let c = 0; c < w; c += 1) { snap.push(raw[c]); }
        cum.push(snap);
      }
    }
    for (let c = 0; c < w; c += 1) {
      if (!IsFinite(raw[c])) {
        throw InferenceFailure { stage: "boosting", message: "boosting: raw score is not finite" };
      }
    }
    if (w == 1) {
      // Binary: stable sigmoid via the [0, z] softmax; label is classes[1] iff raw > 0.
      probs.push(SoftmaxRow([0.0, raw[0]]));
      if (raw[0] > 0.0) { best.push(1); } else { best.push(0); }
    } else {
      probs.push(SoftmaxRow(raw));
      let b = 0;
      for (let c = 1; c < w; c += 1) {
        if (raw[c] > raw[b]) { b = c; }
      }
      best.push(b);
    }
    if (capture_stages) { stage_scores.push(cum); }
  }
  GBClassifierBatchResult { labels: BestLabels(g.classes, best), probs: probs, stage_scores: stage_scores }
}
