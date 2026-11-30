// Histogram gradient boosting batch inference core.
// sklearn 1.8.0 HistGradientBoosting* TreePredictor semantics: float64
// thresholds (no binary32 cast, unlike CART), exact `<=` branching on finite
// values, and native per-node NaN routing via missing_go_to_left
// (`IsNaN(v) -> missing_go_to_left ? left : right`). +/-inf is rejected at the
// wire for every model, so only NaN needs routing here. The raw score starts
// from the constant baseline_prediction and accumulates the per-stage leaf
// values sequentially in stage order; regression predicts the raw score,
// binary classification applies a stable sigmoid ([0, z] softmax), multiclass
// a stable softmax over the K raw scores.

class HistNode {
  left int // -1 on leaves
  right int // -1 on leaves
  feature int // -2 on leaves
  threshold float // float64 num_threshold on splits
  missing_go_to_left bool
  value float // finite leaf value; unused (0.0) on splits
}


class HistTreeState {
  n_features int
  nodes HistNode[]
}


class HistGBRegressorState {
  n_features int
  baseline float[] // exactly one entry: constant baseline raw score
  stages HistTreeState[] // one tree per stage
}


class HistGBRegressorBatchResult {
  values float[]
  stage_scores float[][] // per-row cumulative raw score after each stage (Full capture only)
}


class HistGBClassifierState {
  n_features int
  baseline float[] // length 1 (binary) or K (multiclass)
  classes ClassList
  stages HistTreeState[][] // per stage, one tree per raw-score slot (1 for binary)
}


class HistGBClassifierBatchResult {
  labels ClassList
  probs float[][]
  stage_scores float[][][] // per-row per-stage cumulative raw scores (Full capture only)
}


function HistTreeStateError(t: HistTreeState) -> string {
  let n = t.nodes.length();
  if (t.n_features <= 0 || n == 0) { return "hist tree: invalid dimensions"; }
  let parents: int[] = [];
  for (let i = 0; i < n; i += 1) { parents.push(0); }
  for (let i = 0; i < n; i += 1) {
    let node = t.nodes[i];
    if (node.left == -1 && node.right == -1) {
      if (node.feature != -2 || node.threshold != -2.0 || !IsFinite(node.value)) { return "hist tree: malformed leaf"; }
    } else {
      if (node.left <= i || node.right <= i || node.left >= n || node.right >= n || node.left == node.right) { return "hist tree: invalid child edge"; }
      if (node.feature < 0 || node.feature >= t.n_features || !IsFinite(node.threshold)) { return "hist tree: malformed split"; }
      parents[node.left] = parents[node.left] + 1;
      parents[node.right] = parents[node.right] + 1;
    }
  }
  for (let i = 1; i < n; i += 1) {
    if (parents[i] != 1) { return "hist tree: shared or unreachable node"; }
  }
  ""
}


function HistGBRegressorStateError(g: HistGBRegressorState) -> string {
  let n = g.n_features;
  if (n <= 0 || g.baseline.length() != 1 || !IsFinite(g.baseline[0]) || g.stages.length() == 0) {
    return "hist boosting: invalid dimensions";
  }
  for (let s = 0; s < g.stages.length(); s += 1) {
    let tree = g.stages[s];
    if (tree.n_features != n) { return "hist boosting: stage " + s.to_string() + " dimensions differ"; }
    let err = HistTreeStateError(tree);
    if (err != "") { return "hist boosting: stage " + s.to_string() + ": " + err; }
  }
  ""
}


function HistGBClassifierStateError(g: HistGBClassifierState) -> string {
  let n = g.n_features;
  let k = ClassListLength(g.classes);
  let binary = k == 2 && g.baseline.length() == 1;
  let multi = k >= 3 && g.baseline.length() == k;
  if (n <= 0 || k < 2 || !(binary || multi) || !SortedUniqueClassList(g.classes)) {
    return "hist boosting: invalid dimensions";
  }
  for (let i = 0; i < g.baseline.length(); i += 1) {
    if (!IsFinite(g.baseline[i])) { return "hist boosting: non-finite baseline"; }
  }
  if (g.stages.length() == 0) { return "hist boosting: invalid dimensions"; }
  let w = g.baseline.length();
  for (let s = 0; s < g.stages.length(); s += 1) {
    if (g.stages[s].length() != w) {
      return "hist boosting: stage " + s.to_string() + " tree count differs from the baseline width";
    }
    for (let j = 0; j < w; j += 1) {
      let tree = g.stages[s][j];
      if (tree.n_features != n) {
        return "hist boosting: stage " + s.to_string() + " tree " + j.to_string() + " dimensions differ";
      }
      let err = HistTreeStateError(tree);
      if (err != "") {
        return "hist boosting: stage " + s.to_string() + " tree " + j.to_string() + ": " + err;
      }
    }
  }
  ""
}


// Internal: NaN is allowed (routed by missing_go_to_left); only infinite
// values are rejected, mirroring the wire contract that already rejects inf.

function CheckHistMatrix(m: float[][]) -> DimsResult {
  let d = CheckMatrix(m);
  let err = d.error;
  if (err == "") {
    for (let i = 0; i < m.length() && err == ""; i += 1) {
      for (let j = 0; j < d.cols && err == ""; j += 1) {
        if (!IsFinite(m[i][j]) && !IsNaN(m[i][j])) {
          err = "matrix contains infinite values";
        }
      }
    }
  }
  if (err == "") {
    DimsResult { ok: true, rows: d.rows, cols: d.cols, error: "" }
  } else {
    DimsResult { ok: false, rows: 0, cols: 0, error: err }
  }
}


// Internal: state validated. No float32 rounding — HistGB compares float64.

function HistTraverse(row: float[], nodes: HistNode[]) -> int {
  let id = 0;
  while (nodes[id].left != -1) {
    let node = nodes[id];
    let v = row[node.feature];
    if (IsNaN(v)) {
      id = if (node.missing_go_to_left) { node.left } else { node.right };
    } else if (v <= node.threshold) {
      id = node.left;
    } else {
      id = node.right;
    }
  }
  id
}


function HistGBRegressorPredictCore(x: float[][], g: HistGBRegressorState, capture_stages: bool) -> HistGBRegressorBatchResult throws InferenceFailure {
  let d = CheckHistMatrix(x);
  if (!d.ok || d.cols != g.n_features) {
    throw InferenceFailure { stage: "hist_boosting", message: "hist boosting: invalid input matrix" };
  }
  let values: float[] = [];
  let stage_scores: float[][] = [];
  for (let i = 0; i < x.length(); i += 1) {
    let raw = g.baseline[0];
    let cum: float[] = [];
    for (let s = 0; s < g.stages.length(); s += 1) {
      let tree = g.stages[s];
      let leaf = HistTraverse(x[i], tree.nodes);
      raw = raw + tree.nodes[leaf].value;
      if (capture_stages) { cum.push(raw); }
    }
    if (!IsFinite(raw)) {
      throw InferenceFailure { stage: "hist_boosting", message: "hist boosting: prediction is not finite" };
    }
    values.push(raw);
    if (capture_stages) { stage_scores.push(cum); }
  }
  HistGBRegressorBatchResult { values: values, stage_scores: stage_scores }
}


function HistGBClassifierPredictCore(x: float[][], g: HistGBClassifierState, capture_stages: bool) -> HistGBClassifierBatchResult throws InferenceFailure {
  let d = CheckHistMatrix(x);
  if (!d.ok || d.cols != g.n_features) {
    throw InferenceFailure { stage: "hist_boosting", message: "hist boosting: invalid input matrix" };
  }
  let w = g.baseline.length();
  let probs: float[][] = [];
  let best: int[] = [];
  let stage_scores: float[][][] = [];
  for (let i = 0; i < x.length(); i += 1) {
    let raw: float[] = [];
    for (let c = 0; c < w; c += 1) { raw.push(g.baseline[c]); }
    let cum: float[][] = [];
    for (let s = 0; s < g.stages.length(); s += 1) {
      for (let c = 0; c < w; c += 1) {
        let tree = g.stages[s][c];
        let leaf = HistTraverse(x[i], tree.nodes);
        raw[c] = raw[c] + tree.nodes[leaf].value;
      }
      if (capture_stages) {
        let snap: float[] = [];
        for (let c = 0; c < w; c += 1) { snap.push(raw[c]); }
        cum.push(snap);
      }
    }
    for (let c = 0; c < w; c += 1) {
      if (!IsFinite(raw[c])) {
        throw InferenceFailure { stage: "hist_boosting", message: "hist boosting: raw score is not finite" };
      }
    }
    if (w == 1) {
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
  HistGBClassifierBatchResult { labels: BestLabels(g.classes, best), probs: probs, stage_scores: stage_scores }
}
