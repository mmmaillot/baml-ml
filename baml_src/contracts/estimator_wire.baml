// Strict wire field-set validation for the terminal estimator (no tracing):
// kind allowlist, state key sets per kind, class arrays, tree node payloads
// and boosting stages. Called by contracts/artifact_wire.baml.
// Shared JSON helpers stay in contracts/artifact_wire.baml.

function EstimatorStateKeys(kind: string) -> string[] {
  if (kind == "linear") { return ["weights", "intercepts"]; }
  if (kind == "logistic_binary" || kind == "logistic_multinomial") { return ["weights", "intercepts", "classes"]; }
  if (kind == "decision_tree_classifier") { return ["classes", "nodes"]; }
  if (kind == "decision_tree_regressor") { return ["nodes"]; }
  if (kind == "random_forest_classifier") { return ["classes", "trees"]; }
  if (kind == "gradient_boosting_regressor") { return ["init", "learning_rate", "stages"]; }
  if (kind == "gradient_boosting_classifier") { return ["init", "learning_rate", "classes", "stages"]; }
  if (kind == "hist_gradient_boosting_regressor") { return ["baseline", "stages"]; }
  if (kind == "hist_gradient_boosting_classifier") { return ["baseline", "classes", "stages"]; }
  ["trees"]
}

// Class label arrays are homogeneous and non-empty: all int or all string.
// Mixed or non-integer numeric arrays get an explicit message before the
// typed decode rejects them.

function JsonClassesWireError(v: json?) -> string {
  let arr = JsonArr(v);
  if (arr == null) { return "artifact: classes must be an array"; }
  if (arr.length() == 0) { return "artifact: empty classes"; }
  let all_int = true;
  let all_str = true;
  let all_num = true;
  for (let i = 0; i < arr.length(); i += 1) {
    if (!(arr[i] is int)) { all_int = false; }
    if (!(arr[i] is string)) { all_str = false; }
    if (!(arr[i] is int) && !(arr[i] is float)) { all_num = false; }
  }
  if (all_int || all_str) { return ""; }
  if (all_num) { return "artifact: non-integer class labels"; }
  "artifact: mixed-type class labels"
}

function AnyOtherEstimatorState(m: map<string, json>, kind: string) -> bool {
  for (let other in ["linear", "logistic_binary", "logistic_multinomial", "decision_tree_classifier", "random_forest_classifier", "decision_tree_regressor", "random_forest_regressor", "gradient_boosting_regressor", "gradient_boosting_classifier", "hist_gradient_boosting_regressor", "hist_gradient_boosting_classifier"]) {
    if (other != kind && KeysEqual(m, EstimatorStateKeys(other))) { return true; }
  }
  false
}


// One boosting stage tree: a regression tree object (n_features + nodes with
// scalar leaf "value").

function GBStageTreeWireError(t: json?) -> string {
  let tm = JsonMap(t);
  if (tm == null) { return "artifact: boosting stage tree must be an object"; }
  let err = ObjectFieldsError(tm, ["n_features", "nodes"], "boosting stage tree");
  if (err != "") { return err; }
  TreeNodesWireError(JsonArr(tm["nodes"]), "value")
}


// Boosting stages: a flat array of stage trees (regressor / binary) or an
// array of per-stage tree arrays (multiclass classifier).

function GBStagesWireError(stages: json[]?, nested: bool) -> string {
  if (stages == null) { return "artifact: boosting stages must be an array"; }
  for (let s = 0; s < stages.length(); s += 1) {
    if (nested) {
      let stage = JsonArr(stages[s]);
      if (stage == null) { return "artifact: boosting stage must be an array of trees"; }
      for (let j = 0; j < stage.length(); j += 1) {
        let err = GBStageTreeWireError(stage[j]);
        if (err != "") { return err; }
      }
    } else {
      let err = GBStageTreeWireError(stages[s]);
      if (err != "") { return err; }
    }
  }
  ""
}


// Tree nodes carry exactly left/right/feature/threshold plus one leaf payload
// key ("probabilities" for classifiers, "value" for regressors).

// Hist tree nodes carry exactly left/right/feature/threshold plus
// missing_go_to_left and the scalar leaf value.

function HistNodesWireError(nodes: json[]?) -> string {
  if (nodes == null) { return "artifact: hist tree nodes must be an array"; }
  let keys = ["left", "right", "feature", "threshold", "missing_go_to_left", "value"];
  for (let i = 0; i < nodes.length(); i += 1) {
    let n = JsonMap(nodes[i]);
    if (n == null) { return "artifact: hist tree node must be an object"; }
    if (n.length() != keys.length() || n.get("left") == null || n.get("right") == null
        || n.get("feature") == null || n.get("threshold") == null
        || n.get("missing_go_to_left") == null || n.get("value") == null) {
      let err = ObjectFieldsError(n, keys, "hist tree node");
      if (err != "") { return err; }
    }
  }
  ""
}


function HistStageTreeWireError(t: json?) -> string {
  let tm = JsonMap(t);
  if (tm == null) { return "artifact: hist boosting stage tree must be an object"; }
  let err = ObjectFieldsError(tm, ["n_features", "nodes"], "hist boosting stage tree");
  if (err != "") { return err; }
  HistNodesWireError(JsonArr(tm["nodes"]))
}


function HistStagesWireError(stages: json[]?, nested: bool) -> string {
  if (stages == null) { return "artifact: hist boosting stages must be an array"; }
  for (let s = 0; s < stages.length(); s += 1) {
    if (nested) {
      let stage = JsonArr(stages[s]);
      if (stage == null) { return "artifact: hist boosting stage must be an array of trees"; }
      for (let j = 0; j < stage.length(); j += 1) {
        let err = HistStageTreeWireError(stage[j]);
        if (err != "") { return err; }
      }
    } else {
      let err = HistStageTreeWireError(stages[s]);
      if (err != "") { return err; }
    }
  }
  ""
}


function TreeNodesWireError(nodes: json[]?, leaf_key: string) -> string {
  if (nodes == null) { return "artifact: tree nodes must be an array"; }
  let keys = ["left", "right", "feature", "threshold", leaf_key];
  for (let i = 0; i < nodes.length(); i += 1) {
    let n = JsonMap(nodes[i]);
    if (n == null) { return "artifact: tree node must be an object"; }
    // Common case: the exact count and all five required keys are present.
    // Use the general diagnostic on malformed nodes to name the bad field.
    if (n.length() != 5 || n.get("left") == null || n.get("right") == null
        || n.get("feature") == null || n.get("threshold") == null || n.get(leaf_key) == null) {
      let err = ObjectFieldsError(n, keys, "tree node");
      if (err != "") { return err; }
    }
  }
  ""
}


// Shared wire shape of one fitted category list per column (one-hot and
// ordinal encoders): one-hot columns carry exactly kind/strings/ints, ordinal
// columns additionally carry has_missing_category.


function EstimatorWireError(m: map<string, json>?) -> string {
  if (m == null) { return "artifact: estimator must be an object"; }
  let err = ObjectFieldsError(m, ["kind", "n_features_in", "state"], "estimator");
  if (err != "") { return err; }
  let kind = JsonStr(m["kind"]);
  if (kind == null) { return "artifact: estimator kind must be a string"; }
  if (kind != "linear" && kind != "logistic_binary" && kind != "logistic_multinomial"
      && kind != "decision_tree_classifier" && kind != "random_forest_classifier"
      && kind != "decision_tree_regressor" && kind != "random_forest_regressor"
      && kind != "gradient_boosting_regressor" && kind != "gradient_boosting_classifier"
      && kind != "hist_gradient_boosting_regressor" && kind != "hist_gradient_boosting_classifier") {
    return "artifact: unsupported estimator";
  }
  let st = JsonMap(m["state"]);
  if (st == null) { return "artifact: estimator state must be an object"; }
  if (!KeysEqual(st, EstimatorStateKeys(kind))) {
    if (AnyOtherEstimatorState(st, kind)) { return "artifact: estimator kind/state mismatch"; }
    let what = if (kind == "linear") { "linear state" }
      else if (kind == "logistic_binary" || kind == "logistic_multinomial") { "logistic state" }
      else if (kind == "decision_tree_classifier") { "tree state" }
      else if (kind == "decision_tree_regressor") { "regression tree state" }
      else if (kind == "random_forest_regressor") { "regression forest state" }
      else if (kind == "gradient_boosting_regressor") { "boosting regressor state" }
      else if (kind == "gradient_boosting_classifier") { "boosting classifier state" }
      else if (kind == "hist_gradient_boosting_regressor") { "hist boosting regressor state" }
      else if (kind == "hist_gradient_boosting_classifier") { "hist boosting classifier state" }
      else { "forest state" };
    return ObjectFieldsError(st, EstimatorStateKeys(kind), what);
  }
  if (kind == "logistic_binary" || kind == "logistic_multinomial" || kind == "decision_tree_classifier" || kind == "random_forest_classifier" || kind == "gradient_boosting_classifier" || kind == "hist_gradient_boosting_classifier") {
    let err = JsonClassesWireError(st["classes"]);
    if (err != "") { return err; }
  }
  if (kind == "decision_tree_classifier") {
    return TreeNodesWireError(JsonArr(st["nodes"]), "probabilities");
  }
  if (kind == "decision_tree_regressor") {
    return TreeNodesWireError(JsonArr(st["nodes"]), "value");
  }
  if (kind == "random_forest_classifier") {
    let trees = JsonArr(st["trees"]);
    if (trees == null) { return "artifact: forest trees must be an array"; }
    for (let t = 0; t < trees.length(); t += 1) {
      let tm = JsonMap(trees[t]);
      if (tm == null) { return "artifact: forest tree must be an object"; }
      let err = ObjectFieldsError(tm, ["n_features", "classes", "nodes"], "forest tree");
      if (err != "") { return err; }
      let errc = JsonClassesWireError(tm["classes"]);
      if (errc != "") { return errc; }
      let err2 = TreeNodesWireError(JsonArr(tm["nodes"]), "probabilities");
      if (err2 != "") { return err2; }
    }
    return "";
  }
  if (kind == "random_forest_regressor") {
    let trees = JsonArr(st["trees"]);
    if (trees == null) { return "artifact: forest trees must be an array"; }
    for (let t = 0; t < trees.length(); t += 1) {
      let tm = JsonMap(trees[t]);
      if (tm == null) { return "artifact: forest tree must be an object"; }
      let err = ObjectFieldsError(tm, ["n_features", "nodes"], "forest tree");
      if (err != "") { return err; }
      let err2 = TreeNodesWireError(JsonArr(tm["nodes"]), "value");
      if (err2 != "") { return err2; }
    }
    return "";
  }
  if (kind == "gradient_boosting_regressor") {
    return GBStagesWireError(JsonArr(st["stages"]), false);
  }
  if (kind == "gradient_boosting_classifier") {
    return GBStagesWireError(JsonArr(st["stages"]), true);
  }
  if (kind == "hist_gradient_boosting_regressor") {
    return HistStagesWireError(JsonArr(st["stages"]), false);
  }
  if (kind == "hist_gradient_boosting_classifier") {
    return HistStagesWireError(JsonArr(st["stages"]), true);
  }
  ""
}


// Full strict wire walk of one artifact JSON document.

