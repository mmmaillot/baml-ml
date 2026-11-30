// BAML 0.26 accepts unknown fields when decoding classes. Check exact wire
// keys on a generic JSON tree before decoding the typed artifact.
function JsonMap(value: json) -> map<string, json>? {
  if (value is map<string, json>) { return value; }
  null
}

function JsonArr(value: json) -> json[]? {
  if (value is json[]) { return value; }
  null
}

function JsonStr(value: json) -> string? {
  if (value is string) { return value; }
  null
}

function HasKey(keys: string[], key: string) -> bool {
  for (let k in keys) {
    if (k == key) { return true; }
  }
  false
}


// Exact key set: no unexpected and no missing field.

function ObjectFieldsError(m: map<string, json>, allowed: string[], what: string) -> string {
  let present = m.keys();
  for (let k in present) {
    if (!HasKey(allowed, k)) { return "artifact: unexpected field '" + k + "' in " + what; }
  }
  for (let k in allowed) {
    if (!HasKey(present, k)) { return "artifact: missing field '" + k + "' in " + what; }
  }
  ""
}

function KeysEqual(m: map<string, json>, allowed: string[]) -> bool {
  ObjectFieldsError(m, allowed, "") == ""
}


// When the declared kind does not match the payload's exact field set but the
// set is another known operator's state, report an explicit kind/state
// mismatch instead of a bare field error.

function StepStateKeys(kind: string) -> string[] {
  if (kind == "simple_imputer") { return ["strategy", "value_kind", "statistics", "fill_strings"]; }
  if (kind == "standard_scaler") { return ["means", "scales", "with_mean", "with_std"]; }
  if (kind == "min_max_scaler") { return ["scales", "offsets", "clip", "clip_low", "clip_high"]; }
  if (kind == "robust_scaler") { return ["centers", "scales", "with_centering", "with_scaling"]; }
  if (kind == "max_abs_scaler") { return ["scales"]; }
  if (kind == "column_selector") { return ["indices"]; }
  if (kind == "one_hot_encoder") { return ["columns", "handle_unknown", "drop"]; }
  if (kind == "ordinal_encoder") { return ["columns", "handle_unknown", "unknown_value", "encoded_missing_value"]; }
  ["branches", "remainder", "remainder_columns"]
}

function AnyOtherStepState(m: map<string, json>, kind: string) -> bool {
  for (let other in ["simple_imputer", "standard_scaler", "min_max_scaler", "robust_scaler", "max_abs_scaler", "column_selector", "one_hot_encoder", "ordinal_encoder", "column_transformer"]) {
    if (other != kind && KeysEqual(m, StepStateKeys(other))) { return true; }
  }
  false
}

function EstimatorStateKeys(kind: string) -> string[] {
  if (kind == "linear") { return ["weights", "intercepts"]; }
  if (kind == "logistic_binary" || kind == "logistic_multinomial") { return ["weights", "intercepts", "classes"]; }
  if (kind == "decision_tree_classifier") { return ["classes", "nodes"]; }
  if (kind == "decision_tree_regressor") { return ["nodes"]; }
  if (kind == "random_forest_classifier") { return ["classes", "trees"]; }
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
  for (let other in ["linear", "logistic_binary", "logistic_multinomial", "decision_tree_classifier", "random_forest_classifier", "decision_tree_regressor", "random_forest_regressor"]) {
    if (other != kind && KeysEqual(m, EstimatorStateKeys(other))) { return true; }
  }
  false
}


// Tree nodes carry exactly left/right/feature/threshold plus one leaf payload
// key ("probabilities" for classifiers, "value" for regressors).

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

function CategoryColumnsWireError(cols: json[]?, what: string, fields: string[]) -> string {
  if (cols == null) { return "artifact: " + what + " columns must be an array"; }
  for (let i = 0; i < cols.length(); i += 1) {
    let c = JsonMap(cols[i]);
    if (c == null) { return "artifact: " + what + " column must be an object"; }
    let err = ObjectFieldsError(c, fields, what + " column");
    if (err != "") { return err; }
  }
  ""
}

function StepStateWireError(kind: string, m: map<string, json>?) -> string {
  if (m == null) { return "artifact: step state must be an object"; }
  if (!KeysEqual(m, StepStateKeys(kind))) {
    if (AnyOtherStepState(m, kind)) { return "artifact: step kind/state mismatch"; }
    let what = if (kind == "simple_imputer") { "imputer state" }
      else if (kind == "standard_scaler" || kind == "min_max_scaler" || kind == "robust_scaler" || kind == "max_abs_scaler") { "scaler state" }
      else if (kind == "column_selector") { "column selector state" }
      else if (kind == "one_hot_encoder") { "one-hot state" }
      else if (kind == "ordinal_encoder") { "ordinal state" }
      else { "column transformer state" };
    return ObjectFieldsError(m, StepStateKeys(kind), what);
  }
  if (kind == "one_hot_encoder" || kind == "ordinal_encoder") {
    if (kind == "one_hot_encoder") {
      return CategoryColumnsWireError(JsonArr(m["columns"]), "one-hot", ["kind", "strings", "ints"]);
    }
    return CategoryColumnsWireError(JsonArr(m["columns"]), "ordinal",
                                    ["kind", "strings", "ints", "has_missing_category"]);
  }
  if (kind == "column_transformer") {
    let branches = JsonArr(m["branches"]);
    if (branches == null) { return "artifact: branches must be an array"; }
    for (let b = 0; b < branches.length(); b += 1) {
      let bm = JsonMap(branches[b]);
      if (bm == null) { return "artifact: branch must be an object"; }
      let err = ObjectFieldsError(bm, ["name", "columns", "mode", "steps"], "branch");
      if (err != "") { return err; }
      let steps = JsonArr(bm["steps"]);
      if (steps == null) { return "artifact: branch steps must be an array"; }
      for (let s = 0; s < steps.length(); s += 1) {
        let err2 = StepWireError(JsonMap(steps[s]), true);
        if (err2 != "") { return err2; }
      }
    }
    return "";
  }
  ""
}


function StepWireError(m: map<string, json>?, in_branch: bool) -> string {
  if (m == null) { return "artifact: step must be an object"; }
  let err = ObjectFieldsError(m, ["kind", "n_features_in", "n_features_out", "state"], "step");
  if (err != "") { return err; }
  let kind = JsonStr(m["kind"]);
  if (kind == null) { return "artifact: step kind must be a string"; }
  if (in_branch && kind == "column_transformer") { return "artifact: nested column transformer"; }
  if (kind != "simple_imputer" && kind != "standard_scaler" && kind != "min_max_scaler" && kind != "robust_scaler"
      && kind != "max_abs_scaler" && kind != "column_selector" && kind != "one_hot_encoder" && kind != "ordinal_encoder"
      && kind != "column_transformer") {
    return "artifact: unsupported pipeline step kind";
  }
  StepStateWireError(kind, JsonMap(m["state"]))
}


function EstimatorWireError(m: map<string, json>?) -> string {
  if (m == null) { return "artifact: estimator must be an object"; }
  let err = ObjectFieldsError(m, ["kind", "n_features_in", "state"], "estimator");
  if (err != "") { return err; }
  let kind = JsonStr(m["kind"]);
  if (kind == null) { return "artifact: estimator kind must be a string"; }
  if (kind != "linear" && kind != "logistic_binary" && kind != "logistic_multinomial"
      && kind != "decision_tree_classifier" && kind != "random_forest_classifier"
      && kind != "decision_tree_regressor" && kind != "random_forest_regressor") {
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
      else { "forest state" };
    return ObjectFieldsError(st, EstimatorStateKeys(kind), what);
  }
  if (kind == "logistic_binary" || kind == "logistic_multinomial" || kind == "decision_tree_classifier" || kind == "random_forest_classifier") {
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
  ""
}


// Full strict wire walk of one artifact JSON document.

function ArtifactWireError(raw: string) -> string {
  let m = baml.json.decode<map<string, json>>(raw) catch_all (e) { _ => null };
  if (m == null) { return "artifact: artifact must be a JSON object"; }
  let err = ObjectFieldsError(m, ["source", "source_version", "model_id", "features", "input_kinds", "steps", "estimator"], "artifact");
  if (err != "") { return err; }
  if (JsonArr(m["features"]) == null) { return "artifact: features must be an array"; }
  if (JsonArr(m["input_kinds"]) == null) { return "artifact: input_kinds must be an array"; }
  let steps = JsonArr(m["steps"]);
  if (steps == null) { return "artifact: steps must be an array"; }
  for (let i = 0; i < steps.length(); i += 1) {
    let err2 = StepWireError(JsonMap(steps[i]), false);
    if (err2 != "") { return err2; }
  }
  EstimatorWireError(JsonMap(m["estimator"]))
}
