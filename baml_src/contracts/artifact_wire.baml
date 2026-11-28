// Strict wire-shape checks for the versionless fitted-artifact JSON. The BAML
// JSON decoder silently ignores unknown fields and decodes unions to the
// best-matching variant, so exact field sets are verified here before the
// typed decode: every object must carry exactly its declared fields, and kind
// tags must be known. Nested column transformers inside a branch are rejected
// here as well as by the AtomicStep type construction.

function JsonMap(raw: string) -> map<string, json>? {
  baml.json.decode<map<string, json>>(raw) catch_all (e) { _ => null }
}

function JsonArr(raw: string) -> json[]? {
  baml.json.decode<json[]>(raw) catch_all (e) { _ => null }
}

function JsonStr(raw: string) -> string? {
  baml.json.decode<string>(raw) catch_all (e) { _ => null }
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
  if (kind == "standard_scaler") { return ["means", "scales"]; }
  if (kind == "one_hot_encoder") { return ["columns", "handle_unknown", "drop"]; }
  ["branches", "remainder", "remainder_columns"]
}

function AnyOtherStepState(m: map<string, json>, kind: string) -> bool {
  for (let other in ["simple_imputer", "standard_scaler", "one_hot_encoder", "column_transformer"]) {
    if (other != kind && KeysEqual(m, StepStateKeys(other))) { return true; }
  }
  false
}

function EstimatorStateKeys(kind: string) -> string[] {
  if (kind == "linear") { return ["weights", "intercepts"]; }
  if (kind == "logistic_binary" || kind == "logistic_multinomial") { return ["weights", "intercepts", "classes"]; }
  if (kind == "decision_tree_classifier") { return ["classes", "nodes"]; }
  ["classes", "trees"]
}

function AnyOtherEstimatorState(m: map<string, json>, kind: string) -> bool {
  for (let other in ["linear", "logistic_binary", "logistic_multinomial", "decision_tree_classifier", "random_forest_classifier"]) {
    if (other != kind && KeysEqual(m, EstimatorStateKeys(other))) { return true; }
  }
  false
}


function TreeNodesWireError(nodes: json[]?) -> string {
  if (nodes == null) { return "artifact: tree nodes must be an array"; }
  for (let i = 0; i < nodes.length(); i += 1) {
    let n = JsonMap(baml.json.stringify(nodes[i]));
    if (n == null) { return "artifact: tree node must be an object"; }
    let err = ObjectFieldsError(n, ["left", "right", "feature", "threshold", "probabilities"], "tree node");
    if (err != "") { return err; }
  }
  ""
}


function StepStateWireError(kind: string, m: map<string, json>?) -> string {
  if (m == null) { return "artifact: step state must be an object"; }
  if (!KeysEqual(m, StepStateKeys(kind))) {
    if (AnyOtherStepState(m, kind)) { return "artifact: step kind/state mismatch"; }
    let what = if (kind == "simple_imputer") { "imputer state" }
      else if (kind == "standard_scaler") { "scaler state" }
      else if (kind == "one_hot_encoder") { "one-hot state" }
      else { "column transformer state" };
    return ObjectFieldsError(m, StepStateKeys(kind), what);
  }
  if (kind == "one_hot_encoder") {
    let cols = JsonArr(baml.json.stringify(m["columns"]));
    if (cols == null) { return "artifact: one-hot columns must be an array"; }
    for (let i = 0; i < cols.length(); i += 1) {
      let c = JsonMap(baml.json.stringify(cols[i]));
      if (c == null) { return "artifact: one-hot column must be an object"; }
      let err = ObjectFieldsError(c, ["kind", "strings", "ints"], "one-hot column");
      if (err != "") { return err; }
    }
    return "";
  }
  if (kind == "column_transformer") {
    let branches = JsonArr(baml.json.stringify(m["branches"]));
    if (branches == null) { return "artifact: branches must be an array"; }
    for (let b = 0; b < branches.length(); b += 1) {
      let bm = JsonMap(baml.json.stringify(branches[b]));
      if (bm == null) { return "artifact: branch must be an object"; }
      let err = ObjectFieldsError(bm, ["name", "columns", "mode", "steps"], "branch");
      if (err != "") { return err; }
      let steps = JsonArr(baml.json.stringify(bm["steps"]));
      if (steps == null) { return "artifact: branch steps must be an array"; }
      for (let s = 0; s < steps.length(); s += 1) {
        let err2 = StepWireError(JsonMap(baml.json.stringify(steps[s])), true);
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
  let kind = JsonStr(baml.json.stringify(m["kind"]));
  if (kind == null) { return "artifact: step kind must be a string"; }
  if (in_branch && kind == "column_transformer") { return "artifact: nested column transformer"; }
  if (kind != "simple_imputer" && kind != "standard_scaler" && kind != "one_hot_encoder" && kind != "column_transformer") {
    return "artifact: unsupported pipeline step kind";
  }
  StepStateWireError(kind, JsonMap(baml.json.stringify(m["state"])))
}


function EstimatorWireError(m: map<string, json>?) -> string {
  if (m == null) { return "artifact: estimator must be an object"; }
  let err = ObjectFieldsError(m, ["kind", "n_features_in", "state"], "estimator");
  if (err != "") { return err; }
  let kind = JsonStr(baml.json.stringify(m["kind"]));
  if (kind == null) { return "artifact: estimator kind must be a string"; }
  if (kind != "linear" && kind != "logistic_binary" && kind != "logistic_multinomial"
      && kind != "decision_tree_classifier" && kind != "random_forest_classifier") {
    return "artifact: unsupported estimator";
  }
  let st = JsonMap(baml.json.stringify(m["state"]));
  if (st == null) { return "artifact: estimator state must be an object"; }
  if (!KeysEqual(st, EstimatorStateKeys(kind))) {
    if (AnyOtherEstimatorState(st, kind)) { return "artifact: estimator kind/state mismatch"; }
    let what = if (kind == "linear") { "linear state" }
      else if (kind == "logistic_binary" || kind == "logistic_multinomial") { "logistic state" }
      else if (kind == "decision_tree_classifier") { "tree state" }
      else { "forest state" };
    return ObjectFieldsError(st, EstimatorStateKeys(kind), what);
  }
  if (kind == "decision_tree_classifier") {
    return TreeNodesWireError(JsonArr(baml.json.stringify(st["nodes"])));
  }
  if (kind == "random_forest_classifier") {
    let trees = JsonArr(baml.json.stringify(st["trees"]));
    if (trees == null) { return "artifact: forest trees must be an array"; }
    for (let t = 0; t < trees.length(); t += 1) {
      let tm = JsonMap(baml.json.stringify(trees[t]));
      if (tm == null) { return "artifact: forest tree must be an object"; }
      let err = ObjectFieldsError(tm, ["n_features", "classes", "nodes"], "forest tree");
      if (err != "") { return err; }
      let err2 = TreeNodesWireError(JsonArr(baml.json.stringify(tm["nodes"])));
      if (err2 != "") { return err2; }
    }
    return "";
  }
  ""
}


// Full strict wire walk of one artifact JSON document.

function ArtifactWireError(raw: string) -> string {
  let m = JsonMap(raw);
  if (m == null) { return "artifact: artifact must be a JSON object"; }
  let err = ObjectFieldsError(m, ["source", "source_version", "model_id", "features", "input_kinds", "steps", "estimator"], "artifact");
  if (err != "") { return err; }
  if (JsonArr(baml.json.stringify(m["features"])) == null) { return "artifact: features must be an array"; }
  if (JsonArr(baml.json.stringify(m["input_kinds"])) == null) { return "artifact: input_kinds must be an array"; }
  let steps = JsonArr(baml.json.stringify(m["steps"]));
  if (steps == null) { return "artifact: steps must be an array"; }
  for (let i = 0; i < steps.length(); i += 1) {
    let err2 = StepWireError(JsonMap(baml.json.stringify(steps[i])), false);
    if (err2 != "") { return err2; }
  }
  EstimatorWireError(JsonMap(baml.json.stringify(m["estimator"])))
}
