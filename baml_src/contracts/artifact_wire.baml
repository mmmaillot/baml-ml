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
