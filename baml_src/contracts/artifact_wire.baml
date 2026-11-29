// Strict wire-shape checks for the versionless fitted-artifact JSON. The BAML
// JSON decoder silently ignores unknown fields and decodes unions to the
// best-matching variant, so strictness is enforced with the typed wire mirrors
// in contracts/wire_types.baml: the document is decoded ONCE into those mirrors
// (a single typed parse — never a generic json parse or per-node
// stringify/decode round trip, which dominated the cold load of large forests)
// and walked in place to verify exact field sets and kind/state agreement.

function HasKey(keys: string[], key: string) -> bool {
  for (let k in keys) {
    if (k == key) { return true; }
  }
  false
}

function SetEqual(a: string[], b: string[]) -> bool {
  if (a.length() != b.length()) { return false; }
  for (let k in a) {
    if (!HasKey(b, k)) { return false; }
  }
  true
}

function StepStateKeys(kind: string) -> string[] {
  if (kind == "simple_imputer") { return ["strategy", "value_kind", "statistics", "fill_strings"]; }
  if (kind == "standard_scaler") { return ["means", "scales"]; }
  if (kind == "one_hot_encoder") { return ["columns", "handle_unknown", "drop"]; }
  ["branches", "remainder", "remainder_columns"]
}

function EstimatorStateKeys(kind: string) -> string[] {
  if (kind == "linear") { return ["weights", "intercepts"]; }
  if (kind == "logistic_binary" || kind == "logistic_multinomial") { return ["weights", "intercepts", "classes"]; }
  if (kind == "decision_tree_classifier") { return ["classes", "nodes"]; }
  ["classes", "trees"]
}

function StepStateWhat(kind: string) -> string {
  if (kind == "simple_imputer") { return "imputer state"; }
  if (kind == "standard_scaler") { return "scaler state"; }
  if (kind == "one_hot_encoder") { return "one-hot state"; }
  "column transformer state"
}

function EstimatorStateWhat(kind: string) -> string {
  if (kind == "linear") { return "linear state"; }
  if (kind == "logistic_binary" || kind == "logistic_multinomial") { return "logistic state"; }
  if (kind == "decision_tree_classifier") { return "tree state"; }
  "forest state"
}


// Effective key set of a state object: declared fields that are present
// (non-null) plus any undeclared key captured by flatten.

function AtomicStatePresent(st: WireAtomicState) -> string[] {
  let present: string[] = [];
  if (st.strategy != null) { present.push("strategy"); }
  if (st.value_kind != null) { present.push("value_kind"); }
  if (st.statistics != null) { present.push("statistics"); }
  if (st.fill_strings != null) { present.push("fill_strings"); }
  if (st.means != null) { present.push("means"); }
  if (st.scales != null) { present.push("scales"); }
  if (st.columns != null) { present.push("columns"); }
  if (st.handle_unknown != null) { present.push("handle_unknown"); }
  if (st.drop != null) { present.push("drop"); }
  for (let k in st.extra.keys()) { present.push(k); }
  present
}

function StepStatePresent(st: WireStepState) -> string[] {
  let present = AtomicStatePresent(WireAtomicState {
    strategy: st.strategy,
    value_kind: st.value_kind,
    statistics: st.statistics,
    fill_strings: st.fill_strings,
    means: st.means,
    scales: st.scales,
    columns: st.columns,
    handle_unknown: st.handle_unknown,
    drop: st.drop,
    extra: st.extra,
  });
  if (st.branches != null) { present.push("branches"); }
  if (st.remainder != null) { present.push("remainder"); }
  if (st.remainder_columns != null) { present.push("remainder_columns"); }
  present
}

function EstimatorStatePresent(st: WireEstimatorState) -> string[] {
  let present: string[] = [];
  if (st.weights != null) { present.push("weights"); }
  if (st.intercepts != null) { present.push("intercepts"); }
  if (st.classes != null) { present.push("classes"); }
  if (st.nodes != null) { present.push("nodes"); }
  if (st.trees != null) { present.push("trees"); }
  for (let k in st.extra.keys()) { present.push(k); }
  present
}


// Exact key-set check for one state level: kind/state mismatch when the set
// is another operator's, unexpected field for keys outside the declared set,
// missing field for absent required keys ("drop" is nullable).

function StateKeysError(kind: string, present: string[], expected: string[], what: string, mismatch: string, otherKinds: string[], otherKeys: (string) -> string[]) -> string {
  // Kinds sharing the same field set (logistic_binary / logistic_multinomial)
  // are distinguished semantically, not by keys: only flag a mismatch when the
  // payload's key set is a different operator's exact set.
  if (!SetEqual(present, expected)) {
    for (let other in otherKinds) {
      let other_set = otherKeys(other);
      if (!SetEqual(other_set, expected) && SetEqual(present, other_set)) { return mismatch; }
    }
    for (let k in present) {
      if (!HasKey(expected, k)) { return "artifact: unexpected field '" + k + "' in " + what; }
    }
    for (let k in expected) {
      if (!HasKey(present, k) && !(kind == "one_hot_encoder" && k == "drop")) { return "artifact: missing field '" + k + "' in " + what; }
    }
  }
  ""
}


function TreeNodesWireError(nodes: WireNode[]) -> string {
  for (let i = 0; i < nodes.length(); i += 1) {
    let keys = nodes[i].extra.keys();
    if (keys.length() > 0) { return "artifact: unexpected field '" + keys[0] + "' in tree node"; }
  }
  ""
}


function StepStateWireError(kind: string, st: WireStepState) -> string {
  let err = StateKeysError(kind, StepStatePresent(st), StepStateKeys(kind), StepStateWhat(kind), "artifact: step kind/state mismatch",
    ["simple_imputer", "standard_scaler", "one_hot_encoder", "column_transformer"], StepStateKeys);
  if (err != "") { return err; }
  let cols = st.columns;
  if (kind == "one_hot_encoder" && cols != null) {
    for (let i = 0; i < cols.length(); i += 1) {
      let keys = cols[i].extra.keys();
      if (keys.length() > 0) { return "artifact: unexpected field '" + keys[0] + "' in one-hot column"; }
    }
  }
  let branches = st.branches;
  if (kind == "column_transformer" && branches != null) {
    for (let b = 0; b < branches.length(); b += 1) {
      let branch = branches[b];
      let keys = branch.extra.keys();
      if (keys.length() > 0) { return "artifact: unexpected field '" + keys[0] + "' in branch"; }
      for (let s = 0; s < branch.steps.length(); s += 1) {
        let err2 = AtomicStepWireError(branch.steps[s]);
        if (err2 != "") { return err2; }
      }
    }
  }
  ""
}


function AtomicStepWireError(s: WireAtomicStep) -> string {
  let keys = s.extra.keys();
  if (keys.length() > 0) { return "artifact: unexpected field '" + keys[0] + "' in step"; }
  let kind = s.kind;
  if (kind == "column_transformer") { return "artifact: nested column transformer"; }
  if (kind != "simple_imputer" && kind != "standard_scaler" && kind != "one_hot_encoder") {
    return "artifact: unsupported pipeline step kind";
  }
  let err = StateKeysError(kind, AtomicStatePresent(s.state), StepStateKeys(kind), StepStateWhat(kind), "artifact: step kind/state mismatch",
    ["simple_imputer", "standard_scaler", "one_hot_encoder"], StepStateKeys);
  if (err != "") { return err; }
  let cols = s.state.columns;
  if (kind == "one_hot_encoder" && cols != null) {
    for (let i = 0; i < cols.length(); i += 1) {
      let keys2 = cols[i].extra.keys();
      if (keys2.length() > 0) { return "artifact: unexpected field '" + keys2[0] + "' in one-hot column"; }
    }
  }
  ""
}


function StepWireError(s: WireStep, in_branch: bool) -> string {
  let keys = s.extra.keys();
  if (keys.length() > 0) { return "artifact: unexpected field '" + keys[0] + "' in step"; }
  let kind = s.kind;
  if (in_branch && kind == "column_transformer") { return "artifact: nested column transformer"; }
  if (kind != "simple_imputer" && kind != "standard_scaler" && kind != "one_hot_encoder" && kind != "column_transformer") {
    return "artifact: unsupported pipeline step kind";
  }
  StepStateWireError(kind, s.state)
}


function EstimatorWireError(e: WireEstimator) -> string {
  let keys = e.extra.keys();
  if (keys.length() > 0) { return "artifact: unexpected field '" + keys[0] + "' in estimator"; }
  let kind = e.kind;
  if (kind != "linear" && kind != "logistic_binary" && kind != "logistic_multinomial"
      && kind != "decision_tree_classifier" && kind != "random_forest_classifier") {
    return "artifact: unsupported estimator";
  }
  let err = StateKeysError(kind, EstimatorStatePresent(e.state), EstimatorStateKeys(kind), EstimatorStateWhat(kind), "artifact: estimator kind/state mismatch",
    ["linear", "logistic_binary", "logistic_multinomial", "decision_tree_classifier", "random_forest_classifier"], EstimatorStateKeys);
  if (err != "") { return err; }
  let nodes = e.state.nodes;
  if (kind == "decision_tree_classifier" && nodes != null) {
    return TreeNodesWireError(nodes);
  }
  let trees = e.state.trees;
  if (kind == "random_forest_classifier" && trees != null) {
    for (let t = 0; t < trees.length(); t += 1) {
      let keys2 = trees[t].extra.keys();
      if (keys2.length() > 0) { return "artifact: unexpected field '" + keys2[0] + "' in forest tree"; }
      let err2 = TreeNodesWireError(trees[t].nodes);
      if (err2 != "") { return err2; }
    }
  }
  ""
}


// Full strict wire walk of one artifact JSON document (single typed parse of
// the WireArtifact mirrors; "" when the wire shape is exact).

function ArtifactWireError(raw: string) -> string {
  let w = baml.json.decode<WireArtifact>(raw) catch_all (e) { _ => null };
  if (w == null) { return "artifact: malformed artifact JSON"; }
  let keys = w.extra.keys();
  if (keys.length() > 0) { return "artifact: unexpected field '" + keys[0] + "' in artifact"; }
  for (let i = 0; i < w.steps.length(); i += 1) {
    let err = StepWireError(w.steps[i], false);
    if (err != "") { return err; }
  }
  EstimatorWireError(w.estimator)
}
