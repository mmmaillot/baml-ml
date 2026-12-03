// Declarative negative conformance suite. Every mutation cataloged in
// artifacts/conformance/invalid_mutations.json must be rejected by the static
// validator with the cataloged message AND at load/prepare time. Non-finite
// floats have no JSON form (the decoder rejects NaN and out-of-range numbers),
// so those mutations are applied in memory at the bottom of this file.

class ConformanceBase {
  id string
  file string
}

class ConformanceMutation {
  id string
  file string
  expect_error_contains string
}

class ConformanceCatalog {
  schema int
  bases ConformanceBase[]
  mutations ConformanceMutation[]
}

function LoadConformanceCatalog() -> ConformanceCatalog {
  baml.json.decode<ConformanceCatalog>(baml.fs.read("artifacts/conformance/invalid_mutations.json"))
}

function ConformancePath(file: string) -> string {
  "artifacts/conformance/" + file
}

function Contains(haystack: string, needle: string) -> bool {
  haystack.split(needle).length() > 1
}

// Every catalog entry goes through the single canonical wire+semantic check
// and the loader.

function ValidateArtifact(raw: string) -> string {
  ArtifactLoadError(raw)
}

function LoadCanonical(raw: string) -> string {
  PreparePipelineArtifact(raw);
  "loaded"
}

// "loaded" on success, otherwise the InvalidArgument message. Any other
// exception type does not match the catch arm and fails the test outright.

function LoadMessage(raw: string) -> string {
  LoadCanonical(raw) catch (e) {
    let a: baml.errors.InvalidArgument => a.message,
  }
}

test "conformance_bases_validate_clean_and_load" {
  let catalog = LoadConformanceCatalog();
  assert.equal(catalog.schema, 1)
  assert.is_true(catalog.bases.length() >= 2)
  let failures: string[] = [];
  for (let b in catalog.bases) {
    let raw = baml.fs.read(ConformancePath(b.file));
    let err = ValidateArtifact(raw);
    if (err != "") { failures.push(b.id + " validator: " + err); }
    let load_msg = LoadMessage(raw);
    if (load_msg != "loaded") { failures.push(b.id + " load error: " + load_msg); }
  }
  assert.equal(failures, [])
}

test "conformance_invalid_mutations_rejected_at_validate_and_load" {
  let catalog = LoadConformanceCatalog();
  assert.is_true(catalog.mutations.length() >= 19)
  let failures: string[] = [];
  for (let m in catalog.mutations) {
    let raw = baml.fs.read(ConformancePath(m.file));
    let err = ValidateArtifact(raw);
    if (!Contains(err, m.expect_error_contains)) { failures.push(m.id + " validator: " + err); }
    let load_msg = LoadMessage(raw);
    if (load_msg == "loaded") { failures.push(m.id + " loaded despite invalid mutation"); }
    else if (!Contains(load_msg, m.expect_error_contains)) { failures.push(m.id + " load error: " + load_msg); }
  }
  assert.equal(failures, [])
}

test "conformance_non_finite_parameters_rejected_in_memory" {
  // JSON has no non-finite float form, so these mutations are applied to
  // decoded artifacts directly; IsFinite must reject both NaN and +-inf.
  let v3 = DecodePipelineArtifact(baml.fs.read(ConformancePath("bases/synthetic.json")));
  let ct = v3.steps[0].state;
  if (ct is ColumnTransformerStep) {
    let sc = ct.branches[0].steps[0].state;
    if (sc is ScalerStep) { sc.scales[0] = float.nan(); }
  }
  assert.equal(PipelineArtifactError(v3), "artifact: invalid scaler parameters")
  let v3b = DecodePipelineArtifact(baml.fs.read(ConformancePath("bases/synthetic.json")));
  let est = v3b.estimator.state;
  if (est is LinearState) { est.weights[0][0] = float.inf(); }
  assert.equal(PipelineArtifactError(v3b), "artifact: non-finite weight")
  let iris = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/iris.json"));
  let ei = iris.estimator.state;
  if (ei is LogisticState) { ei.weights[0][0] = float.nan(); }
  assert.equal(PipelineArtifactError(iris), "artifact: non-finite weight")
  let iris2 = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/iris.json"));
  let imp2 = iris2.steps[0].state;
  if (imp2 is SimpleImputerStep) { imp2.statistics[0] = float.inf(); }
  assert.equal(PipelineArtifactError(iris2), "artifact: non-finite imputer statistic")
}

test "conformance_ordinal_non_finite_and_unknown_value_rejected_in_memory" {
  // JSON has no non-finite float form, so these ordinal mutations are applied
  // to the decoded fixture directly.
  let a = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/v3/v3-ordinal-logreg.json"));
  assert.equal(PipelineArtifactError(a), "");
  let enc = a.steps[0].state;
  if (enc is OrdinalEncoderStep) { enc.encoded_missing_value = float.inf(); }
  assert.equal(PipelineArtifactError(a), "artifact: non-finite ordinal encoded_missing_value")
  let b = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/v3/v3-ordinal-logreg.json"));
  let enc2 = b.steps[0].state;
  if (enc2 is OrdinalEncoderStep) { enc2.handle_unknown = "use_encoded_value"; } // unknown_value stays null
  assert.equal(PipelineArtifactError(b), "artifact: invalid ordinal unknown_value")
  let c = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/v3/v3-ordinal-use-encoded.json"));
  let enc3 = c.steps[0].state;
  if (enc3 is OrdinalEncoderStep) { enc3.unknown_value = float.nan(); }
  assert.equal(PipelineArtifactError(c), "artifact: invalid ordinal unknown_value")
}

test "conformance_regression_tree_non_finite_leaf_rejected_in_memory" {
  // JSON has no non-finite float form, so the leaf-value mutation is applied
  // to the decoded fixture directly.
  let a = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/v3/v3-tree-regressor.json"));
  assert.equal(PipelineArtifactError(a), "");
  let st = a.estimator.state;
  if (st is TreeRegressorWireState) {
    for (let i = 0; i < st.nodes.length(); i += 1) {
      if (st.nodes[i].left == -1 && st.nodes[i].right == -1) { st.nodes[i].value = float.inf(); }
    }
  }
  assert.equal(PipelineArtifactError(a), "tree: malformed leaf")
  let b = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/v3/v3-forest-regressor.json"));
  let fs = b.estimator.state;
  if (fs is ForestRegressorWireState) {
    let t0 = fs.trees[0];
    for (let i = 0; i < t0.nodes.length(); i += 1) {
      if (t0.nodes[i].left == -1) { t0.nodes[i].value = float.nan(); }
    }
  }
  assert.is_true(Contains(PipelineArtifactError(b), "forest: tree 0: tree: malformed leaf"))
}

test "conformance_boosting_non_finite_prior_rejected_in_memory" {
  // JSON has no non-finite float form, so the prior mutation is applied to the
  // decoded fixture directly.
  let a = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/v3/v3-gb-multiclass.json"));
  assert.equal(PipelineArtifactError(a), "");
  let st = a.estimator.state;
  if (st is GBClassifierWireState) { st.init[0] = float.inf(); }
  assert.equal(PipelineArtifactError(a), "boosting: non-finite prior")
  let b = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/v3/v3-gb-regressor.json"));
  let bs = b.estimator.state;
  if (bs is GBRegressorWireState) { bs.init[0] = float.nan(); }
  assert.equal(PipelineArtifactError(b), "boosting: invalid dimensions")
}

test "conformance_hist_boosting_non_finite_baseline_rejected_in_memory" {
  // JSON has no non-finite float form, so the baseline mutation is applied to
  // the decoded fixture directly.
  let a = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/v3/v3-histgb-multiclass.json"));
  assert.equal(PipelineArtifactError(a), "");
  let st = a.estimator.state;
  if (st is HistGBClassifierWireState) { st.baseline[0] = float.inf(); }
  assert.equal(PipelineArtifactError(a), "hist boosting: non-finite baseline")
}

test "conformance_kind_state_mismatch_rejected_in_memory" {
  let v3 = DecodePipelineArtifact(baml.fs.read(ConformancePath("bases/synthetic.json")));
  v3.steps[0].kind = "one_hot_encoder"; // payload is a column transformer
  assert.equal(PipelineArtifactError(v3), "artifact: step kind/state mismatch")
  let v3b = DecodePipelineArtifact(baml.fs.read(ConformancePath("bases/synthetic.json")));
  v3b.estimator.kind = "decision_tree_classifier"; // payload is linear
  assert.equal(PipelineArtifactError(v3b), "artifact: estimator kind/state mismatch")
  // The same mutations serialized back to wire JSON are rejected at load.
  assert.is_true(Contains(ArtifactLoadError(baml.json.stringify(v3)), "artifact: step kind/state mismatch"))
  assert.is_true(Contains(ArtifactLoadError(baml.json.stringify(v3b)), "artifact: estimator kind/state mismatch"))
}

test "internal_enums_parse_once_at_wire_boundaries" {
  assert.equal(OperationName(ParseOperation("predict")), "predict")
  assert.equal(OperationName(ParseOperation("predict-proba")), "predict-proba")
  let bad: Operation? = ParseOperation("fit") catch_all (e) { _ => null };
  assert.equal(bad, null)
  assert.is_true(ColumnKindOf("numeric") == ColumnKind.Numeric)
  assert.is_true(ColumnKindOf("categorical") == ColumnKind.Categorical)
  assert.is_true(ColumnKindOf("ordinal") == null)
  assert.equal(NumericColumnKinds(2).length(), 2)
  // Wire JSON keeps plain strings end to end.
  let model = baml.fs.read("artifacts/fixtures/iris.json");
  let input = `{"features":["sepal length (cm)","sepal width (cm)","petal length (cm)","petal width (cm)"],"rows":[[5.1,3.5,1.4,0.2]]}`;
  assert.equal(RunBatch(model, input, "predict-proba", ObservationMode.Timing).operation, "predict-proba")
  assert.equal(RunBatch(model, input, "predict", ObservationMode.Timing).operation, "predict")
}
