// Declarative negative conformance suite. Every mutation cataloged in
// artifacts/conformance/invalid_mutations.json must be rejected by the static
// validator with the cataloged message AND at load/prepare time. Non-finite
// floats have no JSON form (the decoder rejects NaN and out-of-range numbers),
// so those mutations are applied in memory at the bottom of this file.

class ConformanceBase {
  id string
  schema_version int
  file string
}

class ConformanceMutation {
  id string
  schema_version int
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

function ValidateBySchema(schema_version: int, raw: string) -> string {
  if (schema_version != 3) { return "artifact: unsupported pipeline schema version"; }
  PipelineArtifactError(DecodePipelineArtifact(raw))
}

function LoadCanonical(raw: string) -> string {
  PreparePipelineArtifact(raw);
  "loaded"
}

// "loaded" on success, otherwise the InvalidArgument message. Any other
// exception type does not match the catch arm and fails the test outright.

function LoadMessageBySchema(schema_version: int, raw: string) -> string {
  if (schema_version != 3) {
    return "artifact: unsupported pipeline schema version";
  }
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
    let err = ValidateBySchema(b.schema_version, raw);
    if (err != "") { failures.push(b.id + " validator: " + err); }
    let load_msg = LoadMessageBySchema(b.schema_version, raw);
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
    let err = ValidateBySchema(m.schema_version, raw);
    if (!Contains(err, m.expect_error_contains)) { failures.push(m.id + " validator: " + err); }
    let load_msg = LoadMessageBySchema(m.schema_version, raw);
    if (load_msg == "loaded") { failures.push(m.id + " loaded despite invalid mutation"); }
    else if (!Contains(load_msg, m.expect_error_contains)) { failures.push(m.id + " load error: " + load_msg); }
  }
  assert.equal(failures, [])
}

test "conformance_non_finite_parameters_rejected_in_memory" {
  // JSON has no non-finite float form, so these mutations are applied to
  // decoded artifacts directly; IsFinite must reject both NaN and +-inf.
  let v3 = DecodePipelineArtifact(baml.fs.read(ConformancePath("bases/synthetic.json")));
  let ct = v3.steps[0].column_transformer;
  if (ct != null) {
    let sc = ct.branches[0].steps[0].scaler;
    if (sc != null) { sc.scales[0] = float.nan(); }
  }
  assert.equal(PipelineArtifactError(v3), "artifact: invalid scaler parameters")
  let v3b = DecodePipelineArtifact(baml.fs.read(ConformancePath("bases/synthetic.json")));
  v3b.estimator.weights[0][0] = float.inf();
  assert.equal(PipelineArtifactError(v3b), "artifact: non-finite weight")
  let iris = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/iris.json"));
  iris.estimator.weights[0][0] = float.nan();
  assert.equal(PipelineArtifactError(iris), "artifact: non-finite weight")
  let iris2 = DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/iris.json"));
  let sc2 = iris2.steps[0].imputer;
  if (sc2 != null) { sc2.statistics[0] = float.inf(); }
  assert.equal(PipelineArtifactError(iris2), "artifact: non-finite imputer statistic")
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
