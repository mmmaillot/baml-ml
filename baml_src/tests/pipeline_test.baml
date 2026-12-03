// Schema v3 fixtures were fitted independently with sklearn 1.8.0; the oracle
// holds the sklearn predict / predict_proba reference for each batch input.
class PipelineOracleEntry {
  input TabularBatchInput
  is_classifier bool
  predict_labels ClassList?
  predict_values float[]?
  predict_proba float[][]?
}

function PipelineOracle() -> map<string, PipelineOracleEntry> {
  baml.json.decode<map<string, PipelineOracleEntry>>(baml.fs.read("artifacts/fixtures/v3/oracle.json"))
}

function PipelineFixture(name: string) -> string {
  baml.fs.read("artifacts/fixtures/v3/" + name + ".json")
}

function PipelineNames() -> string[] {
  ["v3-linear-nosteps", "v3-logreg-scaler", "v3-logreg-impute-scale", "v3-tree-impute", "v3-linreg-impute",
   "v3-impute-median-scale-logreg", "v3-impute-most-frequent-tree", "v3-impute-constant-linreg",
   "v3-strimpute-ohe-logreg", "v3-ohe-drop-first", "v3-ohe-if-binary", "v3-ohe-ignore-unseen",
   "v3-ohe-error", "v3-ohe-int-categories",
   "v3-ct-hetero-logreg", "v3-ct-hetero-tree", "v3-ct-passthrough-remainder", "v3-ct-then-scaler-logreg",
   "v3-ct-hetero-forest", "v3-forest-impute-scale", "v3-forest-impute-scale-b",
   "v3-ct-two-scalers", "v3-ct-explicit-passthrough", "v3-ohe-drop-singleton", "v3-ct-chained",
   "v3-minmax-scaler-logreg", "v3-minmax-clip-linreg", "v3-standard-nomean-logreg",
   "v3-standard-nostd-linreg", "v3-robust-scaler-logreg", "v3-robust-nocenter-maxabs-logreg",
   "v3-variance-selector-logreg", "v3-selectkbest-logreg",
   "v3-ct-minmax-selector-logreg", "v3-ct-branch-selector-logreg",
   "v3-ordinal-logreg", "v3-ordinal-use-encoded", "v3-ordinal-int-categories",
   "v3-strimpute-ordinal-logreg", "v3-ordinal-missing-sentinel",
   "v3-ct-ordinal-tree", "v3-ct-ordinal-forest",
   "v3-strlabels-logreg", "v3-strlabels-tree", "v3-strlabels-forest", "v3-strlabels-binary-logreg",
   "v3-tree-regressor", "v3-forest-regressor", "v3-extratrees-regressor",
   "v3-gb-regressor", "v3-gb-binary", "v3-gb-multiclass",
   "v3-histgb-regressor", "v3-histgb-binary", "v3-histgb-multiclass"]
}

function Near(a: float, b: float) -> bool { Abs(a - b) < 1e-9 }

function NearMatrix(a: float[][], b: float[][]) -> bool {
  if (a.length() != b.length()) { return false; }
  for (let i = 0; i < a.length(); i += 1) {
    if (a[i].length() != b[i].length()) { return false; }
    for (let j = 0; j < a[i].length(); j += 1) {
      if (!Near(a[i][j], b[i][j])) { return false; }
    }
  }
  true
}

function PipelineCheckOne(name: string, mode: ObservationMode) -> void {
  let o = PipelineOracle()[name];
  let raw_input = baml.json.stringify(o.input);
  let model = PipelineFixture(name);
  if (o.is_classifier) {
    let labels = RunBatch(model, raw_input, "predict", mode);
    let probs = RunBatch(model, raw_input, "predict-proba", mode);
    let expected_labels = o.predict_labels;
    let expected_probs = o.predict_proba;
    assert.is_true(expected_labels != null && expected_probs != null)
    let got_labels = labels.predictions;
    let got_probs = probs.predictions;
    assert.is_true(got_labels is int[] || got_labels is string[])
    assert.is_true(got_probs is float[][])
    if (expected_labels != null && (got_labels is int[] || got_labels is string[])) {
      assert.equal(got_labels, expected_labels)
    }
    if (expected_probs != null && got_probs is float[][]) {
      assert.is_true(NearMatrix(got_probs, expected_probs))
    }
  } else {
    let values = RunBatch(model, raw_input, "predict", mode);
    let expected = o.predict_values;
    assert.is_true(expected != null)
    let got = values.predictions;
    assert.is_true(got is float[])
    if (expected != null && got is float[]) {
      assert.equal(got.length(), expected.length())
      for (let i = 0; i < got.length(); i += 1) { assert.is_true(Near(got[i], expected[i])) }
    }
  }
}

test "v3_sklearn_parity_all_fixtures_and_modes" {
  for (let name in PipelineNames()) {
    PipelineCheckOne(name, ObservationMode.Timing);
    PipelineCheckOne(name, ObservationMode.Semantic);
    PipelineCheckOne(name, ObservationMode.Full);
  }
}

test "v3_loaded_handle_modes_agree_and_own_state" {
  let a = DecodePipelineArtifact(PipelineFixture("v3-logreg-impute-scale"));
  let o = PipelineOracle()["v3-logreg-impute-scale"];
  let cells = BatchCells(o.input);
  let full = LoadPipelineModel("artifacts/fixtures/v3/v3-logreg-impute-scale.json", observation = ObservationMode.Full);
  let semantic = PreparePipelineModel(baml.json.stringify(a), observation = ObservationMode.Semantic);
  let timing = PreparePipelineModel(baml.json.stringify(a), observation = ObservationMode.Timing);
  let r_full = full.predict_proba(cells, o.input.features);
  let r_sem = semantic.predict_proba(cells, o.input.features);
  let r_time = timing.predict_proba(cells, o.input.features);
  assert.is_true(r_full.ok && r_sem.ok && r_time.ok)
  assert.equal(r_full.probs, r_sem.probs)
  assert.equal(r_full.probs, r_time.probs)
  assert.equal(full.predict(cells, o.input.features).labels, semantic.predict(cells, o.input.features).labels)
  // Mutating the caller artifact after preparation must not change the handle.
  let est = a.estimator.state;
  if (est is LogisticState) { est.weights[0][0] = 1e9; }
  a.features[0] = "mutated";
  let again = semantic.predict_proba(cells, o.input.features);
  assert.equal(again.probs, r_sem.probs)
  assert.equal(semantic.predict(cells, o.input.features).labels, r_full.labels)
  assert.is_true(!semantic.predict_proba(cells, ["wrong"]).ok)
}

test "v3_dense_numeric_entry_matches_cell_entry" {
  let o = PipelineOracle()["v3-logreg-impute-scale"];
  let m = LoadPipelineModel("artifacts/fixtures/v3/v3-logreg-impute-scale.json");
  let cells = BatchCells(o.input);
  let nr = BatchRowsNumeric(o.input, o.input.features.length());
  assert.is_true(nr.ok)
  let dense: ExecutionInput = NumericExecutionInput { rows: nr.value };
  let rc = m.predict_proba(cells, o.input.features);
  let rd = m.predict_proba(dense, o.input.features);
  assert.is_true(rc.ok && rd.ok)
  assert.equal(rd.probs, rc.probs)
  assert.equal(m.predict(dense, o.input.features).labels, m.predict(cells, o.input.features).labels)
  // Dense entry checks dims up front; non-finite values are rejected by the
  // consuming step or the estimator gate (NaN means missing and is imputed).
  let f = o.input.features;
  let inf = NumericExecutionInput { rows: [[float.inf(), 3.0, 1.3, 0.2]] };
  assert.equal(m.predict(inf, f).error, "imputer_transform: input contains infinite values")
  let nan_row = NumericExecutionInput { rows: [[float.nan(), 3.0, 1.3, 0.2]] };
  assert.is_true(m.predict(nan_row, f).ok)
  let ragged = NumericExecutionInput { rows: [[1.0, 2.0, 3.0, 4.0], [1.0]] };
  assert.equal(m.predict(ragged, f).error, "matrix is ragged: rows have different lengths")
  let wrong_cols = NumericExecutionInput { rows: [[1.0, 2.0]] };
  assert.equal(m.predict(wrong_cols, f).error, "feature count differs from artifact")
  let scaler_only = LoadPipelineModel("artifacts/fixtures/v3/v3-logreg-scaler.json");
  let nan_scaler = NumericExecutionInput { rows: [[float.nan(), 3.0, 1.3, 0.2]] };
  assert.equal(scaler_only.predict(nan_scaler, f).error, "matrix contains NaN or infinite values")
  let lin0 = LoadPipelineModel("artifacts/fixtures/v3/v3-linear-nosteps.json");
  let lin0_features = PipelineOracle()["v3-linear-nosteps"].input.features;
  let nan_lin0 = NumericExecutionInput { rows: [[float.nan(), 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]] };
  assert.equal(lin0.predict(nan_lin0, lin0_features).error, "pipeline: missing value reached the estimator without imputation")
  // A string on a numeric artifact is rejected by the dense wire conversion.
  let mixed = baml.json.decode<TabularBatchInput>(`{"features":${baml.json.stringify(f)},"rows":[["x",3.0,1.3,0.2]]}`);
  assert.equal(BatchRowsNumeric(mixed, f.length()).error, "string value in numeric column 0")
}

test "loaded_pipeline_class_metadata_does_not_alias_fitted_state" {
  let input = PipelineOracle()["v3-logreg-impute-scale"].input;
  let cells = BatchCells(input);
  let raw = PipelineFixture("v3-logreg-impute-scale");
  for (let mode in [ObservationMode.Semantic, ObservationMode.Adaptive]) {
    let model = PreparePipelineModel(raw, observation = mode);
    let before = model.predict(cells, input.features);
    assert.is_true(before.ok)
    let cls = model.classes;
    if (cls is int[]) {
      for (let i = 0; i < cls.length(); i += 1) {
        cls[i] = cls[i] + 1000;
      }
    }
    let after = model.predict(cells, input.features);
    assert.is_true(after.ok)
    assert.equal(after.labels, before.labels)
  }
}


function PipelineLoadFails(raw: string) -> bool {
  let m: LoadedPipelineModel? = PreparePipelineModel(raw) catch_all (e) { _ => null };
  m == null
}

test "v3_rejects_malformed_artifacts_at_load" {
  let base = PipelineFixture("v3-logreg-impute-scale");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(base)), "");
  let a = DecodePipelineArtifact(base);
  a.steps[0].kind = "standard_scaler"; // state payload is an imputer
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(base);
  a.steps[0].kind = "mystery";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(base);
  a.steps[1].n_features_in = 3;
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(base);
  a.estimator.n_features_in = 3;
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(base);
  let sc = a.steps[1].state;
  if (sc is ScalerStep) { sc.scales[0] = 0.0; }
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(base);
  let imp = a.steps[0].state;
  if (imp is SimpleImputerStep) { imp.statistics[0] = float.nan(); }
  // NaN has no JSON form; validate the in-memory artifact directly.
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let imp2 = a.steps[0].state;
  if (imp2 is SimpleImputerStep) { imp2.strategy = "knn"; }
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(base);
  a.features[1] = a.features[0];
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(base);
  a.features[1] = "";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(base);
  a.estimator.kind = "random_forest_classifier"; // state payload is logistic
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  // A stray wire field (e.g. a legacy version marker) is rejected strictly.
  let raw = base.split("\n  \"source\"").join("\n  \"schema_version\": 3,\n  \"source\"");
  assert.is_true(PipelineLoadFails(raw));
  a = DecodePipelineArtifact(base);
  a.input_kinds[0] = "categorical";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  assert.is_true(PipelineLoadFails("{"))
}

test "v3_terminal_estimator_input_must_be_numeric" {
  // Dropping the one-hot step would leave categorical columns feeding the
  // terminal estimator; the loader must reject that.
  let base = PipelineFixture("v3-strimpute-ohe-logreg");
  let a = DecodePipelineArtifact(base);
  let first = a.steps[0];
  a.steps = [first];
  a.estimator.n_features_in = 2;
  assert.equal(PipelineArtifactError(a), "artifact: terminal estimator input is not numeric");
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
}

test "v3_one_hot_zero_width_blocks" {
  // drop="first" on a singleton category is a valid zero-width block while
  // the total encoder output keeps at least one column.
  let ok = PipelineFixture("v3-ohe-drop-singleton");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(ok)), "");
  let m: LoadedPipelineModel? = PreparePipelineModel(ok) catch_all (e) { _ => null };
  assert.is_true(m != null);
  // Every block zero-width (all singleton categories) is rejected.
  let a = DecodePipelineArtifact(ok);
  let ohe = a.steps[0].state;
  if (ohe is OneHotEncoderStep) { ohe.columns[0].strings = ["a"]; }
  assert.equal(PipelineArtifactError(a), "artifact: one-hot output has zero width");
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
}

function PipelineHandleError(m: LoadedPipelineModel, raw: string) -> string {
  let input = baml.json.decode<TabularBatchInput>(raw);
  m.predict(BatchCells(input), input.features).error
}

test "v3_input_validation_rejections" {
  let m = LoadPipelineModel("artifacts/fixtures/v3/v3-logreg-impute-scale.json");
  let f = baml.json.stringify(["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]);
  assert.equal(PipelineHandleError(m, `{"features":${f},"rows":[["x",3.0,1.3,0.2]]}`), "string value in numeric column 0")
  assert.equal(PipelineHandleError(m, `{"features":${f},"rows":[[1.0,2.0]]}`), "feature count differs from artifact")
  assert.equal(PipelineHandleError(m, `{"features":${f},"rows":[[1.0,2.0,3.0,4.0],[1.0]]}`), "matrix is ragged: rows have different lengths")
  assert.equal(PipelineHandleError(m, `{"features":${f},"rows":[]}`), "matrix has no rows")
  assert.equal(PipelineHandleError(m, `{"features":["a","b","c","d"],"rows":[[null,3.0,1.3,0.2]]}`), "artifact: feature order mismatch")
  assert.equal(m.predict(NumericCells([[float.inf(),3.0,1.3,0.2]]), ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]).error, "non-finite value in numeric column 0")
  // A missing value without an imputer is rejected by the scaler step...
  let scaler_only = LoadPipelineModel("artifacts/fixtures/v3/v3-logreg-scaler.json");
  assert.equal(PipelineHandleError(scaler_only, `{"features":${f},"rows":[[null,3.0,1.3,0.2]]}`), "matrix contains NaN or infinite values")
  // ...or reaches the estimator directly in a 0-step pipeline and is rejected there.
  let lin0 = LoadPipelineModel("artifacts/fixtures/v3/v3-linear-nosteps.json");
  let lin0_features = baml.json.stringify(PipelineOracle()["v3-linear-nosteps"].input.features);
  assert.equal(PipelineHandleError(lin0, `{"features":${lin0_features},"rows":[[null,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]]}`), "pipeline: missing value reached the estimator without imputation")
  // predict-proba on a linear v3 model is rejected.
  let lin = LoadPipelineModel("artifacts/fixtures/v3/v3-linear-nosteps.json");
  let lin_o = PipelineOracle()["v3-linear-nosteps"];
  assert.equal(lin.predict_proba(BatchCells(lin_o.input), lin_o.input.features).error, "predict-proba requires a classifier estimator")
}

test "v3_adaptive_triggers_and_shadow" {
  let model = PipelineFixture("v3-logreg-impute-scale");
  let f = baml.json.stringify(["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]);
  let input = `{"features":${f},"rows":[[null,3.0,1.3,0.2],[6.1,3.0,4.9,1.8]]}`;
  let out = RunShadow(model, model, input, "predict-proba", DefaultAdaptivePolicy());
  assert.equal(out.summary.total_rows, 2)
  assert.equal(out.summary.triggers.missing_input, 1)
  assert.equal(out.summary.triggered_rows, 1)
  assert.is_true(out.summary.challenger_ok)
  let adaptive = RunBatch(model, input, "predict-proba", ObservationMode.Adaptive);
  let semantic = RunBatch(model, input, "predict-proba", ObservationMode.Semantic);
  assert.equal(adaptive.predictions, semantic.predictions)
  // A scaler-less v3 pipeline never fires extreme_zscore, even for large inputs.
  let tree = PipelineFixture("v3-tree-impute");
  let big = `{"features":${f},"rows":[[1e6,3.0,1.3,0.2]]}`;
  let tree_shadow = RunShadow(tree, tree, big, "predict", DefaultAdaptivePolicy());
  assert.equal(tree_shadow.summary.triggers.extreme_zscore, 0)
  assert.equal(tree_shadow.summary.triggers.missing_input, 0)
  // Cross-family same-task shadow is allowed since #105: classifier champion
  // (logistic) vs classifier challenger (decision tree) with the same features
  // and ordered classes; task mismatch (classifier vs regressor) is rejected.
  let cross = RunShadow(model, PipelineFixture("v3-tree-impute"), input, "predict", DefaultAdaptivePolicy());
  assert.equal(cross.estimator_kind, "logistic_multinomial")
  assert.equal(cross.challenger_estimator_kind, "decision_tree_classifier")
  assert.is_true(cross.summary.challenger_ok)
  let task_mismatch: ShadowOutput? = RunShadow(model, PipelineFixture("v3-linreg-impute"), input, "predict", DefaultAdaptivePolicy()) catch_all (e) { _ => null };
  assert.equal(task_mismatch, null)
  let bad_artifact = DecodePipelineArtifact(PipelineFixture("v3-logreg-impute-scale"));
  bad_artifact.source = "not-sklearn";
  let bad_load: ShadowOutput? = RunShadow(model, baml.json.stringify(bad_artifact), input, "predict-proba", DefaultAdaptivePolicy()) catch_all (e) { _ => null };
  assert.equal(bad_load, null)
  let stray = PipelineFixture("v3-logreg-impute-scale").split("\n  \"source\"").join("\n  \"schema_version\": 3,\n  \"source\"");
  let bad_field: ShadowOutput? = RunShadow(model, stray, input, "predict-proba", DefaultAdaptivePolicy()) catch_all (e) { _ => null };
  assert.equal(bad_field, null)
}

// CI oracle probe: regenerated fixtures are checked against the sklearn oracle
// in a fresh project (see .github/workflows/imported-inference.yml).
function PipelineOracleProbe() -> int {
  let count = 0;
  for (let name in PipelineNames()) {
    PipelineCheckOne(name, ObservationMode.Timing);
    count += 1;
  }
  count
}


test "v3_rejects_malformed_class_arrays" {
  let base = PipelineFixture("v3-strlabels-logreg");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(base)), "");
  // Unsorted / duplicate string classes are rejected semantically.
  let a = DecodePipelineArtifact(base);
  let est = a.estimator.state;
  if (est is LogisticState) { est.classes = ["virginica", "setosa", "versicolor"]; }
  assert.equal(PipelineArtifactError(a), "artifact: invalid multinomial dimensions");
  a = DecodePipelineArtifact(base);
  let est2 = a.estimator.state;
  if (est2 is LogisticState) { est2.classes = ["setosa", "setosa", "virginica"]; }
  assert.equal(PipelineArtifactError(a), "artifact: invalid multinomial dimensions");
  // Mixed-type and non-integer class arrays are rejected at the wire check.
  let mixed = base.split("\"virginica\"").join("0");
  assert.is_true(Contains(ArtifactLoadError(mixed), "artifact: mixed-type class labels"))
  let nonint = base.split("\"setosa\"").join("1.5").split("\"versicolor\"").join("2.5").split("\"virginica\"").join("3.5");
  assert.is_true(Contains(ArtifactLoadError(nonint), "artifact: non-integer class labels"))
  // Empty class array.
  let empty: int[] = [];
  a = DecodePipelineArtifact(base);
  let est3 = a.estimator.state;
  if (est3 is LogisticState) { est3.classes = empty; }
  assert.is_true(PipelineArtifactError(a) != "");
  // Integer-class artifacts are unchanged: sorted unique int classes still load.
  let ib = PipelineFixture("v3-logreg-impute-scale");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(ib)), "");
}

test "v3_regression_kinds_reject_proba_and_expose_empty_classes" {
  for (let name in ["v3-tree-regressor", "v3-forest-regressor", "v3-extratrees-regressor"]) {
    let o = PipelineOracle()[name];
    let m = LoadPipelineModel("artifacts/fixtures/v3/" + name + ".json");
    let cells = BatchCells(o.input);
    let r = m.predict(cells, o.input.features);
    assert.is_true(r.ok)
    assert.is_true(r.values.length() > 0)
    assert.equal(m.predict_proba(cells, o.input.features).error, "predict-proba requires a classifier estimator")
    let cls = m.classes;
    assert.is_true(cls is int[] && cls.length() == 0)
    assert.equal(PipelineArtifactError(DecodePipelineArtifact(PipelineFixture(name))), "")
  }
}

test "v3_regression_tree_forest_malformed_states_rejected" {
  let tree = PipelineFixture("v3-tree-regressor");
  // Kind/state mismatch at load (wire keys and typed payload disagree).
  let a = DecodePipelineArtifact(tree);
  a.estimator.kind = "random_forest_regressor";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(tree);
  a.estimator.kind = "decision_tree_classifier";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  // Wire: regression leaf nodes carry "value", not "probabilities".
  let wrong_leaf = tree.split("\"value\":").join("\"probabilities\":");
  assert.is_true(Contains(ArtifactLoadError(wrong_leaf), "in tree node"));
  // Semantic (in-memory): split feature out of range, invalid child edge,
  // leaf sentinel violated, non-finite leaf value.
  a = DecodePipelineArtifact(tree);
  let st = a.estimator.state;
  if (st is TreeRegressorWireState) { st.nodes[0].feature = 99; }
  assert.equal(PipelineArtifactError(a), "tree: malformed split");
  a = DecodePipelineArtifact(tree);
  let st2 = a.estimator.state;
  if (st2 is TreeRegressorWireState) { st2.nodes[0].left = 0; }
  assert.equal(PipelineArtifactError(a), "tree: invalid child edge");
  a = DecodePipelineArtifact(tree);
  let st3 = a.estimator.state;
  if (st3 is TreeRegressorWireState) {
    for (let i = 0; i < st3.nodes.length(); i += 1) {
      if (st3.nodes[i].left == -1 && st3.nodes[i].right == -1) { st3.nodes[i].value = float.inf(); }
    }
  }
  assert.equal(PipelineArtifactError(a), "tree: malformed leaf");
  a = DecodePipelineArtifact(tree);
  let st4 = a.estimator.state;
  if (st4 is TreeRegressorWireState) {
    for (let i = 0; i < st4.nodes.length(); i += 1) {
      if (st4.nodes[i].left == -1) { st4.nodes[i].feature = 0; }
    }
  }
  assert.equal(PipelineArtifactError(a), "tree: malformed leaf");
  // Forest: per-tree dimension mismatch and kind/state mismatch.
  let forest = PipelineFixture("v3-forest-regressor");
  let f1 = DecodePipelineArtifact(forest);
  let fs1 = f1.estimator.state;
  if (fs1 is ForestRegressorWireState) { fs1.trees[0].n_features = 99; }
  assert.equal(PipelineArtifactError(f1), "forest: tree 0 dimensions differ from the forest");
  let f2 = DecodePipelineArtifact(forest);
  f2.estimator.kind = "decision_tree_regressor";
  assert.is_true(PipelineLoadFails(baml.json.stringify(f2)));
  let forest_wrong = forest.split("\"value\":").join("\"probabilities\":");
  assert.is_true(Contains(ArtifactLoadError(forest_wrong), "in tree node"));
}

test "v3_gradient_boosting_load_predict_and_reject_proba_on_regressor" {
  // Regressor: predict returns values, predict-proba is rejected, no classes.
  let o = PipelineOracle()["v3-gb-regressor"];
  let m = LoadPipelineModel("artifacts/fixtures/v3/v3-gb-regressor.json");
  let cells = BatchCells(o.input);
  let r = m.predict(cells, o.input.features);
  assert.is_true(r.ok)
  assert.is_true(r.values.length() > 0)
  assert.equal(m.predict_proba(cells, o.input.features).error, "predict-proba requires a classifier estimator")
  let cls = m.classes;
  assert.is_true(cls is int[] && cls.length() == 0)
  // Classifiers: predict + predict-proba with classes.
  let ob = PipelineOracle()["v3-gb-binary"];
  let mb = LoadPipelineModel("artifacts/fixtures/v3/v3-gb-binary.json");
  assert.is_true(mb.predict(BatchCells(ob.input), ob.input.features).ok)
  assert.is_true(mb.predict_proba(BatchCells(ob.input), ob.input.features).ok)
  let cb = mb.classes;
  assert.is_true(cb is int[] && cb.length() == 2)
}

test "v3_gradient_boosting_malformed_states_rejected" {
  let reg = PipelineFixture("v3-gb-regressor");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(reg)), "");
  // Kind/state mismatch at load.
  let a = DecodePipelineArtifact(reg);
  a.estimator.kind = "gradient_boosting_classifier";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(reg);
  a.estimator.kind = "random_forest_regressor";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  // Wire: missing/extra state fields and stage-tree leaf keys.
  assert.is_true(Contains(ArtifactLoadError(reg.split("\"learning_rate\":").join("\"lr\":")), "in boosting regressor state"))
  let wrong_leaf = reg.split("\"value\":").join("\"probabilities\":");
  assert.is_true(Contains(ArtifactLoadError(wrong_leaf), "in tree node"));
  // Semantic (in-memory): non-positive learning rate, init width, stage tree
  // dimension mismatch, malformed stage leaf.
  a = DecodePipelineArtifact(reg);
  let st = a.estimator.state;
  if (st is GBRegressorWireState) { st.learning_rate = 0.0; }
  assert.equal(PipelineArtifactError(a), "boosting: invalid dimensions");
  a = DecodePipelineArtifact(reg);
  let st2 = a.estimator.state;
  if (st2 is GBRegressorWireState) { st2.init = [1.0, 2.0]; }
  assert.equal(PipelineArtifactError(a), "boosting: invalid dimensions");
  a = DecodePipelineArtifact(reg);
  let st3 = a.estimator.state;
  if (st3 is GBRegressorWireState) { st3.stages[0].n_features = 99; }
  assert.equal(PipelineArtifactError(a), "boosting: stage 0 dimensions differ");
  a = DecodePipelineArtifact(reg);
  let st4 = a.estimator.state;
  if (st4 is GBRegressorWireState) {
    for (let i = 0; i < st4.stages[0].nodes.length(); i += 1) {
      if (st4.stages[0].nodes[i].left == -1) { st4.stages[0].nodes[i].value = float.inf(); }
    }
  }
  assert.equal(PipelineArtifactError(a), "boosting: stage 0: tree: malformed leaf");
  // Classifier: stage tree count must match the prior width; classes validated.
  let cls = PipelineFixture("v3-gb-multiclass");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(cls)), "");
  let c1 = DecodePipelineArtifact(cls);
  let cs1 = c1.estimator.state;
  if (cs1 is GBClassifierWireState) { cs1.stages[0] = [cs1.stages[0][0]]; }
  assert.equal(PipelineArtifactError(c1), "boosting: stage 0 tree count differs from the prior width");
  let c2 = DecodePipelineArtifact(cls);
  let cs2 = c2.estimator.state;
  if (cs2 is GBClassifierWireState) { cs2.classes = [2, 1, 0]; }
  assert.equal(PipelineArtifactError(c2), "boosting: invalid dimensions");
  let c3 = DecodePipelineArtifact(cls);
  c3.estimator.kind = "gradient_boosting_regressor";
  assert.is_true(PipelineLoadFails(baml.json.stringify(c3)));
}

test "v3_histgb_native_nan_routing_without_imputer" {
  // 0-step HistGradientBoosting pipelines accept raw NaN cells: the batch rows
  // carry null and the estimator routes them via missing_go_to_left.
  let o = PipelineOracle()["v3-histgb-regressor"];
  let m = LoadPipelineModel("artifacts/fixtures/v3/v3-histgb-regressor.json");
  let cells = BatchCells(o.input);
  let r = m.predict(cells, o.input.features);
  assert.is_true(r.ok)
  assert.is_true(r.values.length() > 0)
  assert.equal(m.predict_proba(cells, o.input.features).error, "predict-proba requires a classifier estimator")
  // Dense numeric entry: NaN (missing) is allowed for hist kinds...
  let dense = BatchRowsNumeric(o.input, o.input.features.length());
  assert.is_true(dense.ok)
  let rd = m.predict(NumericExecutionInput { rows: dense.value }, o.input.features);
  assert.is_true(rd.ok)
  assert.equal(rd.values, r.values)
  // ...but +/-inf is still rejected at the wire for every kind.
  let f = o.input.features;
  let inf = NumericExecutionInput { rows: [[float.inf(), 0.05, 0.06, 0.02, -0.04, -0.03, -0.04, 0.0, 0.02, -0.01]] };
  assert.is_true(Contains(m.predict(inf, f).error, "non-finite"))
  // Non-hist 0-step models still reject NaN at the estimator gate.
  let lin0 = LoadPipelineModel("artifacts/fixtures/v3/v3-linear-nosteps.json");
  let lin0_features = PipelineOracle()["v3-linear-nosteps"].input.features;
  let nan_row = NumericExecutionInput { rows: [[float.nan(), 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]] };
  assert.equal(lin0.predict(nan_row, lin0_features).error, "pipeline: missing value reached the estimator without imputation")
  // Classifier hist fixtures: predict + predict-proba, classes present.
  let ob = PipelineOracle()["v3-histgb-binary"];
  let mb = LoadPipelineModel("artifacts/fixtures/v3/v3-histgb-binary.json");
  assert.is_true(mb.predict(BatchCells(ob.input), ob.input.features).ok)
  assert.is_true(mb.predict_proba(BatchCells(ob.input), ob.input.features).ok)
  let cb = mb.classes;
  assert.is_true(cb is int[] && cb.length() == 2)
}

test "v3_histgb_malformed_states_rejected" {
  let reg = PipelineFixture("v3-histgb-regressor");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(reg)), "");
  let a = DecodePipelineArtifact(reg);
  a.estimator.kind = "hist_gradient_boosting_classifier";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  a = DecodePipelineArtifact(reg);
  a.estimator.kind = "gradient_boosting_regressor";
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  // Wire: hist node carries missing_go_to_left; a stray key is rejected.
  let stray = reg.split("\"missing_go_to_left\":").join("\"missing_left\":");
  assert.is_true(Contains(ArtifactLoadError(stray), "in hist tree node"))
  let missing_stage = reg.split("\"stages\":").join("\"trees\":");
  assert.is_true(Contains(ArtifactLoadError(missing_stage), "in hist boosting regressor state"))
  // Semantic (in-memory): baseline width, stage dim mismatch, malformed leaf,
  // malformed split threshold, bad child edge.
  a = DecodePipelineArtifact(reg);
  let st = a.estimator.state;
  if (st is HistGBRegressorWireState) { st.baseline = [0.0, 1.0]; }
  assert.equal(PipelineArtifactError(a), "hist boosting: invalid dimensions");
  a = DecodePipelineArtifact(reg);
  let st2 = a.estimator.state;
  if (st2 is HistGBRegressorWireState) { st2.stages[0].n_features = 99; }
  assert.equal(PipelineArtifactError(a), "hist boosting: stage 0 dimensions differ");
  a = DecodePipelineArtifact(reg);
  let st3 = a.estimator.state;
  if (st3 is HistGBRegressorWireState) {
    for (let i = 0; i < st3.stages[0].nodes.length(); i += 1) {
      if (st3.stages[0].nodes[i].left == -1) { st3.stages[0].nodes[i].value = float.inf(); }
    }
  }
  assert.equal(PipelineArtifactError(a), "hist boosting: stage 0: hist tree: malformed leaf");
  a = DecodePipelineArtifact(reg);
  let st4 = a.estimator.state;
  if (st4 is HistGBRegressorWireState) { st4.stages[0].nodes[0].threshold = float.nan(); }
  assert.equal(PipelineArtifactError(a), "hist boosting: stage 0: hist tree: malformed split");
  a = DecodePipelineArtifact(reg);
  let st5 = a.estimator.state;
  if (st5 is HistGBRegressorWireState) { st5.stages[0].nodes[0].left = 0; }
  assert.equal(PipelineArtifactError(a), "hist boosting: stage 0: hist tree: invalid child edge");
  // Classifier: stage tree count vs baseline width; classes order.
  let cls = PipelineFixture("v3-histgb-multiclass");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(cls)), "");
  let c1 = DecodePipelineArtifact(cls);
  let cs1 = c1.estimator.state;
  if (cs1 is HistGBClassifierWireState) { cs1.stages[0] = [cs1.stages[0][0]]; }
  assert.equal(PipelineArtifactError(c1), "hist boosting: stage 0 tree count differs from the baseline width");
  let c2 = DecodePipelineArtifact(cls);
  c2.estimator.kind = "hist_gradient_boosting_regressor";
  assert.is_true(PipelineLoadFails(baml.json.stringify(c2)));
}
