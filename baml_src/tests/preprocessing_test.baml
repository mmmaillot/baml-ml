// #74: extended SimpleImputer strategies and native dense OneHotEncoder.
function CategoricalFixture(name: string) -> string {
  baml.fs.read("artifacts/fixtures/v3/" + name + ".json")
}

function CatHandleError(m: LoadedPipelineModel, raw: string) -> string {
  let input = baml.json.decode<TabularBatchInput>(raw);
  m.predict(BatchCells(input), input.features).error
}

test "v3_one_hot_error_on_unseen_category" {
  let m = LoadPipelineModel("artifacts/fixtures/v3/v3-ohe-error.json");
  let f = baml.json.stringify(["color", "size"]);
  assert.equal(CatHandleError(m, `{"features":${f},"rows":[["red","S"]]}`), "")
  let r = CatHandleError(m, `{"features":${f},"rows":[["purple","S"]]}`);
  assert.equal(r, "one_hot_encoding: unseen category in column 0")
  // Integer-coded categories compare numerically.
  let mi = LoadPipelineModel("artifacts/fixtures/v3/v3-ohe-int-categories.json");
  let fi = baml.json.stringify(["code_a", "code_b"]);
  assert.equal(CatHandleError(mi, `{"features":${fi},"rows":[[1,2]]}`), "")
  assert.equal(CatHandleError(mi, `{"features":${fi},"rows":[[9,2]]}`), "one_hot_encoding: unseen category in column 0")
  // A number in a string-category column is an unseen category under error.
  assert.equal(CatHandleError(m, `{"features":${f},"rows":[[5,"S"]]}`), "one_hot_encoding: unseen category in column 0")
  // A string cell in a numeric-only model is rejected at input validation.
  let mn = LoadPipelineModel("artifacts/fixtures/v3/v3-logreg-impute-scale.json");
  let fn = baml.json.stringify(["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]);
  assert.equal(CatHandleError(mn, `{"features":${fn},"rows":[["x",3.0,1.3,0.2]]}`), "string value in numeric column 0")
}

test "v3_string_imputer_replaces_null_cells" {
  let m = LoadPipelineModel("artifacts/fixtures/v3/v3-strimpute-ohe-logreg.json");
  let f = baml.json.stringify(["color", "size"]);
  // Null categorical cells are imputed with the fitted fill value and encoded.
  let r = m.predict_proba(BatchCells(baml.json.decode<TabularBatchInput>(`{"features":${f},"rows":[[null,null]]}`)), ["color", "size"]);
  assert.is_true(r.ok)
  // A numeric cell in a string imputer fails in the imputation stage.
  assert.equal(CatHandleError(m, `{"features":${f},"rows":[[1,"S"]]}`), "imputer_transform: numeric value in string imputer")
  let a = DecodePipelineArtifact(CategoricalFixture("v3-strimpute-ohe-logreg"));
  let imp = a.steps[0].state;
  if (imp is SimpleImputerStep) { imp.value_kind = "numeric"; }
  assert.is_true(PipelineArtifactError(a) != "")
}

test "v3_rejects_malformed_one_hot_payloads" {
  let base = CategoricalFixture("v3-ohe-drop-first");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(base)), "");
  let a = DecodePipelineArtifact(base);
  let ohe = a.steps[0].state;
  if (ohe is OneHotEncoderStep) { ohe.handle_unknown = "warn"; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let ohe2 = a.steps[0].state;
  if (ohe2 is OneHotEncoderStep) { ohe2.drop = "last"; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let ohe3 = a.steps[0].state;
  if (ohe3 is OneHotEncoderStep) { ohe3.columns[0].strings = []; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let ohe4 = a.steps[0].state;
  if (ohe4 is OneHotEncoderStep) { ohe4.columns[0].strings = ["red", "red"]; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  a.steps[0].n_features_out = 99;
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  a.input_kinds[0] = "numeric";
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let ohe5 = a.steps[0].state;
  if (ohe5 is OneHotEncoderStep) { ohe5.columns[0].kind = "integer"; ohe5.columns[0].ints = [1.5]; ohe5.columns[0].strings = []; }
  assert.is_true(PipelineArtifactError(a) != "");
  assert.is_true(PipelineLoadFails("{"))
}

test "v3_ohe_ignore_matches_oracle_and_modes_agree" {
  let o = PipelineOracle()["v3-ohe-ignore-unseen"];
  let raw_input = baml.json.stringify(o.input);
  let model = CategoricalFixture("v3-ohe-ignore-unseen");
  let full = RunBatch(model, raw_input, "predict-proba", ObservationMode.Full);
  let semantic = RunBatch(model, raw_input, "predict-proba", ObservationMode.Semantic);
  assert.equal(full.predictions, semantic.predictions)
  let expected = o.predict_proba;
  let got = full.predictions;
  assert.is_true(expected != null && got is float[][])
  if (expected != null && got is float[][]) {
    assert.is_true(NearMatrix(got, expected))
  }
}


test "v3_affine_scalers_and_selector_reject_malformed_state" {
  let base = CategoricalFixture("v3-minmax-scaler-logreg");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(base)), "");
  let a = DecodePipelineArtifact(base);
  let mm = a.steps[1].state;
  if (mm is MinMaxScalerStep) { mm.scales[0] = 0.0; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let mm2 = a.steps[1].state;
  if (mm2 is MinMaxScalerStep) { mm2.clip_low = 5.0; mm2.clip_high = 1.0; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  a.steps[1].kind = "column_selector"; // payload is still a min-max scaler
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
  let rb = CategoricalFixture("v3-robust-scaler-logreg");
  let r = DecodePipelineArtifact(rb);
  let rs = r.steps[1].state;
  if (rs is RobustScalerStep) { rs.scales[2] = -1.0; }
  assert.is_true(PipelineArtifactError(r) != "");
  let sel = CategoricalFixture("v3-variance-selector-logreg");
  let s = DecodePipelineArtifact(sel);
  let ss = s.steps[1].state;
  if (ss is ColumnSelectorStep) { ss.indices = [3, 1]; }
  assert.is_true(PipelineArtifactError(s) != "");
  s = DecodePipelineArtifact(sel);
  let ss2 = s.steps[1].state;
  if (ss2 is ColumnSelectorStep) { ss2.indices = []; }
  assert.is_true(PipelineArtifactError(s) != "");
  s = DecodePipelineArtifact(sel);
  s.steps[1].n_features_out = 9;
  assert.is_true(PipelineArtifactError(s) != "");
  s = DecodePipelineArtifact(sel);
  let ss3 = s.steps[1].state;
  if (ss3 is ColumnSelectorStep) { ss3.indices = [0, 7]; }
  assert.is_true(PipelineArtifactError(s) != "");
}
