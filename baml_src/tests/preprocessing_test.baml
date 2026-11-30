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

test "v3_ordinal_encoder_unseen_missing_and_modes" {
  let m = LoadPipelineModel("artifacts/fixtures/v3/v3-ordinal-logreg.json");
  let f = baml.json.stringify(["color", "size"]);
  assert.equal(CatHandleError(m, `{"features":${f},"rows":[["red","S"]]}`), "")
  assert.equal(CatHandleError(m, `{"features":${f},"rows":[["purple","S"]]}`), "ordinal_encoding: unseen category in column 0")
  // A number in a string-category column is an unseen category under error.
  assert.equal(CatHandleError(m, `{"features":${f},"rows":[[5,"S"]]}`), "ordinal_encoding: unseen category in column 0")
  // Integer-coded categories compare numerically.
  let mi = LoadPipelineModel("artifacts/fixtures/v3/v3-ordinal-int-categories.json");
  let fi = baml.json.stringify(["code_a", "code_b"]);
  assert.equal(CatHandleError(mi, `{"features":${fi},"rows":[[1,2]]}`), "")
  assert.equal(CatHandleError(mi, `{"features":${fi},"rows":[[9,2]]}`), "ordinal_encoding: unseen category in column 0")
  // use_encoded_value maps unseen categories to unknown_value instead of failing.
  let mu = LoadPipelineModel("artifacts/fixtures/v3/v3-ordinal-use-encoded.json");
  assert.equal(CatHandleError(mu, `{"features":${f},"rows":[["purple","XL"]]}`), "")
  // Fitted without a NaN category (has_missing_category=false): a null cell is
  // an unseen category — error in error mode, unknown_value in use_encoded_value.
  assert.equal(CatHandleError(m, `{"features":${f},"rows":[[null,"S"]]}`), "ordinal_encoding: unseen category in column 0")
  assert.equal(CatHandleError(mu, `{"features":${f},"rows":[[null,"XL"]]}`), "")
  // Fitted with a NaN category (has_missing_category=true): a null cell maps to
  // encoded_missing_value (finite sentinel in this fixture, NaN by default).
  let mm = LoadPipelineModel("artifacts/fixtures/v3/v3-ordinal-missing-sentinel.json");
  assert.equal(CatHandleError(mm, `{"features":${f},"rows":[[null,"M"]]}`), "")
  // Full and Semantic modes agree and match the sklearn oracle.
  let o = PipelineOracle()["v3-ordinal-use-encoded"];
  let raw_input = baml.json.stringify(o.input);
  let model = CategoricalFixture("v3-ordinal-use-encoded");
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

test "v3_rejects_malformed_ordinal_payloads" {
  let base = CategoricalFixture("v3-ordinal-logreg");
  assert.equal(PipelineArtifactError(DecodePipelineArtifact(base)), "");
  let a = DecodePipelineArtifact(base);
  let enc = a.steps[0].state;
  if (enc is OrdinalEncoderStep) { enc.handle_unknown = "warn"; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let enc2 = a.steps[0].state;
  if (enc2 is OrdinalEncoderStep) { enc2.handle_unknown = "use_encoded_value"; } // unknown_value still null
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let enc3 = a.steps[0].state;
  if (enc3 is OrdinalEncoderStep) { enc3.unknown_value = -1.0; } // error mode keeps null
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let enc4 = a.steps[0].state;
  if (enc4 is OrdinalEncoderStep) { enc4.encoded_missing_value = float.inf(); }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let enc5 = a.steps[0].state;
  if (enc5 is OrdinalEncoderStep) { enc5.columns[0].strings = ["red", "red"]; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  let enc6 = a.steps[0].state;
  if (enc6 is OrdinalEncoderStep) { enc6.columns[0].strings = []; } // has_missing_category stays false
  assert.equal(PipelineArtifactError(a), "artifact: empty ordinal categories");
  // An all-NaN fitted column (empty category list + has_missing_category) is
  // valid: missing cells map to encoded_missing_value, anything else is unseen.
  a = DecodePipelineArtifact(base);
  let enc8 = a.steps[0].state;
  if (enc8 is OrdinalEncoderStep) {
    enc8.columns[0].strings = [];
    enc8.columns[0].has_missing_category = true;
    enc8.encoded_missing_value = -1.0;
  }
  assert.equal(PipelineArtifactError(a), "");
  let mall = PreparePipelineModel(baml.json.stringify(a));
  assert.equal(CatHandleError(mall, `{"features":${baml.json.stringify(["color", "size"])},"rows":[[null,"S"]]}`), "")
  assert.equal(CatHandleError(mall, `{"features":${baml.json.stringify(["color", "size"])},"rows":[["red","S"]]}`), "ordinal_encoding: unseen category in column 0")
  a = DecodePipelineArtifact(base);
  let enc7 = a.steps[0].state;
  if (enc7 is OrdinalEncoderStep) { enc7.columns[0].kind = "integer"; enc7.columns[0].ints = [1.5]; enc7.columns[0].strings = []; }
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  a.steps[0].n_features_out = 99;
  assert.is_true(PipelineArtifactError(a) != "");
  a = DecodePipelineArtifact(base);
  a.input_kinds[0] = "numeric";
  assert.equal(PipelineArtifactError(a), "artifact: ordinal encoder on numeric input");
  a = DecodePipelineArtifact(base);
  a.steps[0].kind = "one_hot_encoder"; // payload is still an ordinal state
  assert.is_true(PipelineLoadFails(baml.json.stringify(a)));
}
