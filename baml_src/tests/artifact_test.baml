// The committed JSON fixtures were fitted independently using sklearn 1.8.0.
// Read real artifact files, not BAML literals generated from model parameters.
// Local helpers: this file is also staged alone into the imported-inference
// probe project, so it must not reference functions from other test files.
function ArtifactTestLoadFails(raw: string) -> bool {
  let m: LoadedPipelineModel? = PreparePipelineModel(raw) catch_all (e) { _ => null };
  m == null
}

function ArtifactTestContains(haystack: string, needle: string) -> bool {
  haystack.split(needle).length() > 1
}

function ImportedIris() -> FittedPipelineArtifact { DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/iris.json")) }
function ImportedDiabetes() -> FittedPipelineArtifact { DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/diabetes.json")) }
function ImportedBinary() -> FittedPipelineArtifact { DecodePipelineArtifact(baml.fs.read("artifacts/fixtures/binary.json")) }

function IrisFeatures() -> string[] { ["sepal length (cm)","sepal width (cm)","petal length (cm)","petal width (cm)"] }
function DiabetesFeatures() -> string[] { ["age","sex","bmi","bp","s1","s2","s3","s4","s5","s6"] }

function ImportedIrisRows() -> float[][] { [[float.nan(),3.0,1.3,0.2],[6.1,3.0,4.9,1.8]] }
function ImportedBinaryRows() -> float[][] { [[float.nan(),2.4,3.3,1.0],[6.7,3.0,5.0,1.7]] }
function ImportedDiabetesRows() -> float[][] {
  [[float.nan(),-0.044641636506989144,-0.006205954135807083,-0.015998975220305175,0.12501870313429186,0.1251981011367534,0.019186997017453092,0.03430885887772673,0.03243232415655107,-0.005219804415300423],
   [0.09256398319871433,-0.044641636506989144,0.0369065288194249,0.0218723855140367,-0.0249601584096303,-0.016658152053905938,0.0007788079970183853,-0.03949338287409329,-0.022516528376302174,-0.021788232074638245]]
}
function ImportedIrisProbe() -> PipelineResult {
  let m = LoadPipelineModel("artifacts/fixtures/iris.json", observation = ObservationMode.Full);
  m.predict_proba(NumericCells(ImportedIrisRows()), IrisFeatures())
}
function ImportedDiabetesProbe() -> PipelineResult {
  let m = LoadPipelineModel("artifacts/fixtures/diabetes.json", observation = ObservationMode.Full);
  m.predict(NumericCells(ImportedDiabetesRows()), DiabetesFeatures())
}
function ImportedBinaryProbe() -> PipelineResult {
  let m = LoadPipelineModel("artifacts/fixtures/binary.json", observation = ObservationMode.Full);
  m.predict_proba(NumericCells(ImportedBinaryRows()), IrisFeatures())
}

test "imported_iris_multiclass" {
  let a = ImportedIris();
  assert.equal(PipelineArtifactError(a),"")
  let m = LoadPipelineModel("artifacts/fixtures/iris.json");
  let p = m.predict_proba(NumericCells(ImportedIrisRows()), IrisFeatures());
  assert.is_true(p.ok)
  let expected = [[0.8217064033386521,0.17829002427778545,3.5723835624939457e-6],[0.0038088445397161117,0.37263701903431495,0.6235541364259689]];
  for (let i = 0; i < 2; i += 1) {
    for (let k = 0; k < 3; k += 1) { assert.is_true(Abs(p.probs[i][k]-expected[i][k])<1e-10) }
  }
  assert.equal(m.predict(NumericCells(ImportedIrisRows()), IrisFeatures()).labels,[0,2])
  assert.is_true(ImportedIrisProbe().ok)
}
test "imported_diabetes_linear" {
  let p = ImportedDiabetesProbe();
  assert.is_true(p.ok)
  assert.is_true(Abs(p.values[0]-137.8446766318574)<1e-9)
  assert.is_true(Abs(p.values[1]-179.97012889945012)<1e-9)
}
test "imported_binary_logistic" {
  let m = LoadPipelineModel("artifacts/fixtures/binary.json");
  let p = m.predict_proba(NumericCells(ImportedBinaryRows()), IrisFeatures());
  assert.is_true(p.ok)
  let expected = [[0.06799970430610935,0.9320002956938906],[0.001255564699456535,0.9987444353005435]];
  for (let i = 0; i < 2; i += 1) {
    for (let k = 0; k < 2; k += 1) { assert.is_true(Abs(p.probs[i][k]-expected[i][k])<1e-10) }
  }
  assert.equal(m.predict(NumericCells(ImportedBinaryRows()), IrisFeatures()).labels,[1,1])
}
test "imported_reject_wrong_feature_order_and_estimator" {
  let iris = LoadPipelineModel("artifacts/fixtures/iris.json");
  let diabetes = LoadPipelineModel("artifacts/fixtures/diabetes.json");
  assert.equal(iris.predict_proba(NumericCells(ImportedIrisRows()),["petal length (cm)","sepal width (cm)","sepal length (cm)","petal width (cm)"]).error,"artifact: feature order mismatch")
  assert.equal(diabetes.predict_proba(NumericCells(ImportedDiabetesRows()),DiabetesFeatures()).error,"predict-proba requires a classifier estimator")
  assert.equal(iris.predict_proba(NumericCells([[float.inf(),3.0,1.3,0.2]]),IrisFeatures()).error,"non-finite value in numeric column 0")
}
test "imported_reject_bad_dimensions_and_parameters" {
  let a = ImportedIris();
  let sc = a.steps[1].state;
  if (sc is ScalerStep) { sc.scales[0] = 0.0; }
  assert.equal(PipelineArtifactError(a),"artifact: invalid scaler parameters")
  if (sc is ScalerStep) { sc.scales[0] = 1.0; }
  let est = a.estimator.state;
  if (est is LogisticState) {
    est.weights[0][0] = float.nan();
    assert.equal(PipelineArtifactError(a),"artifact: non-finite weight")
    est.weights[0][0] = 0.0;
    est.weights = [];
    assert.equal(PipelineArtifactError(a),"artifact: invalid multinomial dimensions")
  }
}

test "imported_reject_kind_state_mismatch" {
  let a = ImportedIris();
  a.steps[0].kind = "standard_scaler"; // state payload is an imputer
  assert.equal(PipelineArtifactError(a),"artifact: step kind/state mismatch")
  assert.is_true(ArtifactTestLoadFails(baml.json.stringify(a)))
  let b = ImportedIris();
  b.estimator.kind = "linear"; // state payload is logistic
  assert.equal(PipelineArtifactError(b),"artifact: estimator kind/state mismatch")
  assert.is_true(ArtifactTestLoadFails(baml.json.stringify(b)))
  let raw = baml.fs.read("artifacts/fixtures/iris.json");
  let with_field = raw.split("\n  \"source\"").join("\n  \"schema_version\": 3,\n  \"source\"");
  assert.is_true(ArtifactTestContains(ArtifactLoadError(with_field),"artifact: unexpected field 'schema_version'"))
}

test "imported_binary_decision_boundary" {
  let a = ImportedBinary();
  let st = a.estimator.state;
  if (st is LogisticState) {
    st.classes = [-7,42];
    st.weights = [[0.0,0.0,0.0,0.0]];
    st.intercepts = [0.0];
  }
  let m = PreparePipelineModel(baml.json.stringify(a));
  assert.equal(m.predict(NumericCells(ImportedBinaryRows()),IrisFeatures()).labels,[-7,-7])
  if (st is LogisticState) { st.intercepts = [1e-18]; }
  let m2 = PreparePipelineModel(baml.json.stringify(a));
  assert.equal(m2.predict(NumericCells(ImportedBinaryRows()),IrisFeatures()).labels,[42,42])
}
test "imported_reject_invalid_json" {
  let a: FittedPipelineArtifact? = DecodePipelineArtifact("{") catch_all (e) { _ => null };
  assert.equal(a,null)
}


function RepeatImportedIrisProbe() -> PipelineResult {
  let m = LoadPipelineModel("artifacts/fixtures/iris.json", observation = ObservationMode.Full);
  let features = IrisFeatures();
  let x = ImportedIrisRows();
  let first = m.predict_proba(NumericCells([x[0]]),features);
  assert.is_true(first.ok)
  let second = m.predict_proba(NumericCells([x[1]]),features);
  assert.is_true(second.ok)
  let batch = m.predict_proba(NumericCells(x),features);
  assert.is_true(batch.ok)
  assert.equal(first.probs[0],batch.probs[0])
  assert.equal(second.probs[0],batch.probs[1])
  batch
}

test "prepared_iris_repeated_single_and_batch" {
  assert.is_true(RepeatImportedIrisProbe().ok)
}

test "prepared_linear_repeat_and_request_validation" {
  let a = ImportedDiabetes();
  let m = LoadPipelineModel("artifacts/fixtures/diabetes.json", observation = ObservationMode.Full);
  let x = ImportedDiabetesRows();
  let p = m.predict(NumericCells(x),a.features);
  assert.is_true(p.ok)
  assert.equal(m.predict(NumericCells([x[0]]),a.features).values,[p.values[0]])
  assert.equal(m.predict(NumericCells([x[1]]),a.features).values,[p.values[1]])
  assert.is_true(!m.predict(NumericCells([]),a.features).ok)
  assert.is_true(!m.predict(NumericCells([[1.0]]),a.features).ok)
  assert.is_true(!m.predict(NumericCells([x[0],[1.0]]),a.features).ok)
  assert.is_true(!m.predict(NumericCells(x),[]).ok)
  x[0][0] = float.inf();
  assert.is_true(!m.predict(NumericCells(x),a.features).ok)
  assert.equal(m.predict(NumericCells(ImportedDiabetesRows()),a.features).values,p.values)
}

test "prepared_models_own_state_and_outputs_do_not_alias" {
  let a = ImportedBinary();
  let names = a.features;
  let m1 = PreparePipelineModel(baml.json.stringify(a));
  let x = ImportedBinaryRows();
  let r = m1.predict_proba(NumericCells(x),names);
  assert.is_true(r.ok)
  let original = r.probs[0][0];
  let st = a.estimator.state;
  if (st is LogisticState) { st.weights[0][0] = 100.0; st.intercepts[0] = 20.0; }
  let m2 = PreparePipelineModel(baml.json.stringify(a));
  if (st is LogisticState) {
    st.weights[0][0] = float.nan();
    let cls = st.classes;
    if (cls is int[]) { cls[0] = -999; }
  }
  a.features[0] = "changed";
  r.probs[0][0] = 123.0;
  x[0][0] = 6.0;
  let actual = ImportedBinaryRows();
  let correct = IrisFeatures();
  assert.equal(m1.predict_proba(NumericCells(actual),correct).probs[0][0],original)
  assert.is_true(m2.predict_proba(NumericCells(actual),correct).probs[0][0] != original)
  assert.equal(m1.predict(NumericCells(actual),correct).labels,[1,1])
  assert.equal(m1.predict_proba(NumericCells(actual),names).error,"artifact: feature order mismatch")
}

test "prepared_invalid_model_rejected_at_load" {
  let a = ImportedIris();
  let sc = a.steps[1].state;
  if (sc is ScalerStep) { sc.scales[0] = 0.0; }
  let failed: LoadedPipelineModel? = PreparePipelineModel(baml.json.stringify(a)) catch_all (e) { _ => null };
  assert.equal(failed,null)
  let malformed: LoadedPipelineModel? = PreparePipelineModel("{") catch_all (e) { _ => null };
  assert.equal(malformed,null)
}

test "prepared_binary_tie_and_arithmetic_overflow" {
  let a = ImportedBinary();
  let st = a.estimator.state;
  if (st is LogisticState) {
    st.classes = [-7,42];
    st.weights = [[0.0,0.0,0.0,0.0]];
    st.intercepts = [0.0];
  }
  let m = PreparePipelineModel(baml.json.stringify(a));
  assert.equal(m.predict(NumericCells(ImportedBinaryRows()),IrisFeatures()).labels,[-7,-7])
  if (st is LogisticState) { st.intercepts = [1e-18]; }
  let m2 = PreparePipelineModel(baml.json.stringify(a));
  assert.equal(m2.predict(NumericCells(ImportedBinaryRows()),IrisFeatures()).labels,[42,42])
  if (st is LogisticState) { st.weights[0][0] = 1e308; }
  let huge = PreparePipelineModel(baml.json.stringify(a));
  assert.is_true(!huge.predict_proba(NumericCells([[1e308,3.0,1.3,0.2]]),IrisFeatures()).ok)
  assert.is_true(!huge.predict(NumericCells([[1e308,3.0,1.3,0.2]]),IrisFeatures()).ok)
}


function ObservationModeProbe(mode: ObservationMode) -> PipelineResult {
  let m = LoadPipelineModel("artifacts/fixtures/iris.json", observation = mode);
  m.predict_proba(NumericCells(ImportedIrisRows()), IrisFeatures(), $trace = trace.context(distinct_id = "request-probe"))
}
function ObservationSemanticProbe() -> PipelineResult { ObservationModeProbe(ObservationMode.Semantic) }
function ObservationTimingProbe() -> PipelineResult { ObservationModeProbe(ObservationMode.Timing) }
function ObservationFullProbe() -> PipelineResult { ObservationModeProbe(ObservationMode.Full) }
function ObservationLabelProbe() -> PipelineResult {
  let m = LoadPipelineModel("artifacts/fixtures/binary.json", observation = ObservationMode.Full);
  m.predict(NumericCells(ImportedBinaryRows()), IrisFeatures())
}
function ObservationFailureProbe() -> string[] {
  let m = LoadPipelineModel("artifacts/fixtures/iris.json", observation = ObservationMode.Full);
  let names = IrisFeatures();
  let bad_order = m.predict_proba(NumericCells(ImportedIrisRows()),[]);
  let inf = m.predict_proba(NumericCells([[float.inf(),3.0,1.3,0.2]]),names);
  let overflow = m.predict_proba(NumericCells([[1.7e308,3.0,1.3,0.2]]),names);
  assert.is_true(!bad_order.ok && !inf.ok && !overflow.ok)
  [bad_order.error,inf.error,overflow.error]
}
function ObservationLoadFailureProbe() -> bool {
  let failed: LoadedPipelineModel? = PreparePipelineModel("{", observation = ObservationMode.Full) catch_all (e) { _ => null };
  failed == null
}
test "observation_mode_does_not_change_predictions" {
  assert.equal(ObservationFullProbe().probs,ObservationSemanticProbe().probs)
  assert.equal(ObservationFullProbe().probs,ObservationTimingProbe().probs)
  assert.equal(ObservationLabelProbe().labels,[1,1])
}
test "observation_failures_preserve_result_api" {
  let errors = ObservationFailureProbe();
  assert.equal(errors[0],"artifact: feature order mismatch")
  assert.equal(errors[1],"non-finite value in numeric column 0")
  assert.equal(errors[2],"scaler_transform: standardized value is not finite")
  assert.is_true(ObservationLoadFailureProbe())
}

