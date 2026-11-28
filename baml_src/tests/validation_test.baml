function ValidationImputer() -> MeanImputer {
  MeanImputer { means: [2.0], n_features: 1 }
}
function ValidationScaler() -> StandardScaler {
  StandardScaler { means: [1.0], scales: [2.0], n_features: 1 }
}
function ValidationModel() -> LogisticRegressionModel {
  LogisticRegressionModel { classes: [0,1], weights: [[1.0],[-1.0]], intercepts: [0.0,0.0], n_features: 1 }
}

// Checked composition through the public kernel wrappers.
function ValidationReference(x: float[][]) -> ProbaResult {
  let a = ImputerTransform(x,ValidationImputer());
  if (!a.ok) { ProbaResult { ok: false, probs: [], error: a.error } }
  else {
    let b = ScalerTransform(a.x,ValidationScaler());
    if (!b.ok) { ProbaResult { ok: false, probs: [], error: b.error } }
    else { LogRegPredictProba(b.x,ValidationModel()) }
  }
}

// Core composition as used inside the runtime after artifact validation.
function ValidationTrusted(x: float[][]) -> ProbaResult {
  let a = ImputerTransformCore(x,ValidationImputer());
  if (!a.ok) { ProbaResult { ok: false, probs: [], error: a.error } }
  else {
    let b = ScalerTransformCore(a.x,ValidationScaler(),true);
    if (!b.ok) { ProbaResult { ok: false, probs: [], error: b.error } }
    else { LogRegPredictProbaCore(b.x,ValidationModel(),true) }
  }
}

test "trusted_prediction_matches_checked_composition" {
  let x = [[float.nan()],[3.0],[-1.0]];
  let a = ValidationTrusted(x);
  let b = ValidationReference(x);
  assert.is_true(a.ok)
  assert.equal(a.probs,b.probs)
  let t1 = ImputerTransformCore(x,ValidationImputer());
  let t2 = ScalerTransformCore(t1.x,ValidationScaler(),true);
  assert.equal(LogRegPredictCore(t2.x,ValidationModel(),true).value,[0,0,1])
  assert.equal(t2.x,[[0.5],[1.0],[-1.0]])
}

test "trusted_prediction_rejects_bad_inputs" {
  assert.equal(ValidationTrusted([]).error,"matrix has no rows")
  assert.equal(ValidationTrusted([[]]).error,"matrix has zero columns")
  assert.equal(ValidationTrusted([[1.0],[1.0,2.0]]).error,"matrix is ragged: rows have different lengths")
  assert.equal(ValidationTrusted([[1.0,2.0]]).error,"imputer_transform: feature count differs from fitted imputer")
  assert.equal(ValidationTrusted([[float.inf()]]).error,"imputer_transform: input contains infinite values")
}

test "public_transforms_still_check_nonfinite_inputs" {
  assert.equal(ScalerTransform([[float.nan()]],ValidationScaler()).error,"matrix contains NaN or infinite values")
  assert.equal(LogRegPredictProba([[float.inf()]],ValidationModel()).error,"matrix contains NaN or infinite values")
  assert.equal(LogRegPredict([[float.nan()]],ValidationModel()).error,"matrix contains NaN or infinite values")
}

test "trusted_prediction_checks_scaler_and_model_parameters" {
  let bad_scale = StandardScaler { means: [1.0], scales: [0.0], n_features: 1 };
  assert.equal(ScalerTransformCore([[1.0]],bad_scale,true).error,"scaler_transform: fitted scaler contains invalid scales")
  let bad_model = LogisticRegressionModel { classes: [0,1], weights: [[float.nan()],[-1.0]], intercepts: [0.0,0.0], n_features: 1 };
  assert.equal(LogRegPredictProbaCore([[1.0]],bad_model,true).error,"logreg_predict_proba: fitted model contains non-finite weights")
  assert.equal(ImputerTransformCore([[float.inf()]],ValidationImputer()).error,"imputer_transform: input contains infinite values")
  assert.equal(ImputerTransformCore([[1.0]],EmptyImputer()).error,"imputer_transform: invalid fitted imputer state")
}

test "trusted_prediction_checks_arithmetic_overflow" {
  let overflow = StandardScaler { means: [-1e308], scales: [1.0], n_features: 1 };
  assert.equal(ScalerTransformCore([[1e308]],overflow,true).error,"scaler_transform: standardized value is not finite")
  let huge_model = LogisticRegressionModel { classes: [0,1], weights: [[1e308],[-1e308]], intercepts: [0.0,0.0], n_features: 1 };
  let a = LogRegPredictProbaCore([[1e308]],huge_model,true);
  let b = LogRegPredictProba([[1e308]],huge_model);
  assert.equal(a.ok,b.ok)
  assert.equal(a.error,b.error)
  assert.is_true(!a.ok)
}

