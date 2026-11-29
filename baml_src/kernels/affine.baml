// Affine numeric scalers (MinMaxScaler, RobustScaler, MaxAbsScaler): dense
// float[][] cores plus TabularBatch step cores running on both storage tracks.
// Inference-only implementation; training code is preserved at pre-inference-cleanup.

class MinMaxScalerStep {
  scales float[]
  offsets float[]
  clip bool
  clip_low float
  clip_high float
}

class RobustScalerStep {
  centers float[]
  scales float[]
  with_centering bool
  with_scaling bool
}

class MaxAbsScalerStep {
  scales float[]
}


// Internal: unbox a batch for a numeric step (string cells are rejected,
// null cells become NaN); the dense track passes through zero-copy.

function BatchNumericMatrix(b: TabularBatch, n: int) -> MatrixResult {
  let err = CheckBatchDims(b, n);
  let x: float[][] = [];
  if (err == "") {
    if (b.kind == StorageKind.DenseFloat) {
      x = b.dense;
    } else {
      let cells = b.cells;
      for (let i = 0; i < cells.length(); i += 1) {
        let row: float[] = [];
        for (let j = 0; j < n; j += 1) {
          let c = cells[i][j];
          if (c.kind == "string") {
            err = "numeric step: string value in numeric input";
          } else if (c.kind == "null") {
            row.push(float.nan());
          } else {
            row.push(c.num);
          }
        }
        if (err != "") { break; }
        x.push(row);
      }
    }
  }
  MatrixResult { ok: err == "", value: x, error: err }
}


function AffineScalesError(scales: float[], n: int) -> string {
  if (scales.length() != n) { return "affine_scaler: invalid fitted dimensions"; }
  for (let j = 0; j < n; j += 1) {
    if (!IsFinite(scales[j]) || scales[j] <= 0.0) { return "affine_scaler: invalid fitted scales"; }
  }
  ""
}


function AffineFiniteError(values: float[], n: int) -> string {
  if (values.length() != n) { return "affine_scaler: invalid fitted dimensions"; }
  for (let j = 0; j < n; j += 1) {
    if (!IsFinite(values[j])) { return "affine_scaler: non-finite fitted parameters"; }
  }
  ""
}


// Internal: y = x * scale + offset, optionally clipped to the feature range.
// Matches sklearn MinMaxScaler.transform (X *= scale_; X += min_; clip).

function MinMaxTransformCore(x: float[][], st: MinMaxScalerStep, finite_input: bool, validated_state: bool = false) -> ScalerTransformResult {
  let err = "";
  let n = st.scales.length();
  if (!validated_state && (n <= 0 || st.offsets.length() != n)) { err = "min_max_scaler: invalid fitted scaler state"; }
  if (!validated_state && err == "") { err = AffineScalesError(st.scales, n); }
  if (!validated_state && err == "") { err = AffineFiniteError(st.offsets, n); }
  if (!validated_state && err == "" && (!IsFinite(st.clip_low) || !IsFinite(st.clip_high) || st.clip_low > st.clip_high)) {
    err = "min_max_scaler: invalid clip range";
  }
  let out: float[][] = [];
  if (err == "") {
    let d = if (finite_input) { CheckMatrix(x) } else { CheckFiniteMatrix(x) };
    err = d.error;
    if (err == "" && d.cols != n) { err = "min_max_scaler: feature count differs from fitted scaler"; }
    if (err == "") {
      let non_finite_out = false;
      for (let i = 0; i < x.length(); i += 1) {
        let row: float[] = [];
        for (let j = 0; j < d.cols; j += 1) {
          let v = x[i][j] * st.scales[j] + st.offsets[j];
          if (st.clip && (v < st.clip_low || v > st.clip_high)) {
            v = if (v < st.clip_low) { st.clip_low } else { st.clip_high };
          }
          if (!IsFinite(v)) { non_finite_out = true; }
          row.push(v);
        }
        out.push(row);
      }
      if (non_finite_out) { err = "min_max_scaler: scaled value is not finite"; }
    }
  }
  if (err == "") {
    ScalerTransformResult { ok: true, x: out, error: "" }
  } else {
    ScalerTransformResult { ok: false, x: [], error: err }
  }
}


// Internal: optional center subtract then scale divide, matching sklearn
// RobustScaler.transform (X -= center_; X /= scale_ per flag).

function RobustTransformCore(x: float[][], st: RobustScalerStep, finite_input: bool, validated_state: bool = false) -> ScalerTransformResult {
  let err = "";
  let n = st.scales.length();
  if (!validated_state && (n <= 0 || st.centers.length() != n)) { err = "robust_scaler: invalid fitted scaler state"; }
  if (!validated_state && err == "") { err = AffineScalesError(st.scales, n); }
  if (!validated_state && err == "") { err = AffineFiniteError(st.centers, n); }
  let centers: float[] = [];
  let scales: float[] = [];
  for (let j = 0; j < n; j += 1) {
    centers.push(if (st.with_centering) { st.centers[j] } else { 0.0 });
    scales.push(if (st.with_scaling) { st.scales[j] } else { 1.0 });
  }
  let out: float[][] = [];
  if (err == "") {
    let d = if (finite_input) { CheckMatrix(x) } else { CheckFiniteMatrix(x) };
    err = d.error;
    if (err == "" && d.cols != n) { err = "robust_scaler: feature count differs from fitted scaler"; }
    if (err == "") {
      let non_finite_out = false;
      for (let i = 0; i < x.length(); i += 1) {
        let row: float[] = [];
        for (let j = 0; j < d.cols; j += 1) {
          let v = x[i][j] - centers[j];
          v = v / scales[j];
          if (!IsFinite(v)) { non_finite_out = true; }
          row.push(v);
        }
        out.push(row);
      }
      if (non_finite_out) { err = "robust_scaler: scaled value is not finite"; }
    }
  }
  if (err == "") {
    ScalerTransformResult { ok: true, x: out, error: "" }
  } else {
    ScalerTransformResult { ok: false, x: [], error: err }
  }
}


// Internal: y = x / scale_, matching sklearn MaxAbsScaler(clip=False).

function MaxAbsTransformCore(x: float[][], st: MaxAbsScalerStep, finite_input: bool, validated_state: bool = false) -> ScalerTransformResult {
  let err = "";
  let n = st.scales.length();
  if (!validated_state && n <= 0) { err = "max_abs_scaler: invalid fitted scaler state"; }
  if (!validated_state && err == "") { err = AffineScalesError(st.scales, n); }
  let out: float[][] = [];
  if (err == "") {
    let d = if (finite_input) { CheckMatrix(x) } else { CheckFiniteMatrix(x) };
    err = d.error;
    if (err == "" && d.cols != n) { err = "max_abs_scaler: feature count differs from fitted scaler"; }
    if (err == "") {
      let non_finite_out = false;
      for (let i = 0; i < x.length(); i += 1) {
        let row: float[] = [];
        for (let j = 0; j < d.cols; j += 1) {
          let v = x[i][j] / st.scales[j];
          if (!IsFinite(v)) { non_finite_out = true; }
          row.push(v);
        }
        out.push(row);
      }
      if (non_finite_out) { err = "max_abs_scaler: scaled value is not finite"; }
    }
  }
  if (err == "") {
    ScalerTransformResult { ok: true, x: out, error: "" }
  } else {
    ScalerTransformResult { ok: false, x: [], error: err }
  }
}


// Step cores: unbox the batch once (string cells rejected, null becomes NaN),
// run the validated dense core, and emit DenseFloat.

function AffineStepCore(b: TabularBatch, x: float[][], err: string, finite_in: bool, r: ScalerTransformResult) -> BatchResult {
  if (err == "") { err = r.error; }
  if (err == "") {
    BatchResult { ok: true, batch: DenseFiniteBatch(r.x), error: "" }
  } else {
    BatchResult { ok: false, batch: MixedBatch([]), error: err }
  }
}


function MinMaxStepCore(b: TabularBatch, st: MinMaxScalerStep) -> BatchResult {
  let m = BatchNumericMatrix(b, st.scales.length());
  let finite_in = b.kind == StorageKind.DenseFloat && b.finite;
  let r = if (m.ok) { MinMaxTransformCore(m.value, st, finite_in, validated_state = true) } else { ScalerTransformResult { ok: false, x: [], error: m.error } };
  AffineStepCore(b, m.value, m.error, finite_in, r)
}


function RobustStepCore(b: TabularBatch, st: RobustScalerStep) -> BatchResult {
  let m = BatchNumericMatrix(b, st.scales.length());
  let finite_in = b.kind == StorageKind.DenseFloat && b.finite;
  let r = if (m.ok) { RobustTransformCore(m.value, st, finite_in, validated_state = true) } else { ScalerTransformResult { ok: false, x: [], error: m.error } };
  AffineStepCore(b, m.value, m.error, finite_in, r)
}


function MaxAbsStepCore(b: TabularBatch, st: MaxAbsScalerStep) -> BatchResult {
  let m = BatchNumericMatrix(b, st.scales.length());
  let finite_in = b.kind == StorageKind.DenseFloat && b.finite;
  let r = if (m.ok) { MaxAbsTransformCore(m.value, st, finite_in, validated_state = true) } else { ScalerTransformResult { ok: false, x: [], error: m.error } };
  AffineStepCore(b, m.value, m.error, finite_in, r)
}
