// Versionless canonical pipeline contract: JSON schema and decoding.
// Typed operators (kind + state) live in contracts/operators.baml; exact wire
// field sets are checked in contracts/artifact_wire.baml.
class TabularBatchInput {
  features string[]
  rows (float | string | null)[][]
}


function BatchCells(input: TabularBatchInput) -> Cell[][] {
  let out: Cell[][] = [];
  for (let i = 0; i < input.rows.length(); i += 1) {
    let row: Cell[] = [];
    for (let j = 0; j < input.rows[i].length(); j += 1) {
      row.push(CellOf(input.rows[i][j]));
    }
    out.push(row);
  }
  out
}


// Numeric fast path: keep the dense float matrix from the wire end to end
// (null decodes to NaN = missing); no Cell boxing. Wire floats are finite by
// decoder construction, strings are rejected per column.

function BatchRowsNumeric(input: TabularBatchInput, n: int) -> MatrixResult {
  let rows = input.rows;
  if (rows.length() == 0) { return MatrixResult { ok: false, value: [], error: "matrix has no rows" }; }
  let cols = rows[0].length();
  if (cols == 0) { return MatrixResult { ok: false, value: [], error: "matrix has zero columns" }; }
  for (let i = 1; i < rows.length(); i += 1) {
    if (rows[i].length() != cols) { return MatrixResult { ok: false, value: [], error: "matrix is ragged: rows have different lengths" }; }
  }
  if (cols != n) { return MatrixResult { ok: false, value: [], error: "feature count differs from artifact" }; }
  let out: float[][] = [];
  for (let i = 0; i < rows.length(); i += 1) {
    let row: float[] = [];
    for (let j = 0; j < cols; j += 1) {
      let v = rows[i][j];
      if (v is string) { return MatrixResult { ok: false, value: [], error: "string value in numeric column " + j.to_string() }; }
      if (v == null) { row.push(float.nan()); } else { row.push(v); }
    }
    out.push(row);
  }
  MatrixResult { ok: true, value: out, error: "" }
}


// Programmatic numeric input (float[][] with NaN = missing) validated before
// execution. Only dims are checked here: +-inf is rejected by the consuming
// step core or the estimator gate, matching the legacy direct numeric path.

function ValidateNumericInput(x: float[][], n: int) -> string {
  if (x.length() == 0) { return "matrix has no rows"; }
  let cols = x[0].length();
  if (cols == 0) { return "matrix has zero columns"; }
  for (let i = 1; i < x.length(); i += 1) {
    if (x[i].length() != cols) { return "matrix is ragged: rows have different lengths"; }
  }
  if (cols != n) { return "feature count differs from artifact"; }
  ""
}


function AllNumericKinds(kinds: ColumnKind[]) -> bool {
  for (let kind in kinds) {
    if (kind != ColumnKind.Numeric) { return false; }
  }
  true
}


class FittedPipelineArtifact {
  source string
  source_version string
  model_id string
  features string[]
  input_kinds string[] // empty means all numeric; otherwise per-feature "numeric"|"categorical"
  steps PipelineStep[]
  estimator PipelineEstimator
}


// Strict decode: exact wire field sets first (the JSON decoder ignores unknown
// fields), then the typed decode. Both failures raise InvalidArgument.

function DecodePipelineArtifact(raw: string) -> FittedPipelineArtifact {
  let wire = ArtifactWireError(raw);
  if (wire != "") { throw baml.errors.InvalidArgument { message: wire }; }
  let a = baml.json.decode<FittedPipelineArtifact>(raw) catch_all (e) { _ => null };
  if (a == null) { throw baml.errors.InvalidArgument { message: "artifact: malformed artifact JSON" }; }
  a
}



// Wire strings stay in artifact JSON; the parsed enum is internal only.

function InputKindRaw(a: FittedPipelineArtifact, j: int) -> string {
  if (a.input_kinds.length() == a.features.length()) { return a.input_kinds[j]; }
  "numeric"
}


function InputKindAt(a: FittedPipelineArtifact, j: int) -> ColumnKind {
  let kind = ColumnKindOf(InputKindRaw(a, j));
  if (kind != null) { return kind; }
  ColumnKind.Numeric
}


// Parsed once per request; the per-cell validation loop reuses this array.

function ColumnKindsOf(a: FittedPipelineArtifact) -> ColumnKind[] {
  let n = a.features.length();
  let kinds: ColumnKind[] = [];
  for (let j = 0; j < n; j += 1) { kinds.push(InputKindAt(a, j)); }
  kinds
}


function ValidatePipelineInput(cells: Cell[][], kinds: ColumnKind[]) -> string {
  let n = kinds.length();
  if (cells.length() == 0) { return "matrix has no rows"; }
  let cols = cells[0].length();
  if (cols == 0) { return "matrix has zero columns"; }
  for (let i = 1; i < cells.length(); i += 1) {
    if (cells[i].length() != cols) { return "matrix is ragged: rows have different lengths"; }
  }
  if (cols != n) { return "feature count differs from artifact"; }
  for (let i = 0; i < cells.length(); i += 1) {
    for (let j = 0; j < cols; j += 1) {
      let c = cells[i][j];
      if (kinds[j] == ColumnKind.Categorical) {
        // Integer-coded categorical columns receive numbers; the consuming
        // step (string imputer or one-hot encoder) enforces the exact type.
        if (c.kind == "number" && !IsFinite(c.num)) { return "non-finite value in categorical column " + j.to_string(); }
      } else {
        if (c.kind == "string") { return "string value in numeric column " + j.to_string(); }
        if (c.kind == "number" && !IsFinite(c.num)) { return "non-finite value in numeric column " + j.to_string(); }
      }
    }
  }
  ""
}



// Build the initial two-track batch after ValidatePipelineInput succeeded:
// all-numeric artifacts run DenseFloat from the start (NaN = missing),
// heterogeneous artifacts stay MixedCells until the OHE/CT boundary.

function InitialPipelineBatch(cells: Cell[][], kinds: ColumnKind[]) -> TabularBatch {
  for (let kind in kinds) {
    if (kind != ColumnKind.Numeric) { return MixedBatch(cells); }
  }
  let x: float[][] = [];
  for (let i = 0; i < cells.length(); i += 1) {
    let row: float[] = [];
    for (let j = 0; j < cells[i].length(); j += 1) {
      let c = cells[i][j];
      if (c.kind == "null") { row.push(float.nan()); } else { row.push(c.num); }
    }
    x.push(row);
  }
  DenseBatch(x)
}


// Regressor kinds produce float values, not class labels; predict-proba is
// rejected for them.

function IsClassifierKind(kind: string) -> bool {
  kind != "linear" && kind != "decision_tree_regressor" && kind != "random_forest_regressor"
    && kind != "gradient_boosting_regressor" && kind != "hist_gradient_boosting_regressor"
}


// HistGradientBoosting* routes NaN natively (missing_go_to_left) without an
// imputer, so missing cells may reach these terminal estimators directly.
// +/-inf stays rejected at the wire for every kind.

function EstimatorAcceptsMissing(kind: string) -> bool {
  kind == "hist_gradient_boosting_regressor" || kind == "hist_gradient_boosting_classifier"
}


// An empty input_kinds array means "all numeric"; normalize before comparing
// two artifacts so [] and explicit ["numeric", ...] stay compatible.

function NormalizedInputKinds(kinds: string[], n: int) -> string[] {
  if (kinds.length() == n) { return kinds; }
  let out: string[] = [];
  for (let i = 0; i < n; i += 1) { out.push("numeric"); }
  out
}


function EstimatorClasses(e: PipelineEstimator) -> ClassList {
  let st = e.state;
  if (st is LogisticState) { return st.classes; }
  if (st is TreeState) { return st.classes; }
  if (st is ForestState) { return st.classes; }
  if (st is GBClassifierWireState) { return st.classes; }
  if (st is HistGBClassifierWireState) { return st.classes; }
  let empty: int[] = [];
  empty
}


function PipelineLogisticModel(e: PipelineEstimator) -> LogisticRegressionModel {
  let st = e.state;
  if (!(st is LogisticState)) {
    return LogisticRegressionModel { classes: EmptyClassList(), weights: [], intercepts: [], n_features: e.n_features_in };
  }
  let weights = st.weights;
  let intercepts = st.intercepts;
  if (e.kind == "logistic_binary") {
    let zero: float[] = [];
    for (let j = 0; j < e.n_features_in; j += 1) { zero.push(0.0); }
    weights = [zero, st.weights[0]];
    intercepts = [0.0, st.intercepts[0]];
  }
  LogisticRegressionModel { classes: st.classes, weights: weights, intercepts: intercepts, n_features: e.n_features_in }
}

// Terminal estimator dispatch. Classifiers fill labels and probs; linear
// fills values. Label-only classification skips the observed softmax span
// unless compute_probs is set (Adaptive signal collection).
