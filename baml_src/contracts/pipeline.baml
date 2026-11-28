// Schema 3 arbitrary-length pipeline contract: JSON schema and decoding.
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


class ColumnTransformerBranch {
  name string
  columns int[]
  mode string // "drop" | "passthrough" | "pipeline"
  steps PipelineStep[]
}



class ColumnTransformerStep {
  branches ColumnTransformerBranch[]
  remainder string // "drop" | "passthrough"
  remainder_columns int[] // resolved to explicit indices at export time
}



class PipelineStep {
  kind string // "simple_imputer" | "standard_scaler" | "one_hot_encoder" | "column_transformer"
  n_features_in int
  n_features_out int
  imputer SimpleImputerStep?
  scaler ScalerStep?
  one_hot OneHotEncoderStep?
  column_transformer ColumnTransformerStep?
}



class PipelineEstimator {
  kind string
  n_features_in int
  weights float[][]
  intercepts float[]
  classes int[]
  nodes TreeNode[]
  trees TreeClassifierState[]
}



class FittedPipelineArtifact {
  schema_version int
  source string
  source_version string
  model_id string
  features string[]
  input_kinds string[] // empty means all numeric; otherwise per-feature "numeric"|"categorical"
  steps PipelineStep[]
  estimator PipelineEstimator
}



function DecodePipelineArtifact(raw: string) -> FittedPipelineArtifact {
  baml.json.decode<FittedPipelineArtifact>(raw)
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



function ValidatePipelineInput(cells: Cell[][], a: FittedPipelineArtifact) -> string {
  let n = a.features.length();
  if (cells.length() == 0) { return "matrix has no rows"; }
  let cols = cells[0].length();
  if (cols == 0) { return "matrix has zero columns"; }
  for (let i = 1; i < cells.length(); i += 1) {
    if (cells[i].length() != cols) { return "matrix is ragged: rows have different lengths"; }
  }
  if (cols != n) { return "feature count differs from artifact"; }
  let kinds = ColumnKindsOf(a);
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

function InitialPipelineBatch(a: FittedPipelineArtifact, cells: Cell[][]) -> TabularBatch {
  let kinds = ColumnKindsOf(a);
  let all_numeric = true;
  for (let j = 0; j < kinds.length(); j += 1) {
    if (kinds[j] != ColumnKind.Numeric) { all_numeric = false; }
  }
  if (all_numeric) {
    let x: float[][] = [];
    for (let i = 0; i < cells.length(); i += 1) {
      let row: float[] = [];
      for (let j = 0; j < cells[i].length(); j += 1) {
        let c = cells[i][j];
        if (c.kind == "null") { row.push(float.nan()); } else { row.push(c.num); }
      }
      x.push(row);
    }
    return DenseBatch(x);
  }
  MixedBatch(cells)
}


function PipelineLogisticModel(e: PipelineEstimator) -> LogisticRegressionModel {
  let weights = e.weights;
  let intercepts = e.intercepts;
  if (e.kind == "logistic_binary") {
    let zero: float[] = [];
    for (let j = 0; j < e.n_features_in; j += 1) { zero.push(0.0); }
    weights = [zero, e.weights[0]];
    intercepts = [0.0, e.intercepts[0]];
  }
  LogisticRegressionModel { classes: e.classes, weights: weights, intercepts: intercepts, n_features: e.n_features_in }
}

// Terminal estimator dispatch. Classifiers fill labels and probs; linear
// fills values. Label-only classification skips the observed softmax span
// unless compute_probs is set (Adaptive signal collection).


