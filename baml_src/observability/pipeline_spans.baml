// Frozen BTEL contract span wrappers for schema 3 pipelines and forests.
// @contract(btel-v1)
function ObservedForestTraversal(x: float[][], state: TracePrivate<ForestClassifierState>, capture_leaves: bool) -> ForestBatchResult throws InferenceFailure {
  ForestPredictCore(x, state.value, capture_leaves, $trace = trace.timing())
}

class PipelineRun {
  values float[]
  labels int[]
  probs float[][]
}


class PipelineResult {
  ok bool
  values float[]
  labels int[]
  probs float[][]
  error string
}


// @contract(btel-v1)
function PreparePipelineArtifact(raw: string) -> FittedPipelineArtifact {
  let a = DecodePipelineArtifact(raw);
  let err = PipelineArtifactError(a);
  if (err != "") {
    throw baml.errors.InvalidArgument { message: err };
  }
  a
}


function StepOptions(opts: trace.Options, index: int, kind: string) -> trace.Options {
  opts.context(metadata = {
    "baml_ml.step_index": index,
    "baml_ml.step_kind": kind
  })
}


// @contract(btel-v1)
function ObservedImputeStep(batch: TabularBatch, state: TracePrivate<SimpleImputerStep>) -> TabularBatch throws InferenceFailure {
  let r = ImputerStepCore(batch, state.value);
  if (!r.ok) { throw InferenceFailure { stage: "imputation", message: r.error }; }
  r.batch
}


// @contract(btel-v1)
function ObservedScaleStep(batch: TabularBatch, state: TracePrivate<ScalerStep>) -> TabularBatch throws InferenceFailure {
  let r = ScalerStepCore(batch, state.value);
  if (!r.ok) { throw InferenceFailure { stage: "standardization", message: r.error }; }
  r.batch
}


// @contract(btel-v1)
function ObservedOneHotEncode(batch: TabularBatch, state: TracePrivate<OneHotEncoderStep>) -> TabularBatch throws InferenceFailure {
  let r = OneHotStepCore(batch, state.value);
  if (!r.ok) { throw InferenceFailure { stage: "one_hot_encoding", message: r.error }; }
  r.batch
}

// Internal: execute one validated step. Used by top-level pipelines and by
// column transformer branches; the caller supplies the step index metadata.

function RunOneStep(cur: TabularBatch, s: PipelineStep, index: int, opts: trace.Options, exec: PipelineExecution) -> TabularBatch throws InferenceFailure {
  if (s.kind == "simple_imputer") {
    let imp = s.imputer;
    if (imp == null) { throw InferenceFailure { stage: "imputation", message: "artifact: malformed simple_imputer step" }; }
    return ObservedImputeStep(cur, TracePrivate<SimpleImputerStep> { value: imp }, $trace = StepOptions(opts, index, s.kind));
  }
  if (s.kind == "standard_scaler") {
    let sc = s.scaler;
    if (sc == null) { throw InferenceFailure { stage: "standardization", message: "artifact: malformed standard_scaler step" }; }
    let out = ObservedScaleStep(cur, TracePrivate<ScalerStep> { value: sc }, $trace = StepOptions(opts, index, s.kind));
    // Scaler output is dense: aggregate z-scores without unboxing cells, but
    // only when row signals are actually collected.
    if (exec.collect) { MergeScalerAbsMax(exec, BatchDense(out)); }
    return out;
  }
  if (s.kind == "one_hot_encoder") {
    let ohe = s.one_hot;
    if (ohe == null) { throw InferenceFailure { stage: "one_hot_encoding", message: "artifact: malformed one_hot_encoder step" }; }
    return ObservedOneHotEncode(cur, TracePrivate<OneHotEncoderStep> { value: ohe }, $trace = StepOptions(opts, index, s.kind));
  }
  if (s.kind == "column_transformer") {
    if (s.column_transformer == null) { throw InferenceFailure { stage: "column_transform", message: "artifact: malformed column_transformer step" }; }
    return ObservedColumnTransformer(cur, TracePrivate<PipelineStep> { value: s }, index, opts, exec, $trace = StepOptions(opts, index, s.kind));
  }
  throw InferenceFailure { stage: "preprocessing", message: "artifact: unsupported pipeline step kind" };
}


function RunPipelineSteps(batch: TabularBatch, a: FittedPipelineArtifact, opts: trace.Options, exec: PipelineExecution) -> TabularBatch throws InferenceFailure {
  let cur = batch;
  for (let i = 0; i < a.steps.length(); i += 1) {
    cur = RunOneStep(cur, a.steps[i], i, opts, exec);
  }
  cur
}


function BranchOptions(opts: trace.Options, index: int, name: string) -> trace.Options {
  opts.context(metadata = {
    "baml_ml.step_index": index,
    "baml_ml.branch_name": name
  })
}

// Per-branch child span with redacted fitted branch state.

// @contract(btel-v1)
function ObservedColumnTransformerBranch(sub: TabularBatch, state: TracePrivate<ColumnTransformerBranch>, index: int, opts: trace.Options, exec: PipelineExecution) -> TabularBatch throws InferenceFailure {
  let branch = state.value;
  if (branch.mode == "passthrough") { return sub; }
  if (branch.mode == "drop") { return DenseBatch([]); }
  let cur = sub;
  for (let k = 0; k < branch.steps.length(); k += 1) {
    cur = RunOneStep(cur, branch.steps[k], index, opts, exec);
  }
  cur
}

// Internal: extract the selected columns of one row.

function ColumnTransformerStepCore(b: TabularBatch, step: PipelineStep, opts: trace.Options, index: int, exec: PipelineExecution) -> BatchResult {
  let ct = step.column_transformer;
  if (ct == null) { return BatchResult { ok: false, batch: MixedBatch([]), error: "artifact: malformed column_transformer step" }; }
  let err = CheckBatchDims(b, step.n_features_in);
  let rows = if (b.kind == StorageKind.DenseFloat) { b.dense.length() } else { b.cells.length() };
  // Each branch transforms the whole selected sub-matrix once; outputs are
  // then concatenated row by row in branch order on the dense track.
  let branch_outs: TabularBatch[] = [];
  if (err == "") {
    for (let bi = 0; bi < ct.branches.length() && err == ""; bi += 1) {
      let branch = ct.branches[bi];
      let sub = SliceBatch(b, branch.columns);
      branch_outs.push(ObservedColumnTransformerBranch(sub, TracePrivate<ColumnTransformerBranch> { value: branch }, index, opts, exec, $trace = BranchOptions(opts, index, branch.name)));
    }
  }
  let rem = if (err == "" && ct.remainder == "passthrough") { SliceBatch(b, ct.remainder_columns) } else { DenseBatch([]) };
  let out: float[][] = [];
  if (err == "") {
    // Branch outputs are statically validated numeric: read them as dense.
    let parts: float[][][] = [];
    for (let bi = 0; bi < branch_outs.length() && err == ""; bi += 1) {
      let bo = branch_outs[bi];
      if (bo.kind == StorageKind.DenseFloat) {
        parts.push(bo.dense);
      } else {
        let p: float[][] = CellsToFloatMatrix(bo.cells) catch (e) { let f: InferenceFailure => [] };
        parts.push(p);
      }
    }
    let rem_dense: float[][] = if (rem.kind == StorageKind.DenseFloat) { rem.dense } else { CellsToFloatMatrix(rem.cells) catch (e) { let f: InferenceFailure => [] } };
    for (let i = 0; i < rows; i += 1) {
      let row: float[] = [];
      for (let bi = 0; bi < parts.length(); bi += 1) {
        let part = parts[bi];
        if (part.length() > i) {
          for (let j = 0; j < part[i].length(); j += 1) {
            row.push(part[i][j]);
          }
        }
      }
      if (ct.remainder == "passthrough" && rem_dense.length() > i) {
        for (let c = 0; c < rem_dense[i].length(); c += 1) {
          row.push(rem_dense[i][c]);
        }
      }
      out.push(row);
    }
  }
  // Column count of every output row must equal the validated n_features_out.
  if (err == "" && out.length() > 0 && out[0].length() != step.n_features_out) {
    err = "column_transform: branch output dimension mismatch";
  }
  if (err == "") {
    // Branch pipeline steps output finite values and passthrough preserves
    // the input, so a finite dense input yields a finite dense output.
    if (b.kind == StorageKind.DenseFloat && b.finite) {
      BatchResult { ok: true, batch: DenseFiniteBatch(out), error: "" }
    } else {
      BatchResult { ok: true, batch: DenseBatch(out), error: "" }
    }
  } else {
    BatchResult { ok: false, batch: MixedBatch([]), error: err }
  }
}


// @contract(btel-v1)
function ObservedColumnTransformer(batch: TabularBatch, state: TracePrivate<PipelineStep>, index: int, opts: trace.Options, exec: PipelineExecution) -> TabularBatch throws InferenceFailure {
  let r = ColumnTransformerStepCore(batch, state.value, opts, index, exec);
  if (!r.ok) { throw InferenceFailure { stage: "column_transform", message: r.error }; }
  r.batch
}

// The estimator consumes a dense finite float64 matrix; missing or
// non-numeric values that survived preprocessing are rejected here.

function RunPipelineEstimator(x: float[][], a: FittedPipelineArtifact, operation: Operation, full: bool, compute_probs: bool, opts: trace.Options) -> PipelineRun throws InferenceFailure {
  let e = a.estimator;
  if (e.kind == "linear") {
    if (operation == Operation.PredictProba) {
      throw InferenceFailure { stage: "input_validation", message: "predict-proba requires a classifier estimator" };
    }
    let r = ObservedLinear(x, TracePrivate<LinearRegressionModel> { value: LinearRegressionModel { coefficients: e.weights[0], intercept: e.intercepts[0], n_features: e.n_features_in } }, $trace = opts);
    return PipelineRun { values: r.value, labels: [], probs: [] };
  }
  if (e.kind == "logistic_binary" || e.kind == "logistic_multinomial") {
    let model = PipelineLogisticModel(e);
    let scores = ObservedDecisionScores(x, TracePrivate<LogisticRegressionModel> { value: model }, $trace = opts);
    if (operation == Operation.PredictProba) {
      let p = ObservedSoftmax(scores, $trace = opts);
      return PipelineRun { values: [], labels: ClassLabels(scores, e.classes), probs: p.probs };
    }
    let l = ObservedLabels(scores, e.classes, $trace = opts);
    let probs: float[][] = [];
    if (compute_probs) {
      for (let i = 0; i < scores.length(); i += 1) { probs.push(SoftmaxRow(scores[i])); }
    }
    return PipelineRun { values: [], labels: l.value, probs: probs };
  }
  if (e.kind == "decision_tree_classifier") {
    let r = ObservedTreeTraversal(x, TracePrivate<TreeClassifierState> { value: TreeClassifierState { n_features: e.n_features_in, classes: e.classes, nodes: e.nodes } }, full, $trace = opts);
    return PipelineRun { values: [], labels: r.labels, probs: r.probs };
  }
  if (e.kind == "random_forest_classifier") {
    let r = ObservedForestTraversal(x, TracePrivate<ForestClassifierState> { value: ForestClassifierState { n_features: e.n_features_in, classes: e.classes, trees: e.trees } }, full, $trace = opts);
    return PipelineRun { values: [], labels: r.labels, probs: r.probs };
  }
  throw InferenceFailure { stage: "prediction", message: "artifact: unsupported estimator" };
}


// @contract(btel-v1)
function PipelineModelLoaded(artifact: FittedPipelineArtifact) -> void {}


// Internal: caller owns the validated artifact and resolved policy.

