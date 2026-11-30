// Frozen BTEL contract span wrappers for schema 3 pipelines and forests.
// @contract(btel-v1)
function ObservedForestTraversal(x: float[][], state: TracePrivate<ForestClassifierState>, capture_leaves: bool) -> ForestBatchResult throws InferenceFailure {
  ForestPredictCore(x, state.value, capture_leaves, $trace = trace.timing())
}

class PipelineRun {
  values float[]
  labels ClassList
  probs float[][]
}


class PipelineResult {
  ok bool
  values float[]
  labels ClassList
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
function ObservedMinMaxScaleStep(batch: TabularBatch, state: TracePrivate<MinMaxScalerStep>) -> TabularBatch throws InferenceFailure {
  let r = MinMaxStepCore(batch, state.value);
  if (!r.ok) { throw InferenceFailure { stage: "min_max_scaling", message: r.error }; }
  r.batch
}


// @contract(btel-v1)
function ObservedRobustScaleStep(batch: TabularBatch, state: TracePrivate<RobustScalerStep>) -> TabularBatch throws InferenceFailure {
  let r = RobustStepCore(batch, state.value);
  if (!r.ok) { throw InferenceFailure { stage: "robust_scaling", message: r.error }; }
  r.batch
}


// @contract(btel-v1)
function ObservedMaxAbsScaleStep(batch: TabularBatch, state: TracePrivate<MaxAbsScalerStep>) -> TabularBatch throws InferenceFailure {
  let r = MaxAbsStepCore(batch, state.value);
  if (!r.ok) { throw InferenceFailure { stage: "max_abs_scaling", message: r.error }; }
  r.batch
}


// @contract(btel-v1)
function ObservedColumnSelectStep(batch: TabularBatch, state: TracePrivate<ColumnSelectorStep>, n_in: int) -> TabularBatch throws InferenceFailure {
  let r = ColumnSelectStepCore(batch, state.value, n_in);
  if (!r.ok) { throw InferenceFailure { stage: "column_selection", message: r.error }; }
  r.batch
}


// @contract(btel-v1)
function ObservedOneHotEncode(batch: TabularBatch, state: TracePrivate<OneHotEncoderStep>) -> TabularBatch throws InferenceFailure {
  let r = OneHotStepCore(batch, state.value);
  if (!r.ok) { throw InferenceFailure { stage: "one_hot_encoding", message: r.error }; }
  r.batch
}


// @contract(btel-v1)
function ObservedOrdinalEncode(batch: TabularBatch, state: TracePrivate<OrdinalEncoderStep>) -> TabularBatch throws InferenceFailure {
  let r = OrdinalStepCore(batch, state.value);
  if (!r.ok) { throw InferenceFailure { stage: "ordinal_encoding", message: r.error }; }
  r.batch
}

// Internal: execute one validated step. Used by top-level pipelines and by
// column transformer branches; the caller supplies the step index metadata.
// Dispatch follows the typed state; the kind tag is validated to match at load.

function RunOneStepState(cur: TabularBatch, kind: string, n_in: int, n_out: int, state: StepState, index: int, opts: trace.Options, exec: PipelineExecution) -> TabularBatch throws InferenceFailure {
  if (state is SimpleImputerStep) {
    return ObservedImputeStep(cur, TracePrivate<SimpleImputerStep> { value: state }, $trace = StepOptions(opts, index, kind));
  }
  if (state is ScalerStep) {
    let out = ObservedScaleStep(cur, TracePrivate<ScalerStep> { value: state }, $trace = StepOptions(opts, index, kind));
    // Scaler output is dense: aggregate z-scores without unboxing cells, but
    // only for centered+scaled StandardScaler (with_mean && with_std) and only
    // when row signals are actually collected.
    if (exec.collect && state.with_mean && state.with_std) { MergeScalerAbsMax(exec, BatchDense(out)); }
    return out;
  }
  if (state is MinMaxScalerStep) {
    return ObservedMinMaxScaleStep(cur, TracePrivate<MinMaxScalerStep> { value: state }, $trace = StepOptions(opts, index, kind));
  }
  if (state is RobustScalerStep) {
    return ObservedRobustScaleStep(cur, TracePrivate<RobustScalerStep> { value: state }, $trace = StepOptions(opts, index, kind));
  }
  if (state is MaxAbsScalerStep) {
    return ObservedMaxAbsScaleStep(cur, TracePrivate<MaxAbsScalerStep> { value: state }, $trace = StepOptions(opts, index, kind));
  }
  if (state is ColumnSelectorStep) {
    return ObservedColumnSelectStep(cur, TracePrivate<ColumnSelectorStep> { value: state }, n_in, $trace = StepOptions(opts, index, kind));
  }
  if (state is OneHotEncoderStep) {
    return ObservedOneHotEncode(cur, TracePrivate<OneHotEncoderStep> { value: state }, $trace = StepOptions(opts, index, kind));
  }
  if (state is OrdinalEncoderStep) {
    return ObservedOrdinalEncode(cur, TracePrivate<OrdinalEncoderStep> { value: state }, $trace = StepOptions(opts, index, kind));
  }
  if (state is ColumnTransformerStep) {
    return ObservedColumnTransformer(cur, TracePrivate<ColumnTransformerStep> { value: state }, n_in, n_out, index, opts, exec, $trace = StepOptions(opts, index, kind));
  }
  throw InferenceFailure { stage: "preprocessing", message: "artifact: unsupported pipeline step kind" };
}


function RunOneStep(cur: TabularBatch, s: PipelineStep, index: int, opts: trace.Options, exec: PipelineExecution) -> TabularBatch throws InferenceFailure {
  RunOneStepState(cur, s.kind, s.n_features_in, s.n_features_out, s.state, index, opts, exec)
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
    let s = branch.steps[k];
    cur = RunOneStepState(cur, s.kind, s.n_features_in, s.n_features_out, s.state, index, opts, exec);
  }
  cur
}

// Internal: extract the selected columns of one row.

function ColumnTransformerStepCore(b: TabularBatch, ct: ColumnTransformerStep, n_in: int, n_out: int, opts: trace.Options, index: int, exec: PipelineExecution) -> BatchResult {
  let err = CheckBatchDims(b, n_in);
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
  if (err == "" && out.length() > 0 && out[0].length() != n_out) {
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
function ObservedColumnTransformer(batch: TabularBatch, state: TracePrivate<ColumnTransformerStep>, n_in: int, n_out: int, index: int, opts: trace.Options, exec: PipelineExecution) -> TabularBatch throws InferenceFailure {
  let r = ColumnTransformerStepCore(batch, state.value, n_in, n_out, opts, index, exec);
  if (!r.ok) { throw InferenceFailure { stage: "column_transform", message: r.error }; }
  r.batch
}

// The estimator consumes a dense finite float64 matrix; missing or
// non-numeric values that survived preprocessing are rejected here.

function RunPipelineEstimator(x: float[][], a: FittedPipelineArtifact, operation: Operation, full: bool, compute_probs: bool, opts: trace.Options) -> PipelineRun throws InferenceFailure {
  let e = a.estimator;
  let st = e.state;
  if (st is LinearState) {
    if (operation == Operation.PredictProba) {
      throw InferenceFailure { stage: "input_validation", message: "predict-proba requires a classifier estimator" };
    }
    let r = ObservedLinear(x, TracePrivate<LinearRegressionModel> { value: LinearRegressionModel { coefficients: st.weights[0], intercept: st.intercepts[0], n_features: e.n_features_in } }, $trace = opts);
    return PipelineRun { values: r.value, labels: EmptyClassList(), probs: [] };
  }
  if (st is LogisticState) {
    let model = PipelineLogisticModel(e);
    let scores = ObservedDecisionScores(x, TracePrivate<LogisticRegressionModel> { value: model }, $trace = opts);
    if (operation == Operation.PredictProba) {
      let p = ObservedSoftmax(scores, $trace = opts);
      return PipelineRun { values: [], labels: ClassLabels(scores, st.classes), probs: p.probs };
    }
    let l = ObservedLabels(scores, st.classes, $trace = opts);
    let probs: float[][] = [];
    if (compute_probs) {
      for (let i = 0; i < scores.length(); i += 1) { probs.push(SoftmaxRow(scores[i])); }
    }
    return PipelineRun { values: [], labels: l.value, probs: probs };
  }
  if (st is TreeState) {
    let r = ObservedTreeTraversal(x, TracePrivate<TreeClassifierState> { value: TreeClassifierState { n_features: e.n_features_in, classes: st.classes, nodes: st.nodes } }, full, $trace = opts);
    return PipelineRun { values: [], labels: r.labels, probs: r.probs };
  }
  if (st is ForestState) {
    let r = ObservedForestTraversal(x, TracePrivate<ForestClassifierState> { value: ForestClassifierState { n_features: e.n_features_in, classes: st.classes, trees: st.trees } }, full, $trace = opts);
    return PipelineRun { values: [], labels: r.labels, probs: r.probs };
  }
  throw InferenceFailure { stage: "prediction", message: "artifact: unsupported estimator" };
}


// @contract(btel-v1)
function PipelineModelLoaded(artifact: FittedPipelineArtifact) -> void {}


// Internal: caller owns the validated artifact and resolved policy.

