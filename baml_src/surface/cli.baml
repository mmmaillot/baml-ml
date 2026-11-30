// Standalone CLI entry points (predict, shadow) and batch dispatch.
// Standalone JSON batch contract. The native pack host generates the CLI.

class BatchOutput {
  schema_version int
  model_id string
  estimator_kind string
  operation string
  classes ClassList
  predictions: float[] | int[] | string[] | float[][]
}


function ParseObservationMode(value: string) -> ObservationMode {
  if (value == "semantic") { return ObservationMode.Semantic; }
  if (value == "full") { return ObservationMode.Full; }
  if (value == "adaptive") { return ObservationMode.Adaptive; }
  if (value == "timing") { return ObservationMode.Timing; }
  throw baml.errors.InvalidArgument { message: "observation must be semantic, full, timing or adaptive; set BAML_TELEMETRY=off to disable recording" };
}


// Shared batch plumbing: handle-error translation and wire BatchOutput
// assembly used by the canonical batch runner.

function FailOnHandleError(ok: bool, error: string) -> void {
  if (!ok) { throw baml.errors.InvalidArgument { message: error }; }
}

function BatchOutputOf(model_id: string, estimator_kind: string, operation: Operation, classes: ClassList, predictions: float[] | int[] | string[] | float[][]) -> BatchOutput {
  BatchOutput { schema_version: 1, model_id: model_id, estimator_kind: estimator_kind, operation: OperationName(operation), classes: classes, predictions: predictions }
}

// @public-api
function RunBatch(raw_model: string, raw_input: string, operation: string, mode: ObservationMode, policy: AdaptivePolicy? = null) -> BatchOutput {
  let op = ParseOperation(operation);
  let adaptive = ResolveAdaptivePolicy(mode, policy);
  RunPipelineBatch(raw_model, raw_input, op, mode, adaptive)
}

/// Run a fitted sklearn pipeline on a JSON batch. Use --output-format json.
/// Output is written by the native pack host to stdout; redirect to a file.

// @public-api
function predict(model: string, input: string, operation: string = "predict", observation: string = "semantic", policy: string = "") -> BatchOutput {
  let mode = ParseObservationMode(observation);
  if (policy != "" && mode != ObservationMode.Adaptive) {
    throw AdaptivePolicyError { message: "policy requires adaptive observation" };
  }
  let overrides = if (policy == "") { null } else { ReadAdaptivePolicy(policy) };
  RunBatch(baml.fs.read(model), baml.fs.read(input), operation, mode, policy = overrides)
}

/// Compare same-family fitted pipelines. Predictions on stdout come from the champion.

// @public-api
function shadow(champion: string, challenger: string, input: string, operation: string = "predict", policy: string = "") -> ShadowOutput {
  RunShadow(baml.fs.read(champion), baml.fs.read(challenger), baml.fs.read(input), operation, ReadAdaptivePolicy(policy))
}

// @public-api
function RunShadow(
    raw_champion: string,
    raw_challenger: string,
    raw_input: string,
    operation: string,
    policy: AdaptivePolicy,
) -> ShadowOutput {
    let op = ParseOperation(operation);
    ValidateAdaptivePolicy(policy);
    let champion = PrepareShadowModel(raw_champion);
    let challenger = PrepareShadowModel(raw_challenger);
    let input = baml.json.decode<ShadowInput>(raw_input);
    CheckShadowCompatibility(champion, challenger, input, op);
    let rows = ShadowCells(input.rows);
    ShadowBatch(
        champion,
        challenger,
        rows,
        op,
        policy,
        $trace = trace.empty_span().context(metadata = {
            "baml_ml.champion_model_id": champion.model_id,
            "baml_ml.challenger_model_id": challenger.model_id,
            "baml_ml.estimator_kind": champion.estimator_kind,
            "baml_ml.champion_estimator_kind": champion.estimator_kind,
            "baml_ml.challenger_estimator_kind": challenger.estimator_kind,
            "baml_ml.operation": OperationName(op),
            "baml_ml.contract_version": 1,
        }),
    )
}


function RunPipelineBatch(raw_model: string, raw_input: string, operation: Operation, mode: ObservationMode, adaptive: AdaptivePolicy?) -> BatchOutput {
  let opts = ObservationOptions(mode);
  let a = PreparePipelineArtifact(raw_model, $trace = if (mode == ObservationMode.Full) { trace.span(inputs = false, output = false) } else { opts });
  let input = baml.json.decode<TabularBatchInput>(raw_input);
  let m = BuildLoadedPipeline(a, mode, adaptive);
  // Numeric-only artifacts keep the dense float matrix from the wire (null ->
  // NaN); heterogeneous artifacts go through the cell matrix.
  let execution: ExecutionInput = if (AllNumericKinds(ColumnKindsOf(a))) {
    let r = BatchRowsNumeric(input, a.features.length());
    if (!r.ok) { throw baml.errors.InvalidArgument { message: r.error }; }
    NumericExecutionInput { rows: r.value }
  } else {
    BatchCells(input)
  };
  let classes = EstimatorClasses(a.estimator);
  if (operation == Operation.PredictProba) {
    let r = m.predict_proba(execution, input.features);
    FailOnHandleError(r.ok, r.error);
    return BatchOutputOf(a.model_id, a.estimator.kind, operation, classes, r.probs);
  }
  let r = m.predict(execution, input.features);
  FailOnHandleError(r.ok, r.error);
  if (!IsClassifierKind(a.estimator.kind)) {
    let no_classes: int[] = [];
    return BatchOutputOf(a.model_id, a.estimator.kind, operation, no_classes, r.values);
  }
  BatchOutputOf(a.model_id, a.estimator.kind, operation, classes, r.labels)
}

