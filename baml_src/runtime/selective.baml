// Selective execution: semantic pass, trigger-driven Full replays, summaries.
// Internal orchestration shared by Adaptive and shadow; the ExecutableModel
// engine (executable_model.baml) owns the validated artifact and all fitted
// state and performs the actual execution.


function SelectiveContext(
    model: ExecutableModel,
    opts: trace.Options,
    role: string,
) -> trace.Options {
    let with_model = opts.context(metadata = {
        "baml_ml.contract_version": 1,
        "baml_ml.model_id": model.model_id,
        "baml_ml.source_version": model.source_version,
    });
    if (role == "") {
        return with_model;
    }
    with_model.context(metadata = { "baml_ml.shadow_role": role })
}


function RecordSelectiveModelLoad(model: ExecutableModel, opts: trace.Options) -> void {
    let record = model.snapshot_fn;
    record(opts);
}


function CaptureLazySnapshot(model: ExecutableModel) -> void {
    if (model.guard.claim()) {
        RecordSelectiveModelLoad(
            model,
            trace.span().context(metadata = {
                "baml_ml.lazy_snapshot": true,
            }),
        );
    }
}


// @contract(btel-v1)
function RunSelectiveModel(
    model: ExecutableModel,
    input: ExecutionInput,
    operation: Operation,
    mode: ObservationMode,
    signals: AdaptiveRowSignals[]? = null,
    collect_tree_disagreement: bool = false,
) -> ExecutionResult throws InferenceFailure {
    model.run(input, operation, mode, signals = signals, collect_tree_disagreement = collect_tree_disagreement)
}


// The single replayed row, keeping the caller's dense/cell representation.

function RowInputOf(input: ExecutionInput, i: int) -> ExecutionInput {
    if (input is NumericExecutionInput) { return NumericExecutionInput { rows: [input.rows[i]] }; }
    [input[i]]
}


// @contract(btel-v1)
function EscalatedRow(model: ExecutableModel, row: ExecutionInput, operation: Operation) -> void
    throws InferenceFailure
{
    RunSelectiveModel(model, row, operation, ObservationMode.Full);
}


function EscalationOptions(row: Escalation) -> trace.Options {
    trace.span(inputs = false, output = false).context(
        metadata = {
            "baml_ml.row_index": row.row_index,
            "baml_ml.trigger_reasons": row.trigger_reasons,
            "baml_ml.escalated": true,
        },
    )
}


// @contract(btel-v1)
function AdaptiveSummary() -> void {}


// @contract(btel-v1)
function RunAdaptiveCells(
    model: ExecutableModel,
    input: ExecutionInput,
    features: string[],
    operation: Operation,
    policy: AdaptivePolicy,
) -> ExecutionResult throws InferenceFailure {
    let error = LoadedFeatureError(features, model.features);
    if (error != "") {
        throw InferenceFailure {
            stage: "input_validation",
            message: error,
        };
    }
    let signals: AdaptiveRowSignals[] = [];
    let result = RunSelectiveModel(
        model,
        input,
        operation,
        ObservationMode.Semantic,
        signals = signals,
        collect_tree_disagreement = policy.enable_tree_disagreement,
        $trace = trace.empty_span(),
    );
    let evaluation = EvaluateTriggers(policy, signals);
    if (evaluation.triggered_rows > 0) {
        AdaptiveSummary(
            $trace = trace.empty_span().context(metadata = {
                "baml_ml.triggered_rows": evaluation.triggered_rows,
                "baml_ml.escalated_rows": evaluation.escalated_rows,
                "baml_ml.capped": evaluation.capped,
                "baml_ml.triggers.missing_input": evaluation.triggers.missing_input,
                "baml_ml.triggers.extreme_zscore": evaluation.triggers.extreme_zscore,
                "baml_ml.triggers.low_margin": evaluation.triggers.low_margin,
                "baml_ml.triggers.label_disagreement": evaluation.triggers.label_disagreement,
                "baml_ml.triggers.score_delta": evaluation.triggers.score_delta,
                "baml_ml.triggers.tree_disagreement": evaluation.triggers.tree_disagreement,
            }),
        );
    }
    if (evaluation.escalated_rows > 0) {
        CaptureLazySnapshot(model);
        for (let row in evaluation.rows) {
            EscalatedRow(
                model,
                RowInputOf(input, row.row_index),
                operation,
                $trace = EscalationOptions(row),
            );
        }
    }
    result
}


// @contract(btel-v1)
function RunAdaptive(
    model: ExecutableModel,
    x: float[][],
    features: string[],
    operation: Operation,
    policy: AdaptivePolicy,
) -> ExecutionResult throws InferenceFailure {
    RunAdaptiveCells(model, NumericExecutionInput { rows: x }, features, operation, policy)
}

function CollectPipelineSignals(signals: AdaptiveRowSignals[], input: TabularBatch, exec: PipelineExecution, run: PipelineRun, is_classifier: bool) -> void {
  let rows = if (input.kind == StorageKind.DenseFloat) { input.dense.length() } else { input.cells.length() };
  for (let i = 0; i < rows; i += 1) {
    let has_nan = false;
    if (input.kind == StorageKind.DenseFloat) {
      for (let j = 0; j < input.dense[i].length(); j += 1) {
        if (IsNaN(input.dense[i][j])) { has_nan = true; }
      }
    } else {
      for (let j = 0; j < input.cells[i].length(); j += 1) {
        if (input.cells[i][j].kind == "null") { has_nan = true; }
      }
    }
    let max_abs_z = 0.0;
    let z = exec.z_abs_max;
    if (z != null && i < z.length()) { max_abs_z = z[i]; }
    if (is_classifier) {
      let lbls = run.labels;
      let lbl: int | string = 0;
      if (lbls is int[]) {
        lbl = lbls[i];
      } else {
        lbl = lbls[i];
      }
      let votes: int[] = [];
      if (run.tree_votes.length() > i) { votes = run.tree_votes[i]; }
      signals.push(AdaptiveRowSignals { has_nan: has_nan, max_abs_z: max_abs_z, probabilities: run.probs[i], label: lbl, prediction: 0.0, tree_votes: votes, tree_values: [] });
    } else {
      let tvals: float[] = [];
      if (run.tree_values.length() > i) { tvals = run.tree_values[i]; }
      signals.push(AdaptiveRowSignals { has_nan: has_nan, max_abs_z: max_abs_z, probabilities: [], label: null, prediction: run.values[i], tree_votes: [], tree_values: tvals });
    }
  }
}
