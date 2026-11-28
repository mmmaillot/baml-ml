// BTEL contract entry points for direct inference. The execution core calls stage spans in observability/.

// @contract(btel-v1)
function PredictLoadedPipeline(cells: Cell[][], execution: TracePrivate<ExecutionInput>, features: string[], model_id: string, expected: string[], state: TracePrivate<ExecutableModel>, observation: ObservationMode, operation: string) -> PipelineResult throws InferenceFailure {
  let err = LoadedFeatureError(features, expected);
  if (err != "") { throw InferenceFailure { stage: "input_validation", message: err }; }
  // The span records the wire string; the enum lives behind the boundary.
  // Non-throwing parse: the public entry already validated the operation.
  let op = if (operation == "predict-proba") { Operation.PredictProba } else { Operation.Predict };
  // Direct execution: delegate to the engine core with no signal collection,
  // so no RunSelectiveModel span is inserted in non-adaptive modes.
  let r = state.value.run(execution.value, op, observation, signals = null);
  PipelineResult { ok: true, values: r.values, labels: r.labels, probs: r.probabilities, error: "" }
}
