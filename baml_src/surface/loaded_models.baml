// Factory-owned public model handles (loaded_models) and their builders.
// Factory-owned state. A BAML class/array is mutable by reference; do not
// expose an artifact, parameter arrays or the pipeline captured by these closures.
// Accept JSON strings, not caller-owned mutable objects. Each decode owns its state.
// The callable fields themselves can be replaced by the caller, but this does not
// expose or change the factory's captured parameters.

function CopyClassLabels(classes: ClassList) -> ClassList {
  if (classes is int[]) {
    let labels: int[] = [];
    for (let label in classes) { labels.push(label); }
    return labels;
  }
  let labels: string[] = [];
  for (let label in classes) { labels.push(label); }
  labels
}


// Internal execution helpers. Model ID is an explicit argument for tracing.
// These assume the factory has validated and privately captured the state.

class LoadedPipelineModel {
  estimator_kind string
  classes ClassList
  predict_fn: (ExecutionInput, string[]) -> PipelineResult throws never
  proba_fn: (ExecutionInput, string[]) -> PipelineResult throws never
  function predict(self, input: ExecutionInput, features: string[]) -> PipelineResult {
    let f = self.predict_fn;
    f(input, features)
  }
  function predict_proba(self, input: ExecutionInput, features: string[]) -> PipelineResult {
    let f = self.proba_fn;
    f(input, features)
  }
}


// Full recordings preserve the cells payload independently of execution storage.
function PipelineTraceCells(input: ExecutionInput, observation: ObservationMode) -> Cell[][] {
  if (observation != ObservationMode.Full) { return []; }
  if (input is NumericExecutionInput) { return NumericCells(input.rows); }
  input
}


function BuildLoadedPipeline(a: FittedPipelineArtifact, observation: ObservationMode, adaptive: AdaptivePolicy?) -> LoadedPipelineModel {
  let names = a.features;
  let id = a.model_id;
  let model_opts = ModelObservation(observation, id, a.source_version);
  PipelineModelLoaded(a, $trace = model_opts);
  let model = ExecutablePipeline(a);
  if (adaptive != null) { return AdaptivePipeline(model, adaptive); }
  let state = TracePrivate<ExecutableModel> { value: model };
  LoadedPipelineModel {
    estimator_kind: a.estimator.kind,
    classes: CopyClassLabels(EstimatorClasses(a.estimator)),
    predict_fn: (input: ExecutionInput, features: string[]) -> PipelineResult {
      PredictLoadedPipeline(PipelineTraceCells(input, observation), TracePrivate<ExecutionInput> { value: input }, features, id, names, state, observation, "predict", $trace = model_opts) catch (e) {
        let f: InferenceFailure => PipelineResult { ok: false, values: [], labels: EmptyClassList(), probs: [], error: f.message }
      }
    },
    proba_fn: (input: ExecutionInput, features: string[]) -> PipelineResult {
      PredictLoadedPipeline(PipelineTraceCells(input, observation), TracePrivate<ExecutionInput> { value: input }, features, id, names, state, observation, "predict-proba", $trace = model_opts) catch (e) {
        let f: InferenceFailure => PipelineResult { ok: false, values: [], labels: EmptyClassList(), probs: [], error: f.message }
      }
    }
  }
}


function PreparePipelineModel(raw: string, observation: ObservationMode = ObservationMode.Semantic, policy: AdaptivePolicy? = null) -> LoadedPipelineModel {
  let adaptive = ResolveAdaptivePolicy(observation, policy);
  let opts = ObservationOptions(observation);
  let a = PreparePipelineArtifact(raw, $trace = if (observation == ObservationMode.Full) { trace.span(inputs = false, output = false) } else { opts });
  BuildLoadedPipeline(a, observation, adaptive)
}


function LoadPipelineModel(path: string, observation: ObservationMode = ObservationMode.Semantic, policy: AdaptivePolicy? = null) -> LoadedPipelineModel {
  PreparePipelineModel(baml.fs.read(path), observation = observation, policy = policy)
}


