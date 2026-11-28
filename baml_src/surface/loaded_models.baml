// Factory-owned public model handles (loaded_models) and their builders.
// Factory-owned state. A BAML class/array is mutable by reference; do not
// expose an artifact, parameter arrays or the pipeline captured by these closures.
// Accept JSON strings, not caller-owned mutable objects. Each decode owns its state.
// The callable fields themselves can be replaced by the caller, but this does not
// expose or change the factory's captured parameters.

function CopyClassLabels(classes: int[]) -> int[] {
  let labels: int[] = [];
  for (let label in classes) { labels.push(label); }
  labels
}


// Internal execution helpers. Model ID is an explicit argument for tracing.
// These assume the factory has validated and privately captured the state.

class LoadedPipelineModel {
  estimator_kind string
  classes int[]
  predict_fn: (Cell[][], string[]) -> PipelineResult throws never
  proba_fn: (Cell[][], string[]) -> PipelineResult throws never
  function predict(self, cells: Cell[][], features: string[]) -> PipelineResult {
    let f = self.predict_fn;
    f(cells, features)
  }
  function predict_proba(self, cells: Cell[][], features: string[]) -> PipelineResult {
    let f = self.proba_fn;
    f(cells, features)
  }
}


function BuildLoadedPipeline(a: FittedPipelineArtifact, observation: ObservationMode, adaptive: AdaptivePolicy?) -> LoadedPipelineModel {
  let names = a.features;
  let id = a.model_id;
  let model_opts = ModelObservation(observation, id, a.schema_version, a.source_version);
  PipelineModelLoaded(a, $trace = model_opts);
  let model = ExecutablePipeline(a);
  if (adaptive != null) { return AdaptivePipeline(model, adaptive); }
  let state = TracePrivate<ExecutableModel> { value: model };
  LoadedPipelineModel {
    estimator_kind: a.estimator.kind,
    classes: CopyClassLabels(a.estimator.classes),
    predict_fn: (cells: Cell[][], features: string[]) -> PipelineResult {
      PredictLoadedPipeline(cells, features, id, names, state, observation, "predict", $trace = model_opts) catch (e) {
        let f: InferenceFailure => PipelineResult { ok: false, values: [], labels: [], probs: [], error: f.message }
      }
    },
    proba_fn: (cells: Cell[][], features: string[]) -> PipelineResult {
      PredictLoadedPipeline(cells, features, id, names, state, observation, "predict-proba", $trace = model_opts) catch (e) {
        let f: InferenceFailure => PipelineResult { ok: false, values: [], labels: [], probs: [], error: f.message }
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


