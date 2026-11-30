// Adaptive-mode handle wrappers around ExecutableModel.
function AdaptivePipeline(model: ExecutableModel, policy: AdaptivePolicy) -> LoadedPipelineModel {
    let opts = SelectiveContext(model, trace.empty_span(), "");
    LoadedPipelineModel {
        estimator_kind: model.estimator_kind,
        classes: CopyClassLabels(model.classes),
        predict_fn: (input: ExecutionInput, features: string[]) -> PipelineResult {
            let r = RunAdaptiveCells(model, input, features, Operation.Predict, policy, $trace = opts) catch (e) {
                let f: InferenceFailure => {
                    return PipelineResult {
                        ok: false,
                        values: [],
                        labels: EmptyClassList(),
                        probs: [],
                        error: f.message,
                    };
                },
            };
            PipelineResult {
                ok: true,
                values: r.values,
                labels: r.labels,
                probs: [],
                error: "",
            }
        },
        proba_fn: (input: ExecutionInput, features: string[]) -> PipelineResult {
            let r = RunAdaptiveCells(
                model,
                input,
                features,
                Operation.PredictProba,
                policy,
                $trace = opts,
            ) catch (e) {
                let f: InferenceFailure => {
                    return PipelineResult {
                        ok: false,
                        values: [],
                        labels: EmptyClassList(),
                        probs: [],
                        error: f.message,
                    };
                },
            };
            PipelineResult {
                ok: true,
                values: [],
                labels: EmptyClassList(),
                probs: r.probabilities,
                error: "",
            }
        },
    }
}

