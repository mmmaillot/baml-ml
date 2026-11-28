// Adaptive-mode handle wrappers around ExecutableModel.
function AdaptivePipeline(model: ExecutableModel, policy: AdaptivePolicy) -> LoadedPipelineModel {
    let opts = SelectiveContext(model, trace.empty_span(), "");
    LoadedPipelineModel {
        estimator_kind: model.estimator_kind,
        classes: CopyClassLabels(model.classes),
        predict_fn: (cells: Cell[][], features: string[]) -> PipelineResult {
            let r = RunAdaptiveCells(model, cells, features, Operation.Predict, policy, $trace = opts) catch (e) {
                let f: InferenceFailure => {
                    return PipelineResult {
                        ok: false,
                        values: [],
                        labels: [],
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
        proba_fn: (cells: Cell[][], features: string[]) -> PipelineResult {
            let r = RunAdaptiveCells(
                model,
                cells,
                features,
                Operation.PredictProba,
                policy,
                $trace = opts,
            ) catch (e) {
                let f: InferenceFailure => {
                    return PipelineResult {
                        ok: false,
                        values: [],
                        labels: [],
                        probs: [],
                        error: f.message,
                    };
                },
            };
            PipelineResult {
                ok: true,
                values: [],
                labels: [],
                probs: r.probabilities,
                error: "",
            }
        },
    }
}

