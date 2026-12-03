// Single execution engine shared by direct loaded-model inference (Timing,
// Semantic, Full), Adaptive and shadow. The factory owns one ExecutableModel
// per loaded handle; its run core executes preprocessing + terminal estimator
// and optionally collects row signals. Direct contract spans delegate to this
// core with signals = null, so no extra span is inserted in non-adaptive
// modes and the BTEL parent-child hierarchy is unchanged.

class ExecutableModel {
    model_id: string,
    source_version: string,
    estimator_kind: string,
    features: string[],
    input_kinds: string[],
    classes: ClassList,
    guard: SnapshotGuard,
    snapshot_fn: (trace.Options) -> void throws never,
    run_fn: (ExecutionInput, Operation, ObservationMode, AdaptiveRowSignals[]?, bool) -> ExecutionResult
        throws InferenceFailure,
    function run(
        self,
        input: ExecutionInput,
        operation: Operation,
        mode: ObservationMode,
        signals: AdaptiveRowSignals[]? = null,
        collect_tree_disagreement: bool = false,
    ) -> ExecutionResult throws InferenceFailure {
        let f = self.run_fn;
        f(input, operation, mode, signals, collect_tree_disagreement)
    }
}


class ExecutionResult {
    values: float[],
    labels: ClassList,
    probabilities: float[][],
    leaves: int[],
    paths: int[][],
    function for_operation(
        self,
        operation: Operation,
        is_classifier: bool,
    ) -> float[] | int[] | string[] | float[][] {
        if (operation == Operation.PredictProba) {
            return self.probabilities;
        }
        if (is_classifier) {
            return self.labels;
        }
        self.values
    }
}


function ExecutablePipeline(a: FittedPipelineArtifact) -> ExecutableModel {
    ExecutableModel {
        model_id: a.model_id,
        source_version: a.source_version,
        estimator_kind: a.estimator.kind,
        features: a.features,
        input_kinds: a.input_kinds,
        classes: EstimatorClasses(a.estimator),
        guard: SnapshotGuard { captured: false },
        snapshot_fn: (opts: trace.Options) -> void {
            PipelineModelLoaded(a, $trace = opts);
        },
        run_fn: (
            input: ExecutionInput,
            operation: Operation,
            mode: ObservationMode,
            signals: AdaptiveRowSignals[]?,
            collect_tree_disagreement: bool,
        ) -> ExecutionResult {
            let kinds = ColumnKindsOf(a);
            // Numeric artifacts keep the dense float matrix from entry end to
            // end (NaN = missing): no Cell boxing. Mixed artifacts use cells.
            let batch = if (input is NumericExecutionInput && AllNumericKinds(kinds)) {
                let x = input.rows;
                let err = ValidateNumericInput(x, kinds.length());
                if (err != "") {
                    throw InferenceFailure { stage: "input_validation", message: err };
                }
                DenseBatch(x)
            } else {
                let cells = if (input is NumericExecutionInput) { NumericCells(input.rows) } else { input };
                let err = ValidatePipelineInput(cells, kinds);
                if (err != "") {
                    throw InferenceFailure { stage: "input_validation", message: err };
                }
                InitialPipelineBatch(cells, kinds)
            };
            let opts = ObservationOptions(mode);
            let exec = PipelineExecution { z_abs_max: null, collect: signals != null };
            let out = RunPipelineSteps(batch, a, opts, exec);
            let x = PipelineEstimatorMatrix(out, EstimatorAcceptsMissing(a.estimator.kind));
            let is_classifier = IsClassifierKind(a.estimator.kind);
            let run = RunPipelineEstimator(x, a, operation, mode == ObservationMode.Full, signals != null, collect_tree_disagreement, opts);
            if (signals != null) {
                CollectPipelineSignals(signals, batch, exec, run, is_classifier);
            }
            ExecutionResult {
                values: run.values,
                labels: run.labels,
                probabilities: run.probs,
                leaves: [],
                paths: [],
            }
        },
    }
}


