// Typed inference operators. Every pipeline step and the terminal estimator
// carry a `kind` tag plus an operation-specific typed `state` payload instead
// of optional-field bags. The artifact wire format is versionless: unknown
// kinds, kind/state mismatches and unexpected fields are rejected at load
// (contracts/artifact_wire.baml for exact wire fields, contracts/
// pipeline_validation.baml for kind resolution and fitted-state dimensions).

class LinearState {
  weights float[][] // exactly one row
  intercepts float[] // exactly one entry
}

class LogisticState {
  weights float[][]
  intercepts float[]
  classes ClassList // sorted unique int[] or string[]
}

class TreeState {
  classes ClassList
  nodes TreeNode[]
}

class ForestState {
  classes ClassList
  trees TreeClassifierState[]
}


// Decode picks the best-matching variant; kind/state agreement is validated
// explicitly at load, so overlapping linear/logistic payloads stay distinct.

// Regression tree/forest wire states carry no top-level n_features (the
// estimator header owns it), mirroring TreeState vs TreeClassifierState; the
// kernel states TreeRegressorState / ForestRegressorState live in kernels/
// (tree.baml, forest.baml) and re-add n_features at runtime.

class TreeRegressorWireState {
  nodes TreeRegressorNode[]
}

class ForestRegressorWireState {
  trees TreeRegressorState[]
}

// Gradient boosting wire states: init holds the constant raw prior (length 1
// for regression/binary classification, K for multiclass); stages carries the
// per-stage regression trees (one per stage for regression/binary, K per stage
// for multiclass). Top-level n_features stays on the estimator header.

class GBRegressorWireState {
  init float[]
  learning_rate float
  stages TreeRegressorState[]
}

class GBClassifierWireState {
  init float[]
  learning_rate float
  classes ClassList
  stages TreeRegressorState[][]
}

// Histogram gradient boosting wire states: baseline holds the constant raw
// baseline (length 1 for regression/binary, K for multiclass); stages carries
// the per-stage hist trees (one per stage for regression/binary, K per stage
// for multiclass). Hist nodes keep float64 thresholds and per-node NaN
// routing (missing_go_to_left); native categorical splits are rejected at
// export, so the wire has no categorical field.

class HistGBRegressorWireState {
  baseline float[]
  stages HistTreeState[]
}

class HistGBClassifierWireState {
  baseline float[]
  classes ClassList
  stages HistTreeState[][]
}

type EstimatorState = LinearState | LogisticState | TreeState | ForestState | TreeRegressorWireState | ForestRegressorWireState | GBRegressorWireState | GBClassifierWireState | HistGBRegressorWireState | HistGBClassifierWireState


// Atomic (non-recursive) step payloads allowed inside a column transformer
// branch: a ColumnTransformerStep cannot appear there by type construction.
// ScalerStep (standard_scaler flags), the affine/selector states and
// OrdinalEncoderStep are defined in kernels/ (scaler.baml, affine.baml,
// tabular.baml, ordinal.baml).

type AtomicStepState = SimpleImputerStep | ScalerStep | MinMaxScalerStep | RobustScalerStep | MaxAbsScalerStep | OneHotEncoderStep | OrdinalEncoderStep | ColumnSelectorStep

type StepState = AtomicStepState | ColumnTransformerStep


class AtomicStep {
  kind string // "simple_imputer" | "standard_scaler" | "min_max_scaler" | "robust_scaler" | "max_abs_scaler" | "one_hot_encoder" | "ordinal_encoder" | "column_selector"
  n_features_in int
  n_features_out int
  state AtomicStepState
}


class ColumnTransformerBranch {
  name string
  columns int[]
  mode string // "drop" | "passthrough" | "pipeline"
  steps AtomicStep[]
}


class ColumnTransformerStep {
  branches ColumnTransformerBranch[]
  remainder string // "drop" | "passthrough"
  remainder_columns int[] // resolved to explicit indices at export time
}


class PipelineStep {
  kind string // "simple_imputer" | "standard_scaler" | "min_max_scaler" | "robust_scaler" | "max_abs_scaler" | "one_hot_encoder" | "ordinal_encoder" | "column_selector" | "column_transformer"
  n_features_in int
  n_features_out int
  state StepState
}


class PipelineEstimator {
  kind string // "linear" | "logistic_binary" | "logistic_multinomial" | "decision_tree_classifier" | "random_forest_classifier" | "decision_tree_regressor" | "random_forest_regressor" | "gradient_boosting_regressor" | "gradient_boosting_classifier" | "hist_gradient_boosting_regressor" | "hist_gradient_boosting_classifier"
  n_features_in int
  state EstimatorState
}
