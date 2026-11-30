# ADR: flexible pipelines (versionless typed operators) and random forests

Status: accepted, 2026-11-27; made the sole artifact format by #93; converted
to the versionless typed-operator contract by #94. Implements #73, #74, #75
and #76 (re-landing the reverted #72 RandomForestClassifier work as a pipeline
terminal estimator), superseding the rigid three-step
`SimpleImputer -> StandardScaler -> Estimator` restriction of the retired
schema 1 & 2 artifacts.

## Decision

Introduce the canonical versionless data-only artifact for arbitrary-length
sequential pipelines. Every step and the terminal estimator is a typed
operator: a `kind` tag plus an operation-specific `state` payload (no
`schema_version`, no optional-field bags); wire field sets are exact and
`kind`/`state` mismatches are rejected at load:

```
features: string[]                 // ordered input columns
input_kinds: string[]              // per column "numeric" | "categorical"
steps: [                           // 0..N typed operator steps, ordered
  { kind: "simple_imputer", n_features_in, n_features_out,
    state: { strategy, value_kind, statistics, fill_strings } }
  { kind: "standard_scaler", n_features_in, n_features_out, state: { means, scales } }
  { kind: "one_hot_encoder", n_features_in, n_features_out,
    state: { columns: [{ kind: "string"|"integer", strings, ints }], handle_unknown, drop } }
  { kind: "ordinal_encoder", n_features_in, n_features_out,
    state: { columns: [{ kind: "string"|"integer", strings, ints, has_missing_category }], handle_unknown, unknown_value, encoded_missing_value } }
  { kind: "column_transformer", n_features_in, n_features_out,
    state: { branches: [{ name, columns, mode, steps: [AtomicStep] }], remainder, remainder_columns } }
]
estimator: { kind, n_features_in, state }   // state: LinearState | LogisticState | TreeState | ForestState | TreeRegressorWireState | ForestRegressorWireState | GBRegressorWireState | GBClassifierWireState | HistGBRegressorWireState | HistGBClassifierWireState
```

Branch `steps` are atomic (`AtomicStep`: imputer/scalers/one-hot/ordinal/selector only), so a
nested `ColumnTransformer` is rejected by type construction in addition to
validation.

- Estimator kinds: `linear`, `logistic_binary`, `logistic_multinomial`,
  `decision_tree_classifier`, `random_forest_classifier`,
  `decision_tree_regressor`, `random_forest_regressor`,
  `gradient_boosting_regressor`, `gradient_boosting_classifier`,
  `hist_gradient_boosting_regressor`, `hist_gradient_boosting_classifier`.
- Heterogeneous batch rows are `(float | string | null)[][]`, decoded into a
  unified cell matrix and validated per column kind at request time
  (`InferenceFailure { stage: "input_validation" }` on type mismatch,
  non-finite float, wrong order/count). Numeric-only JSON batches use the
  `DenseFloat` track end to end (NaN = missing).
- The per-step `n_features_in -> n_features_out` chain (including the terminal
  estimator) is validated once at prepare/load time; column kinds are tracked
  statically through the chain and the terminal estimator input must be all
  numeric, so a string can never reach an estimator.
- Ordinal encoding: a missing cell maps to `encoded_missing_value` only when
  the column's `has_missing_category` flag is set (NaN was a fitted category);
  otherwise the cell is an unseen category and follows `handle_unknown` —
  matching scikit-learn 1.8.0 exactly in both cases.
- RandomForestClassifier reuses the validated binary32 tree core:
  features are rounded to float32 once per row, `predict_proba` is the
  arithmetic mean of per-tree leaf probabilities accumulated in estimator
  order (bit-exact against sklearn 1.8.0 sequential accumulation in estimator
  order for the default `n_jobs=1`; parallel accumulation can reorder the
  floating-point sum, so this is not a cross-backend bitwise guarantee),
  `predict` is the argmax with first-class tie breaking.
- Regression trees/forests (`decision_tree_regressor`,
  `random_forest_regressor`) reuse the same validated binary32 tree core
  with flat nodes carrying a scalar finite leaf `value` (leaves are
  `feature=-2, threshold=-2.0`); `predict` returns the leaf value (tree) or
  the sequential arithmetic mean of per-tree leaf values in estimator order
  (forest), bit-exact against sklearn 1.8.0 `n_jobs=1`; `predict-proba` is
  rejected on regression kinds. Per-row leaf IDs and per-tree leaf values
  are captured in `Full` for lot 3.
- Gradient boosting (`gradient_boosting_regressor`,
  `gradient_boosting_classifier`): raw score = constant prior `init` +
  `learning_rate` * sum of per-stage regression-tree leaf values, accumulated
  sequentially in stage order on binary32-rounded rows (sklearn 1.8.0
  `predict_stages`); binary classification applies a stable sigmoid
  (`[0, z]` softmax, label = `classes[1]` iff raw > 0), multiclass a stable
  softmax over the K per-class raw scores. `Full` captures per-row cumulative
  raw scores after each stage in a single batch span — no per-stage spans.
- Histogram gradient boosting (`hist_gradient_boosting_regressor`,
  `hist_gradient_boosting_classifier`): same stage accumulation from a
  constant `baseline`, but hist nodes compare float64 `num_threshold` with
  exact `<=` branching (no binary32 cast) and route NaN per node via
  `missing_go_to_left`; the pipeline gate lets raw NaN reach hist estimators
  directly (no imputer needed) while `Adaptive` `missing_input` still fires
  on raw null cells. `Full` captures per-row cumulative raw scores after each
  stage in a single batch span.

## Strict rejection over approximation

Unsupported variants are rejected at export or load, never approximated:
extended imputer configurations outside `NaN`/`add_indicator=false`, sparse
one-hot/column-transformer outputs, `min_frequency`/`max_categories`/
`infrequent_if_exist` grouping, non-`error`/`ignore` `handle_unknown`, drop
other than `null`/`first`/`if_binary`, ordinal `handle_unknown` other than
`error`/`use_encoded_value`, non-finite or non-integer ordinal `unknown_value`,
non-finite ordinal `encoded_missing_value`, empty/duplicate/non-integral ordinal
categories, `transformer_weights`, nested column
transformers, callable/regex column selectors, arbitrary
`FunctionTransformer` branches, multi-output forests, multi-output regression trees/forests and non-finite
regression leaf values, unsupported boosting losses (only `squared_error` /
`log_loss`), non-provably-constant `init` estimators (only `"zero"`, an
exact-type `DummyRegressor`, or an exact-type `DummyClassifier` with a constant
`predict_proba` strategy — `stratified` and subclasses rejected, prior
cross-checked on two probe rows), non-positive or
non-finite `learning_rate`, boosting stage trees whose dimensions or tree
count disagree with the prior, and non-finite accumulated raw scores,
native categorical hist splits (`is_categorical` nodes / categorical bin
maps), hist losses other than `squared_error`/`log_loss`, interaction
constraints, and non-finite hist baselines, mixed-type/boolean/float/unsorted/duplicate/empty class arrays (classifier `classes` are a homogeneous sorted-unique `int[]` or `string[]`),
OvR/liblinear logistic, scalers on categorical input, nonpositive/non-finite
affine scales, invalid `feature_range`/clip bounds, selector indices that are
empty/unsorted/out-of-bounds, and any dimension-chain mismatch. `StandardScaler`
`with_mean`/`with_std` and `RobustScaler` `with_centering`/`with_scaling` are
supported with explicit wire flags; `Adaptive` `extreme_zscore` aggregates only
centered+scaled `StandardScaler` outputs (`with_mean && with_std`). Supported
column masks are `VarianceThreshold`/`SelectKBest`, exported as one
`column_selector` operator with strictly ascending in-bounds indices. Column-transformer
rules enforced identically at export and load: `remainder_columns` must be
exactly the ordered ascending complement of the branch columns, branch modes
are read from the original `transformers` configuration (a fitted explicit
`'passthrough'` appears as an identity `FunctionTransformer` and must still
export as passthrough), and named column selectors resolve against the actual
output feature names propagated through the chain (`get_feature_names_out`),
never against the original input names. A one-hot column whose dropped
category leaves a zero-width block is valid (e.g. `drop="first"` on a
singleton category) as long as the total encoder output keeps at least one
column; an all-zero-width encoder is rejected.

## Observation contract for v3

Each executed preprocessing step emits its semantic span tagged with
`baml_ml.step_index` and `baml_ml.step_kind`, with fitted step state wrapped in
`@trace.redact`: `ObservedImputeStep`, `ObservedScaleStep`,
`ObservedOneHotEncode`, `ObservedOrdinalEncode`, and `ObservedColumnTransformer` with per-branch child
spans `ObservedColumnTransformerBranch` carrying `baml_ml.branch_name` (branch
sub-steps keep their step-tagged spans and inherit the branch metadata).
Terminal estimators reuse `ObservedLinear`, `ObservedDecisionScores` /
`ObservedSoftmax` / `ObservedLabels`, `ObservedTreeTraversal` and the single
batch span `ObservedForestTraversal`; regression trees/forests use
`ObservedTreeRegression` / `ObservedForestRegression` (per-row leaf IDs, and
per-tree leaf values for forests, in `Full`); gradient boosting uses
`ObservedGradientBoostingRegression` / `ObservedGradientBoostingClassification`
and `ObservedHistGradientBoostingRegression` /
`ObservedHistGradientBoostingClassification` (per-row per-stage cumulative
raw scores in `Full`). All modes (`Timing`, `Semantic`, `Full`,
`Adaptive`, `BAML_TELEMETRY=off`) and same-family `shadow` (matching
`estimator_kind`, ordered `features`, ordered `classes`; the artifact itself is
versionless) are supported. `Adaptive` fires `missing_input` on null
numeric or categorical cells and evaluates `extreme_zscore` on the per-row
maximum absolute z-score aggregated across every `standard_scaler` step and
branch execution, so the trigger never depends on branch execution order
(cleanly no-op when no scaler is present); `low_margin`, `label_disagreement`
and `score_delta` work unchanged on forest averaged probabilities. Failure stages:
`input_validation`, `imputation`, `standardization`, `one_hot_encoding`,
`ordinal_encoding`, `column_transform`, `linear_prediction`, `decision_scores`,
`softmax`, `tree_traversal`, `forest_traversal`.

## Evidence

- sklearn 1.8.0 parity fixtures + oracle: `artifacts/fixtures/v3/` (42
  artifacts covering 0/1/multi-step pipelines, all imputer strategies, OHE
  drop/handle_unknown variants, integer categories, ordinal encoder variants
  (string/integer categories, `error`/`use_encoded_value`, missing-value
  sentinel), heterogeneous
  ColumnTransformer pipelines, forests, plus chained-transformer named
  selectors, explicit passthrough branches, singleton-category drop blocks
  and multi-scaler z-score aggregation), regenerated in CI through the real
  exporter (`PipelineOracleProbe`).
- BTEL SQL verification: `experiments/heterogeneous_pipelines/run.sh`.
- Standalone offline smoke (3 platforms): `experiments/standalone/run.sh`.
- Measured storage/latency campaign: `experiments/heterogeneous_pipelines/evidence/report.json`.

## Consequences

- The legacy schema 1 & 2 artifacts, readers, loaders and exporters were
  removed by #93; #94 removed the artifact `schema_version` field and the
  step/estimator optional-field bags in favor of typed `kind` + `state`
  operators, and dropped `baml_ml.schema_version` from BTEL metadata.
  `BatchOutput` (`schema_version = 1`) and `ShadowOutput` wire contracts are
  unchanged.
- The execution engine is two-track: numeric-only artifacts keep the dense
  `float[][]` wire matrix (`NaN` = missing) on the `DenseFloat` track end to
  end; Full observation materializes a separate `Cell[][]` trace payload.
  Heterogeneous artifacts use `Cell[][]`
  and switch to `DenseFloat` at the first numeric-output boundary. A batch
  flagged `finite` after imputation/scaling skips later finiteness re-scans.
- `ShadowInput.rows` is `(float | string | null)[][]`.
