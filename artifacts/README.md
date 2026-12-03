# Scikit-learn fitted artifact contract

The training environment exports data only; BAML performs inference. No
pickle/joblib execution, optimizer, or training dependency in the runtime.

There is exactly one artifact format for the `0.x` project: the canonical
versionless pipeline contract with typed inference operators (no
`schema_version` field on the wire). All loaders, the CLI, the Shadow engine
and the Python exporter operate on it; exporter and packaged runtime ship
from the same revision, so artifacts and binaries are regenerated together.

## Supported scope

This is the complete `v0.4.0` matrix, validated against **scikit-learn 1.8.0**
by `check_export.py` (positive parity, rejection cases and oracle fixtures, run
in the `imported-inference` CI job) and by the negative conformance catalog
below; `experiments/standalone/run.sh` smoke-runs the packed binary on the
committed `examples/tabular_shadow/` artifacts plus boosting and
regression-forest fixtures on all qualified platforms.

- Any `sklearn.pipeline.Pipeline` with `0..N` supported preprocessing steps
  followed by one supported terminal estimator.
- Preprocessing: `SimpleImputer` (numeric `mean`/`median`/`most_frequent`/`constant`
  on finite float64 statistics, or categorical `most_frequent`/`constant` string
  fills), numeric affine scalers — `StandardScaler` (with `with_mean`/`with_std`
  flags kept explicit in the wire state; an omitted mean/scale normalizes to
  `0.0`/`1.0`, and `Adaptive` `extreme_zscore` aggregates only
  `with_mean && with_std` scalers), `MinMaxScaler` (exact `x * scale_ + min_`,
  optional `clip` bounded by `feature_range`), `RobustScaler`
  (`with_centering`/`with_scaling` flags), `MaxAbsScaler` (`x / scale_`, `clip=False`) —
  all rejecting categorical input and nonpositive/non-finite scales — dense
  `OneHotEncoder` (string or signed-integer
  categories, `handle_unknown` `error`/`ignore`, `drop` `null`/`first`/`if_binary`),
  dense `OrdinalEncoder` (per-column string or exact-float64-range integer
  categories plus a `has_missing_category` flag, `handle_unknown`
  `error`/`use_encoded_value` with a finite
  integer `unknown_value`, `encoded_missing_value` default `NaN` or a finite
  sentinel; `infrequent_categories`/`min_frequency`/`max_categories`,
  non-`float64` dtypes, non-finite sentinels and duplicate categories
  are rejected (an empty category list is valid only with
  `has_missing_category`, i.e. an all-NaN training column); a `NaN` training
  category is flagged by `has_missing_category`
  and covered by `encoded_missing_value`, while a missing cell without a
  fitted NaN category is an unseen category — error or `unknown_value` —
  exactly like scikit-learn 1.8.0),
  column-mask selectors `VarianceThreshold`/`SelectKBest` exported as a single
  `column_selector` operator (`state: { indices }`, strictly ascending,
  in-bounds, non-empty; works on both batch tracks and inside transformer
  branches, and propagates the selected column kinds), and `ColumnTransformer`
  (named branches over explicit column indices with
  `drop`/`passthrough`/sub-pipelines or a bare supported preprocessor, resolved
  `remainder`; sparse outputs, `transformer_weights`, nested transformers and
  callable selectors are rejected).
- Terminal estimators: single-output linear regression under the canonical
  `linear` operator — `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`,
  `SGDRegressor`, `HuberRegressor`, `LinearSVR` (multi-output, sparse or
  non-finite weights are rejected); `LogisticRegression` with sorted unique
  classes (`int[]` signed, or `string[]` strictly ascending lexicographically;
  binary sigmoid, one coefficient row, or multinomial softmax, one row per
  class; OvR/liblinear and legacy explicit binary
  multinomial semantics are rejected); `SGDClassifier(loss="log_loss")`
  reusing the logistic operators with integer classes only (binary sigmoid or
  multinomial softmax of the
  decision scores; other losses, non-converged fits, sparse weights and
  non-integer classes are rejected — note sklearn 1.8.0 multiclass
  `predict_proba` is OvR-normalized while the artifact emits the softmax, so
  labels match exactly and probabilities follow the operator contract);
  `DecisionTreeClassifier`; `RandomForestClassifier` and
  `ExtraTreesClassifier` under the `random_forest_classifier` operator
  (arithmetic-mean leaf probabilities in estimator order); single-output
  `DecisionTreeRegressor` under the `decision_tree_regressor` operator and
  `RandomForestRegressor` / `ExtraTreesRegressor` under the
  `random_forest_regressor` operator (flat node arrays with a scalar finite
  leaf `value`, the same binary32 threshold rounding, and a sequential
  arithmetic mean of per-tree leaf values in estimator order; multi-output
  trees/forests and non-finite leaves are rejected, `predict` returns values
  and `predict-proba` is rejected on regression kinds); gradient boosting:
  `GradientBoostingRegressor` (`gradient_boosting_regressor`, `init` holds the
  constant raw prior, one regression tree per `stages` entry) and
  `GradientBoostingClassifier` (`gradient_boosting_classifier`, binary with 1
  tree per stage + stable sigmoid, multiclass with K trees per stage + stable
  softmax; only `loss="squared_error"` / `loss="log_loss"`, provably constant
  priors only — `"zero"`, an exact-type `DummyRegressor`, or an exact-type
  `DummyClassifier` with a constant `predict_proba` strategy
  (`prior`/`most_frequent`/`constant`/`uniform`; `stratified` and subclasses
  are rejected, and the prior is cross-checked on two probe rows), finite
  positive `learning_rate`, single-output; per-stage cumulative raw scores are
  captured in `Full`); histogram gradient boosting: `HistGradientBoostingRegressor`
  (`hist_gradient_boosting_regressor`, `baseline` constant + per-stage hist
  trees) and `HistGradientBoostingClassifier`
  (`hist_gradient_boosting_classifier`, binary 1 tree/stage + stable sigmoid,
  multiclass K trees/stage + softmax). Hist nodes keep float64 `threshold`
  (no binary32 cast) and per-node `missing_go_to_left` NaN routing, so
  0-step/imputer-free pipelines accept raw NaN cells natively (the pipeline
  gate exempts hist kinds; `Adaptive` `missing_input` still fires on raw null
  cells). Only `squared_error` / `log_loss`; native categorical splits and
  interaction constraints are rejected). All classifier kinds
  (`LogisticRegression`, `SGDClassifier(loss="log_loss")`,
  `DecisionTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`,
  `GradientBoostingClassifier`, `HistGradientBoostingClassifier`) accept
  sorted unique `int[]` or `string[]` class
  labels; mixed-type, duplicate, unsorted, empty, boolean/float class arrays
  are rejected at export and load. `BatchOutput`/`ShadowOutput` keep
  `schema_version = 1` and emit `classes`/`predictions` as `int[]` for
  integer-class models and `string[]` for string-class models;
  `predict-proba` stays `float[][]` in `classes` order.
- Only sklearn 1.8.0 is presently used for independent fixtures. Other
  versions require compatibility validation. Unsupported variants must be
  rejected, not silently approximated.

The JSON envelope carries provenance (`source`, `source_version`, `model_id`),
ordered feature names, per-column `input_kinds` (`numeric`|`categorical`), an
ordered `steps` list and one terminal `estimator`. Every step and the estimator
is a typed operator: a `kind` tag, explicit `n_features_in`/`n_features_out`, and
an operation-specific `state` payload (`SimpleImputerStep`/`ScalerStep`/
`MinMaxScalerStep`/`RobustScalerStep`/`MaxAbsScalerStep`/`OneHotEncoderStep`/
`OrdinalEncoderStep`/`ColumnSelectorStep`/`ColumnTransformerStep` for steps; `LinearState`/
`LogisticState`/`TreeState`/`ForestState` for the estimator) instead of
optional-field bags. Wire field sets are exact: unknown or missing fields,
unknown kinds and `kind`/`state` mismatches are rejected at load. Column
transformer branch steps use the non-recursive atomic step type, so a nested
`ColumnTransformer` is rejected by type construction as well as validation.
All parameters must be finite. Batch rows are
`(float | string | null)[][]` validated per column. For binary logits, a single
score z maps to [0,z] so softmax gives sigmoid. Imported labels use decision
scores, not rounded probabilities; ties select the first class. Overflow is
rejected. Numerical equivalence uses tolerances, not bitwise equality across
backends.

model_id is an exporter SHA256 of sorted compact JSON without model_id.
It is provenance, not a signature; the loader currently validates nonempty
identity, not the digest or origin. Feature names passed to the prediction
API must equal artifact order; the caller must correctly associate values
with names. Loading and validation are separate from inference. Prefer
`LoadPipelineModel` / `PreparePipelineModel`: decode, validate and normalize
once, then reuse the handle's `predict` / `predict_proba` methods for each
request. Invalid artifacts fail during preparation, not during the first
prediction. Feature order, input shape, non-finite inputs and arithmetic
overflow remain checked per request.

BAML classes and arrays are mutable reference values. The factories decode
fresh data and return closures owning the validated state; no captured model
parameters, pipeline, or feature arrays are returned. The callable fields of
the returned handle can themselves be reassigned, but do not expose captured
arrays. This is API-level isolation, not a language-wide immutable type or
security boundary: internal trusted helpers are not supported public APIs.
Handles are live within a single BAML engine execution; cross-process
persistence and host SDKs are not provided. The standalone executable loads
one model per batch job.

## Exporter

The exporter is the `baml_ml_export/` package (`pipeline.py` canonical export,
`registry.py` dispatch tables, `type_inference.py` input-kind inference,
`preprocessors.py`, `estimators.py`, `common.py`), re-exported by the
`export_sklearn.py` facade. The sole export API is
`export_artifact(pipeline, features, input_kinds=None)` (or
`write_artifact_json(pipeline, features, path, input_kinds=None)`); when
`input_kinds` is omitted, the exporter infers kinds while columns still map to
the raw inputs, then validates their propagation across the full preprocessing
chain. Each executed step emits a semantic span tagged with
`baml_ml.step_index`/`baml_ml.step_kind` and redacted fitted state
(`ObservedImputeStep`, `ObservedScaleStep`, `ObservedOneHotEncode`,
`ObservedOrdinalEncode`, `ObservedColumnTransformer` with
`ObservedColumnTransformerBranch` children);
classifier forests emit `ObservedForestTraversal`, regression trees/forests
emit `ObservedTreeRegression` / `ObservedForestRegression` (per-row leaf IDs
and per-tree leaf values in `Full`), gradient boosting emits
`ObservedGradientBoostingRegression` / `ObservedGradientBoostingClassification`
(one batch span per ensemble, per-row per-stage cumulative raw scores in `Full`),
hist gradient boosting emits `ObservedHistGradientBoostingRegression` /
`ObservedHistGradientBoostingClassification` (same single-batch shape). `Adaptive` fires `missing_input` on
null numeric or categorical cells and skips `extreme_zscore` without a scaler
step. `BatchOutput` (`schema_version = 1`) and `ShadowOutput` are unchanged wire
contracts. See the
[ADR](../docs/architecture/flexible-pipelines-and-forests.md). Committed parity
fixtures and the sklearn 1.8.0 oracle live in `artifacts/fixtures/` and
`artifacts/fixtures/v3/` (regenerate everything with
`python artifacts/generate_fixtures.py artifacts/fixtures`).

## Negative conformance catalog

`artifacts/conformance/invalid_mutations.json` is the declarative catalog of
invalid artifact mutations: one JSON file per mutation under
`artifacts/conformance/mutations/` (plus a synthetic valid canonical base
under `artifacts/conformance/bases/`), each with the error substring the
loader must produce. `baml_src/tests/conformance_test.baml`
asserts that every base validates clean and loads, and that every mutation is
rejected both by the static validator and at load/prepare time. Regenerate
with `python3 artifacts/conformance/generate.py`. Non-finite floats have no
JSON form, so those mutations are exercised in memory in the test file.

## Export and run

In the sklearn training environment, import the `export_sklearn` facade and
call the canonical API: `write_artifact_json(fitted_pipeline, feature_names,
output_path)`, or `export_artifact(...)` for the in-memory dict.

A minimal end-to-end use of this API lives in
[`examples/tabular_shadow/train_and_export.py`](../examples/tabular_shadow/train_and_export.py)
(sklearn 1.8.0, seeded): it trains a heterogeneous cross-family pair —
`ColumnTransformer` (imputer + scaler on numeric, imputer + encoder on
categorical) feeding `LogisticRegression` as champion and
`GradientBoostingClassifier` as challenger, with string class labels — exports
both with `write_artifact_json` into data-only `champion.json` /
`challenger.json`, and writes a curated `batch.json` whose expected triggers
(`label_disagreement`, `missing_input`, `extreme_zscore`) are asserted against
a Python mirror of the default `AdaptivePolicy` before anything is written.
The packed binary runs the pair through `shadow`; see the
[demo README](../examples/tabular_shadow/README.md).

To regenerate independent references (manual):

```sh
python -m pip install scikit-learn==1.8.0
python artifacts/generate_fixtures.py /tmp/generated-artifacts
python artifacts/check_export.py /tmp/generated-artifacts
```

The committed fixtures use seed 42, 80/20 split (stratified for classification),
one missing training cell and two held-out rows (one missing, one complete).
References were independently computed on sklearn 1.8.0; CI regenerates
them through the actual exporter and compares numerical values. The native
tests read the committed JSON files and compare prediction values. The trace
probe checks intermediate values, model identity, hierarchy and predictions
for all three cases against independent references.

From the repository root, the preferred API is:

```baml
let model = LoadPipelineModel("artifacts/fixtures/iris.json");
let names = ["sepal length (cm)","sepal width (cm)","petal length (cm)","petal width (cm)"];
let single = model.predict_proba(NumericCells([[5.1,3.5,1.4,0.2]]), names);
let batch = model.predict_proba(NumericCells([[5.1,3.5,1.4,0.2],[6.1,3.0,4.9,1.8]]), names);
let labels = model.predict(NumericCells([[5.1,3.5,1.4,0.2]]), names);
```

Native example probes: ImportedIrisProbe, ImportedDiabetesProbe,
ImportedBinaryProbe.

```sh
"$BAML_CLI" test --max-concurrency 1 --test-timeout 5m
bash experiments/imported_inference/run.sh /tmp/imported-inference
```

The repeated-call profiler check requires one decode, artifact validation and
conversion for three predictions in the same execution. This is a lifecycle
test, not a performance benchmark.

## Observation policy

The loaded model API defaults to metadata-only semantic spans. Pass
`observation = ObservationMode.Full` when numerical payload capture is
appropriate or `ObservationMode.Timing` for aggregate profiling. See the
[native observation contract](../docs/architecture/observation-contract.md)
for precise span names, error semantics, model correlation and privacy
limitations.
