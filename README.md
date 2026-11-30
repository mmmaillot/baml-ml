# baml-ml

A hyperobservable inference runtime for models trained with scikit-learn, built in [BAML](https://boundaryml.com) (*the hyper-observable programming language*).

Export fitted pipelines as portable, data-only JSON artifacts; load and execute them natively in a standalone BAML executable. Reconstruct individual predictions from preprocessing to output using native SQL queries over local BTEL recordings. Training stays outside the runtime. No Python at inference time, no pickle, no LLMs, and no API keys required.

> **Observability should be a property of the runtime, not a responsibility of the developer.**

As generated code and model fleets grow, consistent runtime observation complements tests and code review. `baml-ml` tests this thesis on classical ML: semantic traces, parameter redaction (`@trace.redact`), selective row-level replay, and champion/challenger shadow diffs are built into the runtime with zero telemetry SDK or collector.

![Same scikit-learn model, two ways to serve it: a pickle + Python process + telemetry glue, versus a data-only JSON artifact run by one standalone baml-ml binary whose built-in traces answer "why this prediction?" with SQL](docs/assets/why-baml-ml.svg)

## Try it in 30 seconds

Download a prebuilt standalone executable from [GitHub Releases](https://github.com/mmmaillot/baml-ml/releases/latest) (`linux-x86_64`, `linux-arm64`, or `macos-arm64`) and run it on the committed fixtures:

```sh
cat <<'EOF' > batch.json
{
  "features": ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
  "rows": [[null, 3.0, 1.3, 0.2], [6.1, 3.0, 4.9, 1.8]]
}
EOF

# Adaptive mode: runs the batch in lightweight Semantic mode and replays only
# anomalous/uncertain rows (here row 0, with a missing sepal length) in Full.
./baml-ml predict \
  --model artifacts/fixtures/iris.json \
  --input batch.json \
  --operation predict-proba \
  --observation adaptive \
  --output-format json

# Shadow mode, cross-family: a LogisticRegression champion vs a
# GradientBoostingClassifier challenger on the same mixed numeric + categorical
# schema (examples/tabular_shadow/). Returns champion predictions on stdout and
# captures stage-by-stage Full traces for the disagreements/anomalies — here a
# real label_disagreement, a missing_input and an extreme_zscore in one run.
./baml-ml shadow \
  --champion examples/tabular_shadow/champion.json \
  --challenger examples/tabular_shadow/challenger.json \
  --input examples/tabular_shadow/batch.json \
  --output-format json
```

Real `shadow` output on stdout (champion predictions + compact audit summary;
see the [runnable demo](examples/tabular_shadow/README.md) for the full walkthrough):

```json
{
  "schema_version": 1,
  "operation": "predict",
  "estimator_kind": "logistic_binary",
  "challenger_estimator_kind": "gradient_boosting_classifier",
  "champion_model_id": "18ff776f827f765896b4f35f728b91a802761da20beb88dee73bb7c3d0068e35",
  "challenger_model_id": "0bc04f7bfe07b7f19b127ac63dc3705b7f9f6dd38259e6cbdd0d24f91f7d88b5",
  "classes": ["churn", "stay"],
  "predictions": ["stay", "churn", "churn", "stay", "stay", "stay", "stay"],
  "summary": {
    "total_rows": 7,
    "triggered_rows": 3,
    "escalated_rows": 3,
    "capped": false,
    "label_disagreements": 1,
    "max_score_delta": 0.4904050005788199,
    "triggers": {
      "missing_input": 1,
      "extreme_zscore": 1,
      "low_margin": 0,
      "label_disagreement": 1,
      "score_delta": 1,
      "tree_disagreement": 0
    },
    "challenger_ok": true,
    "challenger_error": null
  }
}
```

### What gets recorded for the flagged row

In the `predict` run above, row 0 has a missing sepal length, so it triggers `missing_input` and is replayed in `Full`. Each pipeline stage becomes its own span with its exact inputs and outputs (values below are from the committed Iris fixture used by that command):

![Anatomy of one prediction: input row with a missing value, mean imputation, standardization, linear scores, then softmax probabilities 0.822 / 0.178 / 0.000004, one span per stage](docs/assets/prediction-anatomy.svg)

Inspect stage-by-stage differences between champion and challenger directly from local BTEL recordings with `baml-cli local recordings query` — the runnable demo ships a ready-to-run query at [`examples/tabular_shadow/diff.sql`](examples/tabular_shadow/diff.sql) that also joins `ColumnTransformer` branch spans, and [`semantic-diff.sql`](experiments/adaptive_shadow/semantic-diff.sql) covers flat pipelines:

```sql
SELECT escalation.context_metadata['baml_ml.row_index'] AS row_index,
       stage.span_name AS stage,
       stage.context_metadata['baml_ml.shadow_role'] AS role,
       stage.context_metadata['baml_ml.model_id'] AS model_id,
       stage.input_args AS inputs,
       stage.output_value AS output
FROM spans stage
JOIN spans replay ON stage.parent_span_id = replay.span_id
JOIN spans escalation ON replay.parent_span_id = escalation.span_id
WHERE escalation.span_name = 'user.ShadowEscalatedRow'
  AND replay.span_name = 'user.RunSelectiveModel'
  AND stage.span_name IN ('user.ObservedImputeStep', 'user.ObservedScaleStep',
      'user.ObservedLinear', 'user.ObservedDecisionScores', 'user.ObservedSoftmax',
      'user.ObservedLabels', 'user.ObservedTreeTraversal')
ORDER BY row_index, stage, role
```

## How native hyperobservability looks in BAML

Fitted model state is redacted declaratively on inference spans (`@trace.redact`) and captured once in `PipelineModelLoaded` (lazily in `Adaptive` and `shadow`). Policies switch cleanly via native `trace.Options` ([`baml_src/observability/policy.baml`](baml_src/observability/policy.baml)):

```baml
class TracePrivate<T> {
  value: T @trace.redact
}

function ObservationOptions(mode: ObservationMode) -> trace.Options {
  if (mode == ObservationMode.Full) { return trace.span(); }
  if (mode == ObservationMode.Semantic || mode == ObservationMode.Adaptive) { return trace.empty_span(); }
  trace.timing()
}

function ObservedLinear(x: float[][], state: TracePrivate<LinearRegressionModel>) -> NumArrayResult throws InferenceFailure {
  let r = LinearRegressionPredictCore(x, state.value, true, validated_state = true);
  if (!r.ok) { throw InferenceFailure { stage: "linear_prediction", message: r.error }; }
  r
}
```

## Supported scope (`v0.4.0`)

Validated against **scikit-learn 1.8.0** (the `v0.4.0` scope adds ordinal-encoded and string-labeled pipelines, regression trees/forests, gradient and histogram gradient boosting, cross-family shadow, the `tree_disagreement` trigger, and the runnable `examples/tabular_shadow/` demo; validated by the native test suite, the exporter parity checks, the negative conformance catalog, and the offline standalone matrix, which smoke-runs the demo on the packed binary — the committed latency/storage reports below remain the latest *measured performance* evidence and cover the commits they name):

- **Canonical pipeline artifact** ([ADR](docs/architecture/flexible-pipelines-and-forests.md)): one versionless data-only JSON contract with typed `kind` + `state` inference operators for arbitrary-length sequential pipelines (`0..N` steps + 1 estimator) over heterogeneous `(float | string | null)` batches — `SimpleImputer` (`mean`/`median`/`most_frequent`/`constant`, numeric or string), affine scalers (`StandardScaler` with `with_mean`/`with_std` flags, `MinMaxScaler` with optional `clip`, `RobustScaler`, `MaxAbsScaler`), column selectors (`VarianceThreshold`/`SelectKBest`), dense `OneHotEncoder`, `ColumnTransformer` with named branches, and terminal linear regressors (`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor`, `HuberRegressor`, `LinearSVR`), `LogisticRegression` (binary sigmoid / multinomial softmax, sorted integer or string classes), `SGDClassifier(loss="log_loss")`, `DecisionTreeClassifier` (exact IEEE-754 `binary32` ties-to-even threshold rounding, visited paths and leaves in `Full`), `RandomForestClassifier` or `ExtraTreesClassifier` (bit-exact sklearn probability averaging), and single-output regression trees/forests: `DecisionTreeRegressor` (`decision_tree_regressor`, flat nodes with a scalar finite leaf `value`, same binary32 rounding), `RandomForestRegressor` or `ExtraTreesRegressor` (`random_forest_regressor`, arithmetic mean of per-tree leaf values in estimator order; regression kinds answer `predict` with values and reject `predict-proba`), and gradient boosting: `GradientBoostingRegressor` (`gradient_boosting_regressor`) and `GradientBoostingClassifier` (`gradient_boosting_classifier`, binary stable sigmoid / multiclass softmax over per-stage raw scores, provably constant priors only — `"zero"`, exact-type `DummyRegressor`, or exact-type `DummyClassifier` with a constant `predict_proba` strategy (`stratified`/subclasses rejected) — `loss="squared_error"`/`"log_loss"` only; per-stage cumulative raw scores captured in `Full`), and histogram gradient boosting: `HistGradientBoostingRegressor` / `HistGradientBoostingClassifier` (`hist_gradient_boosting_*`, float64 thresholds with native per-node NaN routing via `missing_go_to_left` — no `SimpleImputer` needed; native categorical splits, other losses and interaction constraints rejected). Classifier outputs carry `classes`/`predictions` as `int[]` or `string[]` matching the fitted labels. Per-step `baml_ml.step_index`/`baml_ml.step_kind` and branch spans, strict input validation.
- **Observation modes**: `Semantic` (default metadata-only spans), `Timing` (aggregate profiler), `Full` (all stage payloads + one-time model snapshot), `Adaptive` (selective row-level `Full` replay with lazy snapshot and `max_escalated_rows` cap), and `BAML_TELEMETRY=off`.
- **Standalone CLI**: `predict` and `shadow` (same-task cross-family champion/challenger comparison — any two classifiers with matching ordered classes, or any two regressors — with challenger inference-failure isolation), plus the self-contained runnable demo in [`examples/tabular_shadow/`](examples/tabular_shadow/README.md) (heterogeneous `ColumnTransformer` champion vs challenger, curated batch with real `label_disagreement`/`missing_input`/`extreme_zscore`, ready-to-run `diff.sql`), smoke-tested by `experiments/standalone/run.sh` on Linux x86-64, Linux ARM64 and macOS ARM64.

See the [architecture overview](docs/architecture/OVERVIEW.md) (five unidirectional layers, invariants, extension playbooks), the [artifact contract](artifacts/README.md) (canonical sklearn exporter API: `export_artifact` / `write_artifact_json` from `artifacts/export_sklearn.py`), the [tree inference ADR](docs/architecture/tree-inference.md), [flexible pipelines & forests ADR](docs/architecture/flexible-pipelines-and-forests.md), [observation contract v1](docs/architecture/observation-contract.md), and [adaptive & shadow ADR](docs/architecture/adaptive-shadow-observation.md) for exact restrictions and export instructions. Unsupported variants are explicitly rejected rather than silently approximated.

## Benchmarks

### Batch and edge latency vs scikit-learn

![End-to-end latency when each batch launches a fresh process: baml-ml 32–65 ms with telemetry off vs about 895 ms for Python + scikit-learn](docs/assets/cold-start-latency.svg)

Median latency on a MacBook Pro (Apple M1 Pro, 32 GB), using the same fitted Iris multinomial model and identical JSON batches for `predict-proba` (15 measured runs after warmup).

| Measurement | 1 row | 128 rows | 4,096 rows |
|---|---:|---:|---:|
| BAML process, telemetry off | 32.0 ms | 33.2 ms | 64.7 ms |
| BAML process, default semantic mode | 110.6 ms | 111.7 ms | 148.9 ms |
| Python process, scikit-learn | 898.3 ms | 895.0 ms | 895.4 ms |
| BAML loaded model, telemetry off | 0.009 ms | 0.739 ms | 23.388 ms |
| scikit-learn loaded model | 0.386 ms | 0.406 ms | 0.728 ms |

Process timings include startup, model loading, JSON I/O, and shutdown. Loaded timings cover inference after loading and decoding. When each batch launches a process, BAML finished **6× to 28× faster** than Python + scikit-learn with half the peak RSS. With both models already loaded in memory, BAML was faster at 1 row and scikit-learn was faster at 128 and 4,096 rows. See the [full standalone benchmark report](experiments/standalone_benchmark/m1-pro-2026-11-27.md).

### Selective observability storage vs latency trade-off

![Adaptive observation on a real 4,096-row batch: only the 52 rows with a missing value are replayed in Full; trace storage drops from 1,078 kB to 172 kB](docs/assets/adaptive-observability.svg)

Median measurements on Apple M1 Pro for a packed 4,096-row Iris `predict-proba` batch (7 fresh processes per case after warmup; `max_escalated_rows = 64`):

| Batch | Mode | Replayed rows | BTEL bytes | CAS bytes | Peak RSS | Wall time |
|---|---|---:|---:|---:|---:|---:|
| healthy (0 anomalies) | `semantic` | 0 | 19,088 | 797 | 56.7 MiB | 151.7 ms |
| healthy (0 anomalies) | `adaptive` | 0 | 28,224 | 797 | 56.9 MiB | 159.1 ms |
| healthy (0 anomalies) | `full` | 0 | 19,395 | 833,271 | 70.4 MiB | 160.3 ms |
| sparse (52 NaNs, 1.27%) | `adaptive` | 52 | 55,672 | 116,621 | 58.3 MiB | 238.2 ms |
| sparse (52 NaNs, 1.27%) | `full` | 0 | 19,392 | 1,058,608 | 70.2 MiB | 159.1 ms |
| shifted (4,096 OOD, capped) | `adaptive` | 64 | 61,185 | 142,593 | 59.0 MiB | 258.2 ms |
| shifted (4,096 OOD, capped) | `shadow` | 64 | 101,987 | 252,158 | 64.9 MiB | 316.8 ms |

On the sparse 4,096-row batch, `Adaptive` used **84% fewer combined BTEL + CAS bytes** than `Full` (172 kB vs 1,078 kB) while keeping healthy batches payload-free (797 B CAS = `Semantic`). Replaying 52–64 individual rows adds ~80–100 ms because each replayed row emits its own stage spans; `max_escalated_rows` bounds both storage and latency. These M1 Pro figures cover the `v0.2.0` baseline ([M1 Pro report](experiments/adaptive_shadow/results/m1-pro-2026-11-27/report.md) and [SQL evidence](experiments/adaptive_shadow/results/m1-pro-2026-11-27/sql-evidence.json)); a post-refactor Linux x86-64 (Intel Xeon) rerun on the canonical versionless contract (#94) is in [xeon-linux-2026-11-28](experiments/adaptive_shadow/results/xeon-linux-2026-11-28/report.md).

## Standalone delivery

The standalone executable is packaged with `baml pack` (BAML 0.26.0) and offline-validated in CI across **Linux x86-64**, **Linux ARM64**, and **macOS ARM64**. Prebuilt checksummed archives are published on [GitHub Releases](https://github.com/mmmaillot/baml-ml/releases). See [standalone build and usage](experiments/standalone/README.md) and the [standalone-first ADR](docs/architecture/standalone-first.md).

## Run and validate from source

The native runtime is pinned to BAML 0.26.0. Follow the [installation and development instructions](docs/development.md):

```sh
export BAML_CLI=/absolute/path/to/baml-cli
"$BAML_CLI" check
"$BAML_CLI" test --max-concurrency 1 --test-timeout 5m
bash experiments/imported_inference/run.sh /tmp/imported-inference
bash experiments/native_ml_observability/run.sh /tmp/native-ml-observability
```

## Roadmap

1. Optional numerical acceleration only if measured inference profiles justify it ([#20](https://github.com/mmmaillot/baml-ml/issues/20), deferred).

Done: `RandomForestClassifier` native ensemble traversal with sklearn parity and semantic traces (#72), the arbitrary-length pipeline contract (#73), extended `SimpleImputer` strategies + dense `OneHotEncoder` (#74), `ColumnTransformer` on heterogeneous tabular inputs (#75), and end-to-end heterogeneous pipelines + forests with `Adaptive`/`shadow`, standalone smoke and ADR (#76); the single artifact format was unified by #93 and converted to versionless typed `kind` + `state` operators by #94 — see the [flexible pipelines & forests ADR](docs/architecture/flexible-pipelines-and-forests.md) and [heterogeneous pipelines evidence](experiments/heterogeneous_pipelines/README.md).

[Architecture decision](docs/architecture/inference-first.md).

## Historical checkpoint

The pre-cleanup project (native training, old SDKs, numerical backends, and earlier experiments) is preserved at [pre-inference-cleanup](https://github.com/mmmaillot/baml-ml/tree/pre-inference-cleanup), commit `d87488f68d7ebc4025a9c8199131c4468f0f4982`.

Experimental software. [Apache 2.0](LICENSE).
