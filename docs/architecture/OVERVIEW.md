# Architecture overview (living contributor guide)

Status: living document, kept current by every story that changes the shape of
the system. Target reading time: under 30 minutes. Decision records with
context and evidence live in the sibling ADRs (`inference-first.md`,
`standalone-first.md`, `tree-inference.md`, `flexible-pipelines-and-forests.md`,
`observation-contract.md`, `adaptive-shadow-observation.md`).

## 1. The five layers (unidirectional)

```
 surface/        public handles + CLI entry points (@public-api: predict, shadow, RunBatch, RunShadow)
    │            loaded_models.baml, adaptive_handles.baml, cli.baml
    ▼
 runtime/        one execution engine (ExecutableModel), direct spans, Adaptive/selective, shadow
    │            executable_model.baml, direct_spans.baml, selective.baml, adaptive.baml, triggers.baml, shadow.baml
    ▼
 observability/  ObservationMode policy + semantic stage spans (@contract(btel-v1), frozen names)
    │            policy.baml, estimator_spans.baml, pipeline_spans.baml
    ▼
 contracts/      data-only JSON schemas + static validation, no tracing
    │            invariants.baml, pipeline.baml, pipeline_validation.baml, artifact_wire.baml, estimator_wire.baml, estimator_validation.baml (canonical pipeline contract)
    ▼
 kernels/        pure math and tabular transforms, no tracing
                 primitives.baml, tabular.baml, imputer/scaler/affine/selector/one_hot/
                 ordinal/column_transformer, linear.baml, logistic.baml, tree.baml, forest.baml

 tests/          all *_test.baml suites and CI probes (never packaged; staged out by stage_runtime.sh)
```

Dependencies point **strictly downward**: `surface` calls `runtime`, `runtime`
calls `observability` and `contracts`, `contracts` calls `kernels`, and
`kernels` calls only `kernels`. `kernels/` and `contracts/` are **trace-free**
(enforced by `scripts/check_architecture.py`). The sklearn exporter
(`artifacts/baml_ml_export/`, facade `artifacts/export_sklearn.py`) is a
separate Python-side producer of the same `contracts/` wire JSON — it never
runs inside the BAML runtime. A self-contained runnable demo of the exporter +
packed runtime lives in
[`examples/tabular_shadow/`](../../examples/tabular_shadow/README.md)
(cross-family heterogeneous `shadow` with a curated disagreement batch,
smoke-tested by `experiments/standalone/run.sh`). Supported terminal estimators: linear
(`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor`,
`HuberRegressor`, `LinearSVR`), logistic (`LogisticRegression`,
`SGDClassifier(loss="log_loss")`), trees/forests (`DecisionTreeClassifier`,
`RandomForestClassifier`, `ExtraTreesClassifier`, and regression
`DecisionTreeRegressor`, `RandomForestRegressor`, `ExtraTreesRegressor`),
gradient boosting (`GradientBoostingRegressor`, `GradientBoostingClassifier`,
`HistGradientBoostingRegressor`, `HistGradientBoostingClassifier`);
exact scope and rejection
rules live in [artifacts/README.md](../../artifacts/README.md).

## 2. Non-negotiable invariants

- **Total-order float checks**: NaN is never detected with `x != x`; always use
  `IsNaN` / `IsFinite` (`kernels/primitives.baml`). Overflow and non-finite
  parameters are rejected, not clamped.
- **Closure isolation under reference mutability**: BAML classes/arrays are
  mutable by reference. Factories decode fresh data and return closures owning
  the validated state; loaded handles never expose captured fitted arrays or
  caller-mutable policies.
- **Frozen span ABI**: every `@contract(btel-v1)` span name is a wire format —
  renaming one breaks BTEL SQL consumers. `check_architecture.py` fails if a
  contract span or `@public-api` entry point disappears from the packageable
  sources or loses its annotation.
- **Strict rejection over silent approximation**: unsupported estimator
  variants, dimensions, dtypes, sparse outputs, callable selectors, non-finite
  values and schema mismatches raise explicit errors (see the negative
  conformance catalog `artifacts/conformance/invalid_mutations.json`).
- **No version suffixes in code names**: `_v<digit>` is banned in `baml_src/`
  file names and in `artifacts/baml_ml_export/` module names
  (`check_architecture.py`). The fitted artifact is versionless with typed
  `kind` + `state` operators; `schema_version` survives only as the
  `BatchOutput`/`ShadowOutput` wire field (`= 1`), never in module, type or
  file names. Versionless canonical APIs (`export_artifact`, `ExecutableModel`, …)
  are the norm.
- **Size and layering limits**: non-test `.baml` files are ≤ 300 lines and sit
  in exactly one declared layer; `tests/` exists only at the top level.
- **Two-track tabular batches**: `kernels/tabular.baml` carries data as
  `TabularBatch` (`MixedCells` or `DenseFloat`). Categorical slices stay mixed
  through imputation. Numeric steps and encoders produce dense batches, and
  terminal estimators use a dense batch directly. Numeric-only artifacts keep
  the dense `float[][]` matrix from the wire entry (`NumericExecutionInput`,
  NaN = missing) end to end, without Cell boxing; only heterogeneous artifacts
  materialize the cell matrix.

## 3. Extension playbooks

### How to add a Preprocessor

1. **Exporter** (`artifacts/baml_ml_export/`): add the sklearn exporter to
   `preprocessors.py` and register it in `PREPROCESSOR_EXPORTERS`. Add its
   input-kind requirement in `type_inference.py`
   (`_step_requirements`, and `BARE_BRANCH_TYPES` if usable bare in a
   `ColumnTransformer` branch), and extend `artifacts/check_export.py`
   (positive case, rejection cases, oracle fixture if numerical).
2. **Contract**: add the step kind to `contracts/pipeline.baml` /
   `pipeline_validation.baml` / `estimator_validation.baml` (fields, per-step `n_features_in/out` chain
   validation) and a mutation set to `artifacts/conformance/`.
3. **Kernel**: implement the pure transform in `kernels/` (trace-free), taking
   and returning `TabularBatch` when it sits inside a pipeline.
4. **Execution and observability**: dispatch the new kind in `RunOneStep`
   in `observability/pipeline_spans.baml`. Call the kernel through an
   `Observed*Step` span with `@contract(btel-v1)` and the existing step
   metadata.
5. **Docs/tests**: update `docs/architecture/observation-contract.md`, the
   ADR, `artifacts/README.md`, add `tests/` coverage and a harness assertion
   under `experiments/`.

### How to add an Estimator

1. **Exporter**: add an adapter to `estimators.py` and register it in
   `ESTIMATOR_EXPORTERS`. Reuse an existing kind when it represents the
   fitted state and prediction semantics. Add coverage in `check_export.py`
   and an oracle fixture in `artifacts/generate_fixtures.py`.
2. **New operations**: extend `contracts/pipeline.baml` and
   `estimator_validation.baml` / `estimator_wire.baml` with fitted-state validation. Add a trace-free
   kernel and conformance mutations.
3. **Execution and observability**: dispatch a new kind in
   `RunPipelineEstimator` in `observability/pipeline_spans.baml`, and put
   the kernel behind a dedicated `Observed*` span. The shared
   `ExecutablePipeline` and loaded pipeline handle serve direct, Adaptive
   and Shadow execution.
4. **Docs/tests**: update the contract and demonstrate sklearn parity in
   the native tests and relevant harnesses. The single-format migration is
   tracked in [#91](https://github.com/mmmaillot/baml-ml/issues/91), [#93](https://github.com/mmmaillot/baml-ml/issues/93) and [#94](https://github.com/mmmaillot/baml-ml/issues/94).

### How to add an Adaptive/Shadow trigger

1. Add the trigger predicate in `runtime/triggers.baml` (pure, total-order float
   checks) and the policy knob in `runtime/adaptive.baml`.
2. Emit the frozen-semantics spans (`EscalatedRow`, `AdaptiveSummary`,
   `Shadow*`) from `runtime/selective.baml` / `shadow.baml`; never rename
   existing `@contract(btel-v1)` spans.
3. Cover it in `baml_src/tests/adaptive_test.baml` / `shadow_test.baml` and in
   `experiments/native_ml_observability` / `experiments/adaptive_shadow`.
4. Update `docs/architecture/adaptive-shadow-observation.md` and
   `observation-contract.md`.

## 4. Where to verify

`python3 scripts/check_architecture.py`, `scripts/verify.sh --full`, and the
per-area harnesses under `experiments/` (see `docs/development.md`). The
sklearn exporter contract is checked by `artifacts/check_export.py` in the
`imported-inference` CI job (sklearn 1.8.0). The `standalone-package` CI job
(`experiments/standalone/run.sh`, Linux x86-64 / Linux ARM64 / macOS ARM64)
packs the binary offline and smoke-runs it on the reference models, the v3
heterogeneous/boosting/regression-forest fixtures, and the committed
[`examples/tabular_shadow/`](../../examples/tabular_shadow/README.md)
cross-family shadow demo (champion vs challenger with `label_disagreement`,
`missing_input` and `extreme_zscore` on the curated batch).
