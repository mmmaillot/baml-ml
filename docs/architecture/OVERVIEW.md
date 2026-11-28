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
    │            policy.baml, legacy_spans.baml, pipeline_spans.baml
    ▼
 contracts/      data-only JSON schemas + static validation, no tracing
    │            invariants.baml, legacy.baml (schema 1 & 2), pipeline.baml, pipeline_validation.baml (schema 3)
    ▼
 kernels/        pure math and tabular transforms, no tracing
                 primitives.baml, tabular.baml, imputer/scaler/one_hot/column_transformer,
                 linear.baml, logistic.baml, tree.baml, forest.baml, legacy_pipeline.baml

 tests/          all *_test.baml suites and CI probes (never packaged; staged out by stage_runtime.sh)
```

Dependencies point **strictly downward**: `surface` calls `runtime`, `runtime`
calls `observability` and `contracts`, `contracts` calls `kernels`, and
`kernels` calls only `kernels`. `kernels/` and `contracts/` are **trace-free**
(enforced by `scripts/check_architecture.py`). The sklearn exporter
(`artifacts/baml_ml_export/`, facade `artifacts/export_sklearn.py`) is a
separate Python-side producer of the same `contracts/` wire JSON — it never
runs inside the BAML runtime.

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
  (`check_architecture.py`). `schema_version` is wire-level JSON data only;
  versionless canonical APIs (`export_artifact`, `ExecutableModel`, …) are the
  norm, with old names kept only as explicit backward-compatible aliases.
- **Size and layering limits**: non-test `.baml` files are ≤ 300 lines and sit
  in exactly one declared layer; `tests/` exists only at the top level.
- **Two-track tabular batches**: `kernels/tabular.baml` carries data as
  `TabularBatch` (`MixedCells` | `DenseFloat`); the one-hot encoder is the
  transition boundary to dense, and numeric-only paths stay zero-copy.

## 3. Extension playbooks

### How to add a Preprocessor

1. **Exporter** (`artifacts/baml_ml_export/`): add the sklearn exporter to
   `preprocessors.py` + one entry in `PREPROCESSOR_EXPORTERS` (via
   `registry.py`), add its input-kind requirement in `type_inference.py`
   (`_step_requirements`, and `BARE_BRANCH_TYPES` if usable bare in a
   `ColumnTransformer` branch), and extend `artifacts/check_export.py`
   (positive case, rejection cases, oracle fixture if numerical).
2. **Contract**: add the step kind to `contracts/pipeline.baml` /
   `pipeline_validation.baml` (fields, per-step `n_features_in/out` chain
   validation) and a mutation set to `artifacts/conformance/`.
3. **Kernel**: implement the pure transform in `kernels/` (trace-free), taking
   and returning `TabularBatch` when it sits inside a pipeline.
4. **Observability**: add the `Observed*Step` span in
   `observability/pipeline_spans.baml` with `@contract(btel-v1)` (new name —
   never reuse an existing one) and wire `baml_ml.step_index`/`step_kind`.
5. **Runtime**: call the kernel from the pipeline builder in
   `runtime/executable_model.baml`.
6. **Docs/tests**: update `docs/architecture/observation-contract.md`, the
   ADR, `artifacts/README.md`, add `tests/` coverage and a harness assertion
   under `experiments/`.

### How to add an Estimator

1. **Exporter**: add the sklearn exporter to `estimators.py` + one entry in
   `ESTIMATOR_EXPORTERS`; extend `check_export.py` and the oracle fixture
   generators (`artifacts/generate_v3_fixtures.py`).
2. **Contract**: extend the estimator schema in `contracts/pipeline.baml` /
   `pipeline_validation.baml` (or `legacy.baml` only if it must also appear in
   schema 1/2 — prefer schema 3 only) plus conformance mutations.
3. **Kernel**: new `kernels/<family>.baml`, trace-free, total-order float checks.
4. **Observability**: new `Observed*` span(s) with `@contract(btel-v1)`.
5. **Runtime**: an `ExecutableModel` builder in `runtime/executable_model.baml`
   + direct spans in `runtime/direct_spans.baml` (`PredictLoaded*`).
6. **Surface**: a `Load*` factory + handle methods in
   `surface/loaded_models.baml`; `predict`/`shadow` pick it up via
   `schema_version`/estimator-kind dispatch.
7. **Docs/tests**: ADR update, `artifacts/README.md`, `tests/` suites, harness
   evidence with sklearn parity.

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
`imported-inference` CI job (sklearn 1.8.0).
