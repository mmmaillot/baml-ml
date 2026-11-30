# Cross-family tabular shadow demo

A self-contained runnable example of heterogeneous **cross-family `shadow`**
inference: a linear champion compared against a gradient-boosting challenger
on the same mixed numeric + categorical input schema, with real disagreements
on a curated batch. All artifacts are data-only JSON exported from
scikit-learn 1.8.0; no pickle, no Python at inference time.

| File | Content |
|---|---|
| `train_and_export.py` | Reproducible training + export script (sklearn 1.8.0, seeded). |
| `champion.json` | Committed artifact: `ColumnTransformer(num: SimpleImputer + StandardScaler, cat: SimpleImputer(most_frequent) + OneHotEncoder) -> LogisticRegression`, string classes `["churn", "stay"]`. |
| `challenger.json` | Committed artifact: `ColumnTransformer(num: SimpleImputer + RobustScaler, cat: SimpleImputer(most_frequent) + OrdinalEncoder) -> GradientBoostingClassifier`, same features, `input_kinds` and classes (cross-family via the same-task shadow rule). |
| `batch.json` | Curated 7-row batch: 4 healthy rows, one `missing_input`, one `extreme_zscore`, one `label_disagreement` + `score_delta`. |
| `diff.sql` | Ready-to-run BTEL query diffing the escalated rows stage by stage across both roles. |

Regenerate everything (deterministic, sklearn 1.8.0 pinned):

```sh
python3 examples/tabular_shadow/train_and_export.py
```

The script re-exports `champion.json`, `challenger.json` and re-curates
`batch.json`, and asserts the expected trigger pattern against a Python mirror
of the default `AdaptivePolicy` before writing anything.

## Run the shadow comparison

With a prebuilt standalone binary from
[GitHub Releases](https://github.com/mmmaillot/baml-ml/releases/latest) (or one
packed with `baml pack`, see [experiments/standalone/README.md](../../experiments/standalone/README.md)),
from the repository root:

```sh
DEMO_HOME="$(mktemp -d)"
printf '[package]\nname = "tabular-shadow-demo"\n' > "$DEMO_HOME/baml.toml"

env HOME="$DEMO_HOME" BAML_TELEMETRY=medium ./baml-ml shadow \
  --champion examples/tabular_shadow/champion.json \
  --challenger examples/tabular_shadow/challenger.json \
  --input examples/tabular_shadow/batch.json \
  --output-format json | jq .
```

Real stdout (champion predictions + audit summary; `estimator_kind` is the
champion's, `challenger_estimator_kind` the challenger's):

```json
{
  "schema_version": 1,
  "operation": "predict",
  "estimator_kind": "logistic_binary",
  "challenger_estimator_kind": "gradient_boosting_classifier",
  "champion_model_id": "18ff776f827f765896b4f35f728b91a802761da20beb88dee73bb7c3d0068e35",
  "challenger_model_id": "0bc04f7bfe07b7f19b127ac63dc3705b7f9f6dd38259e6cbdd0d24f91f7d88b5",
  "classes": [
    "churn",
    "stay"
  ],
  "predictions": [
    "stay",
    "churn",
    "churn",
    "stay",
    "stay",
    "stay",
    "stay"
  ],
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

The curated batch (`batch.json`) and what each row triggers under the default
policy:

| Row | `tenure_months` | `monthly_charges` | `plan` | Trigger reasons | Champion | Challenger |
|---:|---:|---:|---|---|---|---|
| 0 | 48.1 | 44.9 | `"pro"` | — (healthy) | stay | stay |
| 1 | 18.6 | 112.1 | `"business"` | — (healthy) | churn | churn |
| 2 | 11.5 | 114.6 | `"business"` | — (healthy) | churn | churn |
| 3 | 33.0 | 52.7 | `"pro"` | — (healthy) | stay | stay |
| 4 | 48.0 | 44.0 | `null` | `missing_input` | stay | stay |
| 5 | 85.7 | 55.0 | `"free"` | `extreme_zscore` (z = 4.5 on `tenure_months`) | stay | stay |
| 6 | 12.2 | 57.6 | `"pro"` | `label_disagreement,score_delta` | stay | churn |

## Diff the escalated rows with SQL over BTEL recordings

The packed binary wrote its local recordings under `$DEMO_HOME/.baml/btel`.
Query them with the BAML CLI and the ready-to-run [`diff.sql`](diff.sql)
(joins every replayed stage span of both roles through its `RunSelectiveModel`
replay to the shared `ShadowEscalatedRow` span, including
`ColumnTransformer` branch steps):

```sh
"$BAML_CLI" local recordings query --project-dir "$DEMO_HOME" \
  --output-format json "$(cat examples/tabular_shadow/diff.sql)" > diff.json
# 39 row(s); complete; 1 recording(s), 1 file(s) indexed
```

Excerpt of the real result for row 6 (the disagreement; 13 stage/role pairs
per escalated row, 39 rows total — `inputs` column and long payloads
abbreviated here, regenerate with the command above for the full values):

| row_index | trigger_reasons | stage | role | branch_name | output |
|---:|---|---|---|---|---|
| 6 | label_disagreement,score_delta | ObservedScaleStep | champion | num | dense `[[-0.8226317241836384, 0.576949784458335]]` |
| 6 | label_disagreement,score_delta | ObservedOneHotEncode | champion | cat | dense `[[0.0, 0.0, 1.0]]` |
| 6 | label_disagreement,score_delta | ObservedDecisionScores | champion | None | `[[0.0, 0.6379747160115027]]` |
| 6 | label_disagreement,score_delta | ObservedLabels | champion | None | `{"ok":true,"value":["stay"],"error":""}` |
| 6 | label_disagreement,score_delta | ObservedRobustScaleStep | challenger | num | dense `[[-0.5934922681531684, 0.7454939384790367]]` |
| 6 | label_disagreement,score_delta | ObservedOrdinalEncode | challenger | cat | dense `[[2.0]]` |
| 6 | label_disagreement,score_delta | ObservedGradientBoostingClassification | challenger | None | `{"labels":["churn"],"probs":[[0.8361095015631591, 0.16389049843684084]],"stage_scores":[[[0.5063623066458711], …]]}` |

Row 6 reads end to end: both models impute/scale the same raw cells
(`[12.2, 57.6, "pro"]`), the champion's one-hot + standard-scaled features
give a logistic score of `0.638` → label `stay`, while the challenger's
ordinal + robust-scaled features drive the boosted raw score to `0.506…` →
probabilities `[0.836, 0.164]` → label `churn`. The `label_disagreement` and
`score_delta` triggers fire, the row is replayed in `Full` for both roles,
and the SQL diff above is the recorded evidence.

## Scope notes

- Cross-family shadow requires the same task (both classifiers or both
  regressors), identical ordered `features`/`input_kinds` and matching ordered
  `classes`; a classifier vs regressor pair is rejected
  (see [adaptive & shadow ADR](../../docs/architecture/adaptive-shadow-observation.md)).
- Triggers use the default `AdaptivePolicy` (`max_abs_z = 4.0` over the
  `StandardScaler` branch output, `min_proba_margin = 0.2`,
  `max_proba_delta = 0.15`); pass `--policy policy.json` to override.
- The standalone CI smoke-runs this exact example (plus boosting and
  regression-forest fixtures) on the packed binary across Linux x86-64,
  Linux ARM64 and macOS ARM64 — see
  [experiments/standalone/run.sh](../../experiments/standalone/run.sh).
