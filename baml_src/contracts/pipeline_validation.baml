// Static artifact/type-chain validation (no tracing) for the versionless
// typed-operator contract: kind resolution, kind/state agreement, fitted-state
// dimensions and the feature/column-kind chain. Exact wire field sets are
// checked separately in contracts/artifact_wire.baml.
// Shared invariants (provenance, feature names, classes, scaler and matrix
// finiteness) live in contracts/invariants.baml.

function PipelineEstimatorError(e: PipelineEstimator, n: int) -> string {
  if (e.n_features_in != n) { return "artifact: estimator input dimension mismatch"; }
  let st = e.state;
  if (e.kind == "linear") {
    if (!(st is LinearState)) { return "artifact: estimator kind/state mismatch"; }
    if (st.weights.length() != 1 || st.intercepts.length() != 1) { return "artifact: invalid linear dimensions"; }
    return FiniteMatrixParams(st.weights, st.intercepts, n);
  }
  if (e.kind == "logistic_binary") {
    if (!(st is LogisticState)) { return "artifact: estimator kind/state mismatch"; }
    if (ClassListLength(st.classes) != 2 || !SortedUniqueClassList(st.classes) || st.weights.length() != 1 || st.intercepts.length() != 1) { return "artifact: invalid binary dimensions"; }
    return FiniteMatrixParams(st.weights, st.intercepts, n);
  }
  if (e.kind == "logistic_multinomial") {
    if (!(st is LogisticState)) { return "artifact: estimator kind/state mismatch"; }
    if (!SortedUniqueClassListMin(st.classes, 3) || st.weights.length() != ClassListLength(st.classes) || st.intercepts.length() != ClassListLength(st.classes)) { return "artifact: invalid multinomial dimensions"; }
    return FiniteMatrixParams(st.weights, st.intercepts, n);
  }
  if (e.kind == "decision_tree_classifier") {
    if (!(st is TreeState)) { return "artifact: estimator kind/state mismatch"; }
    return TreeStateError(TreeClassifierState { n_features: n, classes: st.classes, nodes: st.nodes });
  }
  if (e.kind == "random_forest_classifier") {
    if (!(st is ForestState)) { return "artifact: estimator kind/state mismatch"; }
    return ForestStateError(ForestClassifierState { n_features: n, classes: st.classes, trees: st.trees });
  }
  if (e.kind == "decision_tree_regressor") {
    if (!(st is TreeRegressorWireState)) { return "artifact: estimator kind/state mismatch"; }
    return TreeRegressorStateError(TreeRegressorState { n_features: n, nodes: st.nodes });
  }
  if (e.kind == "random_forest_regressor") {
    if (!(st is ForestRegressorWireState)) { return "artifact: estimator kind/state mismatch"; }
    return ForestRegressorStateError(ForestRegressorState { n_features: n, trees: st.trees });
  }
  "artifact: unsupported estimator"
}


function BranchStepsError(steps: AtomicStep[], n_in: int, kinds: ColumnKind[]) -> string {
  let expected = n_in;
  let sub_kinds = kinds;
  for (let k = 0; k < steps.length(); k += 1) {
    let s = steps[k];
    if (s.state is ColumnTransformerStep) { return "artifact: nested column transformer"; }
    if (s.n_features_in != expected) { return "artifact: step input dimension mismatch"; }
    let err = StepError(s.kind, s.n_features_in, s.n_features_out, s.state, sub_kinds);
    if (err != "") { return err; }
    expected = s.n_features_out;
    if (s.kind == "one_hot_encoder" || s.kind == "ordinal_encoder") {
      sub_kinds = NumericColumnKinds(expected);
    }
    if (s.kind == "column_selector") {
      let sel = s.state;
      if (sel is ColumnSelectorStep) {
        let picked: ColumnKind[] = [];
        for (let c = 0; c < sel.indices.length(); c += 1) { picked.push(sub_kinds[sel.indices[c]]); }
        sub_kinds = picked;
      }
    }
  }
  for (let j = 0; j < sub_kinds.length(); j += 1) {
    if (sub_kinds[j] != ColumnKind.Numeric) { return "artifact: branch pipeline output is not numeric"; }
  }
  ""
}


function PipelineStepError(s: PipelineStep, n_in: int, kinds: ColumnKind[]) -> string {
  if (s.n_features_in != n_in) { return "artifact: step input dimension mismatch"; }
  StepError(s.kind, s.n_features_in, s.n_features_out, s.state, kinds)
}


// Kind resolution + kind/state agreement + per-kind fitted-state validation.

function StepError(kind: string, n_in: int, n_out: int, state: StepState, kinds: ColumnKind[]) -> string {
  if (kind == "simple_imputer") {
    if (!(state is SimpleImputerStep)) { return "artifact: step kind/state mismatch"; }
    let imp = state;
    if (imp.strategy != "mean" && imp.strategy != "median" && imp.strategy != "most_frequent" && imp.strategy != "constant") { return "artifact: unsupported imputer strategy"; }
    if (imp.value_kind == "numeric") {
      if (imp.statistics.length() != n_in || imp.fill_strings.length() != 0) { return "artifact: invalid imputer dimensions"; }
      for (let j = 0; j < n_in; j += 1) {
        if (!IsFinite(imp.statistics[j])) { return "artifact: non-finite imputer statistic"; }
        if (kinds[j] != ColumnKind.Numeric) { return "artifact: numeric imputer on categorical input"; }
      }
    } else if (imp.value_kind == "string") {
      if (imp.strategy == "mean" || imp.strategy == "median") { return "artifact: unsupported imputer strategy for string statistics"; }
      if (imp.statistics.length() != 0 || imp.fill_strings.length() != n_in) { return "artifact: invalid imputer dimensions"; }
      for (let j = 0; j < n_in; j += 1) {
        if (imp.fill_strings[j] == "") { return "artifact: empty imputer fill string"; }
        if (kinds[j] != ColumnKind.Categorical) { return "artifact: string imputer on numeric input"; }
      }
    } else {
      return "artifact: unsupported imputer value kind";
    }
    if (n_out != n_in) { return "artifact: imputer must preserve feature count"; }
    return "";
  }
  if (kind == "one_hot_encoder") {
    if (!(state is OneHotEncoderStep)) { return "artifact: step kind/state mismatch"; }
    let ohe = state;
    if (ohe.columns.length() != n_in) { return "artifact: invalid one-hot dimensions"; }
    if (ohe.handle_unknown != "error" && ohe.handle_unknown != "ignore") { return "artifact: unsupported one-hot handle_unknown"; }
    if (ohe.drop != null && ohe.drop != "first" && ohe.drop != "if_binary") { return "artifact: unsupported one-hot drop"; }
    let out = 0;
    for (let j = 0; j < n_in; j += 1) {
      let err = OneHotColumnError(ohe.columns[j]);
      if (err != "") { return err; }
      if (kinds[j] != ColumnKind.Categorical) { return "artifact: one-hot encoder on numeric input"; }
      let b = OneHotBlockSize(ohe.columns[j], ohe.drop);
      out = out + b;
    }
    // Individual blocks may be zero-width (dropped singleton category), but
    // the total encoder output must keep at least one column.
    if (out < 1) { return "artifact: one-hot output has zero width"; }
    if (n_out != out) { return "artifact: one-hot output dimension mismatch"; }
    return "";
  }
  if (kind == "ordinal_encoder") {
    if (!(state is OrdinalEncoderStep)) { return "artifact: step kind/state mismatch"; }
    let err = OrdinalEncoderStateError(state, n_in);
    if (err != "") { return err; }
    for (let j = 0; j < n_in; j += 1) { if (kinds[j] != ColumnKind.Categorical) { return "artifact: ordinal encoder on numeric input"; } }
    if (n_out != n_in) { return "artifact: ordinal encoder must preserve feature count"; }
    return "";
  }
  if (kind == "column_transformer") {
    if (!(state is ColumnTransformerStep)) { return "artifact: step kind/state mismatch"; }
    let ct = state;
    if (ct.remainder != "drop" && ct.remainder != "passthrough") { return "artifact: unsupported column transformer remainder"; }
    let used: bool[] = [];
    for (let j = 0; j < n_in; j += 1) { used.push(false); }
    let out = 0;
    for (let b = 0; b < ct.branches.length(); b += 1) {
      let branch = ct.branches[b];
      if (branch.name == "") { return "artifact: empty branch name"; }
      for (let b2 = 0; b2 < b; b2 += 1) {
        if (ct.branches[b2].name == branch.name) { return "artifact: duplicate branch name"; }
      }
      if (branch.mode != "drop" && branch.mode != "passthrough" && branch.mode != "pipeline") { return "artifact: unsupported branch mode"; }
      if (branch.columns.length() == 0) { return "artifact: branch has no columns"; }
      let sub_kinds: ColumnKind[] = [];
      for (let c = 0; c < branch.columns.length(); c += 1) {
        let col = branch.columns[c];
        if (col < 0 || col >= n_in || used[col]) { return "artifact: invalid or overlapping branch column"; }
        used[col] = true;
        sub_kinds.push(kinds[col]);
      }
      if (branch.mode == "drop") {
        if (branch.steps.length() != 0) { return "artifact: drop branch with steps"; }
      } else if (branch.mode == "passthrough") {
        if (branch.steps.length() != 0) { return "artifact: passthrough branch with steps"; }
        for (let j = 0; j < sub_kinds.length(); j += 1) {
          if (sub_kinds[j] != ColumnKind.Numeric) { return "artifact: passthrough branch on categorical input"; }
        }
        out = out + branch.columns.length();
      } else {
        if (branch.steps.length() == 0) { return "artifact: pipeline branch without steps"; }
        let err = BranchStepsError(branch.steps, branch.columns.length(), sub_kinds);
        if (err != "") { return err; }
        out = out + branch.steps[branch.steps.length() - 1].n_features_out;
      }
    }
    // The remainder must be exactly the ordered (ascending) complement of the
    // branch columns: no missing, extra, duplicated or out-of-range column.
    let complement: int[] = [];
    for (let j = 0; j < n_in; j += 1) {
      if (!used[j]) { complement.push(j); }
    }
    if (ct.remainder_columns.length() != complement.length()) { return "artifact: remainder columns are not the branch complement"; }
    for (let c = 0; c < complement.length(); c += 1) {
      if (ct.remainder_columns[c] != complement[c]) { return "artifact: remainder columns are not the ordered branch complement"; }
      if (ct.remainder == "passthrough" && kinds[complement[c]] != ColumnKind.Numeric) { return "artifact: passthrough remainder on categorical input"; }
    }
    if (ct.remainder == "passthrough") { out = out + ct.remainder_columns.length(); }
    if (n_out != out) { return "artifact: column transformer output dimension mismatch"; }
    return "";
  }
  if (kind == "standard_scaler") {
    if (!(state is ScalerStep)) { return "artifact: step kind/state mismatch"; }
    let sc = state;
    if (sc.means.length() != n_in || sc.scales.length() != n_in) { return "artifact: invalid scaler dimensions"; }
    for (let j = 0; j < n_in; j += 1) {
      if (!ScalerParamValid(sc.means[j], sc.scales[j])) { return "artifact: invalid scaler parameters"; }
      if (kinds[j] != ColumnKind.Numeric) { return "artifact: scaler on categorical input"; }
    }
    if (n_out != n_in) { return "artifact: scaler must preserve feature count"; }
    return "";
  }
  if (kind == "min_max_scaler") {
    if (!(state is MinMaxScalerStep)) { return "artifact: step kind/state mismatch"; }
    let sc = state;
    if (sc.scales.length() != n_in || sc.offsets.length() != n_in) { return "artifact: invalid scaler dimensions"; }
    if (!IsFinite(sc.clip_low) || !IsFinite(sc.clip_high) || sc.clip_low > sc.clip_high) { return "artifact: invalid scaler clip range"; }
    for (let j = 0; j < n_in; j += 1) {
      if (!IsFinite(sc.scales[j]) || sc.scales[j] <= 0.0 || !IsFinite(sc.offsets[j])) { return "artifact: invalid scaler parameters"; }
      if (kinds[j] != ColumnKind.Numeric) { return "artifact: scaler on categorical input"; }
    }
    if (n_out != n_in) { return "artifact: scaler must preserve feature count"; }
    return "";
  }
  if (kind == "robust_scaler") {
    if (!(state is RobustScalerStep)) { return "artifact: step kind/state mismatch"; }
    let sc = state;
    if (sc.centers.length() != n_in || sc.scales.length() != n_in) { return "artifact: invalid scaler dimensions"; }
    for (let j = 0; j < n_in; j += 1) {
      if (!IsFinite(sc.centers[j]) || !IsFinite(sc.scales[j]) || sc.scales[j] <= 0.0) { return "artifact: invalid scaler parameters"; }
      if (kinds[j] != ColumnKind.Numeric) { return "artifact: scaler on categorical input"; }
    }
    if (n_out != n_in) { return "artifact: scaler must preserve feature count"; }
    return "";
  }
  if (kind == "max_abs_scaler") {
    if (!(state is MaxAbsScalerStep)) { return "artifact: step kind/state mismatch"; }
    let sc = state;
    if (sc.scales.length() != n_in) { return "artifact: invalid scaler dimensions"; }
    for (let j = 0; j < n_in; j += 1) {
      if (!IsFinite(sc.scales[j]) || sc.scales[j] <= 0.0) { return "artifact: invalid scaler parameters"; }
      if (kinds[j] != ColumnKind.Numeric) { return "artifact: scaler on categorical input"; }
    }
    if (n_out != n_in) { return "artifact: scaler must preserve feature count"; }
    return "";
  }
  if (kind == "column_selector") {
    if (!(state is ColumnSelectorStep)) { return "artifact: step kind/state mismatch"; }
    let sel = state;
    if (sel.indices.length() < 1) { return "artifact: empty column selection"; }
    let prev = -1;
    for (let c = 0; c < sel.indices.length(); c += 1) {
      let i = sel.indices[c];
      if (i <= prev || i < 0 || i >= n_in) { return "artifact: invalid selector indices"; }
      prev = i;
    }
    if (n_out != sel.indices.length()) { return "artifact: selector output dimension mismatch"; }
    return "";
  }
  "artifact: unsupported pipeline step kind"
}


function PipelineArtifactError(a: FittedPipelineArtifact) -> string {
  let err = ProvenanceError(a.source, a.source_version, a.model_id);
  if (err != "") { return err; }
  let n = a.features.length();
  if (n == 0) { return "artifact: empty feature list"; }
  err = FeatureNamesError(a.features);
  if (err != "") { return err; }
  if (a.input_kinds.length() != 0 && a.input_kinds.length() != n) { return "artifact: input kind count mismatch"; }
  let kinds: ColumnKind[] = [];
  for (let j = 0; j < n; j += 1) {
    let kind = ColumnKindOf(InputKindRaw(a, j));
    if (kind == null) { return "artifact: unsupported input kind"; }
    kinds.push(kind);
  }
  let expected = n;
  for (let i = 0; i < a.steps.length(); i += 1) {
    let s = a.steps[i];
    let err = PipelineStepError(s, expected, kinds);
    if (err != "") { return err; }
    expected = s.n_features_out;
    if (s.kind == "one_hot_encoder" || s.kind == "ordinal_encoder" || s.kind == "column_transformer") {
      kinds = NumericColumnKinds(expected);
    }
    if (s.kind == "column_selector") {
      let sel = s.state;
      if (sel is ColumnSelectorStep) {
        let picked: ColumnKind[] = [];
        for (let c = 0; c < sel.indices.length(); c += 1) { picked.push(kinds[sel.indices[c]]); }
        kinds = picked;
      }
    }
    // Width-preserving steps (imputer, scalers) keep the column kinds; a
    // column selector subsets them to the selected columns.
  }
  // The terminal estimator consumes a dense numeric matrix.
  for (let j = 0; j < kinds.length(); j += 1) {
    if (kinds[j] != ColumnKind.Numeric) { return "artifact: terminal estimator input is not numeric"; }
  }
  PipelineEstimatorError(a.estimator, expected)
}


// Full static load check on the raw wire JSON: strict field sets, typed decode
// and semantic validation. "" means the artifact loads.

function ArtifactLoadError(raw: string) -> string {
  let wire = ArtifactWireError(raw);
  if (wire != "") { return wire; }
  let a = baml.json.decode<FittedPipelineArtifact>(raw) catch_all (e) { _ => null };
  if (a == null) { return "artifact: malformed artifact JSON"; }
  PipelineArtifactError(a)
}
