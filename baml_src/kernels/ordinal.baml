// Ordinal encoding: fitted category schema, validation and dense index core.
class OrdinalColumn {
  kind string // "string" | "integer"
  strings string[]
  ints float[]
  has_missing_category bool // true when NaN was a fitted category (then null cells map to encoded_missing_value, like sklearn)
}


class OrdinalEncoderStep {
  columns OrdinalColumn[]
  handle_unknown string // "error" | "use_encoded_value"
  unknown_value float? // null when handle_unknown == "error"; finite when "use_encoded_value"
  encoded_missing_value float? // null -> NaN (sklearn default), else a finite sentinel
}

// One ordered fitted category list per input column. Integer categories are
// stored as float64 (exact for |c| < 2^53, enforced at export/validation).

function OrdinalColumnError(col: OrdinalColumn) -> string {
  let n = if (col.kind == "string") { col.strings.length() } else { col.ints.length() };
  if (col.kind != "string" && col.kind != "integer") { return "artifact: unsupported ordinal category kind"; }
  // An empty category list is valid only when NaN was the sole fitted
  // category (all-NaN training column): has_missing_category covers missing
  // cells through encoded_missing_value and everything else is unseen.
  if (n == 0 && !col.has_missing_category) { return "artifact: empty ordinal categories"; }
  if (col.kind == "string") {
    if (col.ints.length() != 0) { return "artifact: malformed ordinal string categories"; }
    for (let i = 0; i < n; i += 1) {
      for (let k = 0; k < i; k += 1) {
        if (col.strings[i] == col.strings[k]) { return "artifact: duplicate ordinal category"; }
      }
    }
  } else {
    if (col.strings.length() != 0) { return "artifact: malformed ordinal integer categories"; }
    for (let i = 0; i < n; i += 1) {
      if (!IsFinite(col.ints[i]) || col.ints[i] != col.ints[i].floor() || Abs(col.ints[i]) >= 9007199254740992.0) { return "artifact: invalid ordinal integer category"; }
      for (let k = 0; k < i; k += 1) {
        if (col.ints[i] == col.ints[k]) { return "artifact: duplicate ordinal category"; }
      }
    }
  }
  ""
}

// Fitted-state validation (dimensions, handle_unknown/unknown_value and
// encoded_missing_value finiteness, per-column category lists). Column-kind
// checks stay in contracts/ (ColumnKind lives there).

function OrdinalEncoderStateError(enc: OrdinalEncoderStep, n_in: int) -> string {
  if (enc.columns.length() != n_in) { return "artifact: invalid ordinal dimensions"; }
  if (enc.handle_unknown != "error" && enc.handle_unknown != "use_encoded_value") { return "artifact: unsupported ordinal handle_unknown"; }
  let uv = enc.unknown_value;
  if (enc.handle_unknown == "use_encoded_value") {
    if (uv == null || !IsFinite(uv)) { return "artifact: invalid ordinal unknown_value"; }
  } else if (uv != null) {
    return "artifact: ordinal unknown_value requires use_encoded_value";
  }
  let emv = enc.encoded_missing_value;
  if (emv != null && !IsFinite(emv)) { return "artifact: non-finite ordinal encoded_missing_value"; }
  for (let j = 0; j < n_in; j += 1) {
    let err = OrdinalColumnError(enc.columns[j]);
    if (err != "") { return err; }
  }
  ""
}

// The ordinal encoder is a MixedCells -> DenseFloat transition boundary: its
// output is always a raw float[][] of category indices (0..K-1), unknown_value
// or encoded_missing_value, one output column per input column. Input is read
// from the mixed track (string categories) or the dense track (integer-coded
// categories arrive as numbers, NaN = missing).

function OrdinalStepCore(b: TabularBatch, enc: OrdinalEncoderStep) -> BatchResult {
  let n = enc.columns.length();
  let err = CheckBatchDims(b, n);
  let rows = if (b.kind == StorageKind.DenseFloat) { b.dense.length() } else { b.cells.length() };
  let emv = enc.encoded_missing_value;
  let missing = if (emv != null) { emv } else { float.nan() };
  let uv = enc.unknown_value;
  let unknown = if (uv != null) { uv } else { float.nan() };
  let out: float[][] = [];
  if (err == "") {
    for (let i = 0; i < rows && err == ""; i += 1) {
      let row: float[] = [];
      for (let j = 0; j < n && err == ""; j += 1) {
        let col = enc.columns[j];
        let idx = -1;
        let is_missing = false;
        if (b.kind == StorageKind.DenseFloat) {
          let v = b.dense[i][j];
          if (IsNaN(v)) {
            is_missing = true;
          } else if (col.kind == "integer") {
            for (let k = 0; k < col.ints.length(); k += 1) {
              if (v == col.ints[k]) { idx = k; }
            }
          }
        } else {
          let c = b.cells[i][j];
          if (c.kind == "null") {
            is_missing = true;
          } else if (col.kind == "string" && c.kind == "string") {
            for (let k = 0; k < col.strings.length(); k += 1) {
              if (c.str == col.strings[k]) { idx = k; }
            }
          } else if (col.kind == "integer" && c.kind == "number") {
            for (let k = 0; k < col.ints.length(); k += 1) {
              if (c.num == col.ints[k]) { idx = k; }
            }
          }
        }
        // A missing cell maps to encoded_missing_value only when NaN was a
        // fitted category; otherwise it is an unseen category, exactly like
        // scikit-learn 1.8.0 when NaN was not seen during fit.
        if (is_missing && col.has_missing_category) {
          row.push(missing);
        } else if (is_missing || idx < 0) {
          if (enc.handle_unknown == "error") {
            err = "ordinal_encoding: unseen category in column " + j.to_string();
          } else {
            row.push(unknown);
          }
        } else {
          row.push(idx * 1.0);
        }
      }
      if (err == "") { out.push(row); }
    }
  }
  if (err == "") {
    // Category indices and unknown_value are finite; only a NaN
    // encoded_missing_value can make the output non-finite.
    if (emv != null) {
      BatchResult { ok: true, batch: DenseFiniteBatch(out), error: "" }
    } else {
      BatchResult { ok: true, batch: DenseBatch(out), error: "" }
    }
  } else {
    BatchResult { ok: false, batch: MixedBatch([]), error: err }
  }
}

