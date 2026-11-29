// Column-mask feature selector (VarianceThreshold / SelectKBest at export).
// Inference-only implementation; training code is preserved at pre-inference-cleanup.

class ColumnSelectorStep {
  indices int[] // strictly ascending, in-bounds, non-empty (validated at load)
}


// Internal: validated step state. Selection keeps the parent storage track:
// dense stays dense (finite flag preserved), mixed stays mixed.

function ColumnSelectStepCore(b: TabularBatch, sel: ColumnSelectorStep, n_in: int) -> BatchResult {
  let err = CheckBatchDims(b, n_in);
  if (err == "") {
    BatchResult { ok: true, batch: SliceBatch(b, sel.indices), error: "" }
  } else {
    BatchResult { ok: false, batch: MixedBatch([]), error: err }
  }
}
