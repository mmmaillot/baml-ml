// Numeric-only artifacts keep the dense float matrix from entry (NaN = missing,
// no Cell boxing). Cell input is used by heterogeneous pipelines and by the
// row-level shadow path.
class NumericExecutionInput {
  rows float[][]
}

type ExecutionInput = NumericExecutionInput | Cell[][]
