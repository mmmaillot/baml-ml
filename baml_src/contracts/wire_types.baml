// Typed wire mirrors for the strict artifact field check (see
// contracts/artifact_wire.baml). Every object level carries an
// `extra map<string, json> @json.flatten` field that captures undeclared keys;
// state levels declare every possible field as optional so the effective key
// set can be computed. Branch steps use the non-recursive atomic type: a
// nested column transformer is rejected by type construction here as well.

// Strict wire-shape checks for the versionless fitted-artifact JSON. The BAML
// JSON decoder silently ignores unknown fields and decodes unions to the
// best-matching variant, so strictness is enforced with typed wire mirrors:
// every object level carries an `extra map<string, json> @json.flatten` field
// that captures undeclared keys, and the state levels declare every possible
// field as optional so the effective key set can be computed and compared to
// the declared kind's exact field set. The document is decoded ONCE into these
// typed mirrors — a single typed parse, never a generic json parse or per-node
// stringify/decode round trip (those dominated the cold load of large forests).
// Nested column transformers inside a branch are rejected here as well as by
// the AtomicStep type construction.

class WireNode {
  left int
  right int
  feature int
  threshold float
  probabilities float[]
  extra map<string, json> @json.flatten
}

class WireTree {
  n_features int
  classes int[]
  nodes WireNode[]
  extra map<string, json> @json.flatten
}

class WireOheColumn {
  kind string
  strings string[]
  ints float[]
  extra map<string, json> @json.flatten
}

// Branch steps are non-recursive on the wire as well: a nested column
// transformer is impossible by type construction here too (and reported
// explicitly when the kind tag says so).

class WireAtomicState {
  strategy string?
  value_kind string?
  statistics float[]?
  fill_strings string[]?
  means float[]?
  scales float[]?
  columns WireOheColumn[]?
  handle_unknown string?
  drop string?
  extra map<string, json> @json.flatten
}

class WireAtomicStep {
  kind string
  n_features_in int
  n_features_out int
  state WireAtomicState
  extra map<string, json> @json.flatten
}

class WireBranch {
  name string
  columns int[]
  mode string
  steps WireAtomicStep[]
  extra map<string, json> @json.flatten
}

class WireStepState {
  strategy string?
  value_kind string?
  statistics float[]?
  fill_strings string[]?
  means float[]?
  scales float[]?
  columns WireOheColumn[]?
  handle_unknown string?
  drop string?
  branches WireBranch[]?
  remainder string?
  remainder_columns int[]?
  extra map<string, json> @json.flatten
}

class WireStep {
  kind string
  n_features_in int
  n_features_out int
  state WireStepState
  extra map<string, json> @json.flatten
}

class WireEstimatorState {
  weights float[][]?
  intercepts float[]?
  classes int[]?
  nodes WireNode[]?
  trees WireTree[]?
  extra map<string, json> @json.flatten
}

class WireEstimator {
  kind string
  n_features_in int
  state WireEstimatorState
  extra map<string, json> @json.flatten
}

class WireArtifact {
  source string
  source_version string
  model_id string
  features string[]
  input_kinds string[]
  steps WireStep[]
  estimator WireEstimator
  extra map<string, json> @json.flatten
}
