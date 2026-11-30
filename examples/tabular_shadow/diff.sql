SELECT escalation.context_metadata['baml_ml.row_index'] AS row_index,
       escalation.context_metadata['baml_ml.trigger_reasons'] AS trigger_reasons,
       stage.span_name AS stage,
       stage.context_metadata['baml_ml.shadow_role'] AS role,
       stage.context_metadata['baml_ml.branch_name'] AS branch_name,
       stage.context_metadata['baml_ml.model_id'] AS model_id,
       stage.input_args AS inputs,
       stage.output_value AS output
FROM spans stage
JOIN spans replay ON stage.parent_span_id = replay.span_id
JOIN spans escalation ON replay.parent_span_id = escalation.span_id
WHERE escalation.span_name = 'user.ShadowEscalatedRow'
  AND replay.span_name = 'user.RunSelectiveModel'
  AND stage.span_name IN ('user.ObservedColumnTransformer', 'user.ObservedLinear',
      'user.ObservedDecisionScores', 'user.ObservedSoftmax', 'user.ObservedLabels',
      'user.ObservedTreeTraversal', 'user.ObservedTreeRegression',
      'user.ObservedForestTraversal', 'user.ObservedForestRegression',
      'user.ObservedGradientBoostingRegression', 'user.ObservedGradientBoostingClassification',
      'user.ObservedHistGradientBoostingRegression', 'user.ObservedHistGradientBoostingClassification')
UNION ALL
SELECT escalation.context_metadata['baml_ml.row_index'] AS row_index,
       escalation.context_metadata['baml_ml.trigger_reasons'] AS trigger_reasons,
       stage.span_name AS stage,
       stage.context_metadata['baml_ml.shadow_role'] AS role,
       branch.context_metadata['baml_ml.branch_name'] AS branch_name,
       stage.context_metadata['baml_ml.model_id'] AS model_id,
       stage.input_args AS inputs,
       stage.output_value AS output
FROM spans stage
JOIN spans branch ON stage.parent_span_id = branch.span_id
JOIN spans ct ON branch.parent_span_id = ct.span_id
JOIN spans replay ON ct.parent_span_id = replay.span_id
JOIN spans escalation ON replay.parent_span_id = escalation.span_id
WHERE escalation.span_name = 'user.ShadowEscalatedRow'
  AND replay.span_name = 'user.RunSelectiveModel'
  AND ct.span_name = 'user.ObservedColumnTransformer'
  AND stage.span_name IN ('user.ObservedColumnTransformerBranch', 'user.ObservedImputeStep',
      'user.ObservedScaleStep', 'user.ObservedMinMaxScaleStep', 'user.ObservedRobustScaleStep',
      'user.ObservedMaxAbsScaleStep', 'user.ObservedColumnSelectStep', 'user.ObservedOneHotEncode',
      'user.ObservedOrdinalEncode')
ORDER BY row_index, stage, role, branch_name
