"""Explicit dispatch registries for the supported sklearn types.

Single aggregation point: the domain modules register one exporter callable
per supported type; pipeline.py and legacy.py dispatch through these tables.
Adding support for a new preprocessor or estimator means adding one entry —
validation and strict rejection key off the registered type.
"""
from .preprocessors import PREPROCESSOR_EXPORTERS, BARE_BRANCH_TYPES, export_preprocessor
from .estimators import ESTIMATOR_EXPORTERS, export_estimator

PREPROCESSOR_REGISTRY = dict(PREPROCESSOR_EXPORTERS)
ESTIMATOR_REGISTRY = dict(ESTIMATOR_EXPORTERS)
EXPORTER_REGISTRY = {**PREPROCESSOR_EXPORTERS, **ESTIMATOR_EXPORTERS}


def preprocessor_exporter_for(step):
    """Exporter callable for a preprocessing step type, or None."""
    return PREPROCESSOR_EXPORTERS.get(type(step))


def estimator_exporter_for(model):
    """Exporter callable for an estimator type, or None."""
    return ESTIMATOR_EXPORTERS.get(type(model))
