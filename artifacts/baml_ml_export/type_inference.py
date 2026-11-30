"""Deterministic (width, column_kinds, feature_names_out) propagation.

`infer_input_kinds` walks the whole preprocessing chain (not only the first
step) and merges per-column kind requirements while the current columns still
map 1:1 onto the raw inputs; `output_names` tracks the actual feature names
emitted by each fitted step so named column selectors resolve against them.
"""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, OneHotEncoder, OrdinalEncoder
from sklearn.feature_selection import VarianceThreshold, SelectKBest
from sklearn.compose import ColumnTransformer

from .common import _resolve_columns
from .preprocessors import BARE_BRANCH_TYPES

# Steps that preserve the 1:1 mapping between current columns and raw inputs.
# Column selectors (VarianceThreshold/SelectKBest) change the width and break
# the mapping, like OneHotEncoder and ColumnTransformer. OrdinalEncoder keeps
# the width and order (only the column kinds become numeric).
IDENTITY_STEP_TYPES = (SimpleImputer, StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, OrdinalEncoder)


def output_names(step, names, width):
    """Actual output feature names of a fitted step, or None if unknown."""
    if names is None:
        return None
    try:
        out = list(step.get_feature_names_out(names))
    except Exception:
        return None
    if len(out) != width:
        return None
    return out


def _uniform(kind, width):
    return {i: kind for i in range(width)}


def _step_requirements(step, width, names):
    """Per-column required input kinds of one preprocessing step.

    Returns a dict col_index -> kind. Steps that cannot be inspected (or are
    unsupported) contribute no requirement and are rejected at export time.
    """
    t = type(step)
    if t is SimpleImputer:
        try:
            vals = np.asarray(step.statistics_).tolist()
        except Exception:
            return {}
        return _uniform("categorical" if all(isinstance(v, str) for v in vals) else "numeric", width)
    if t in (StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler):
        return _uniform("numeric", width)
    if t in (VarianceThreshold, SelectKBest):
        return {}
    if t is OneHotEncoder or t is OrdinalEncoder:
        return _uniform("categorical", width)
    if t is ColumnTransformer:
        return _column_transformer_requirements(step, width, names)
    return {}


def _branch_requirements(trans, cols_r, names):
    """Raw-column kind requirements imposed by one ColumnTransformer branch."""
    if trans == "drop":
        return {}
    if trans == "passthrough":
        return {c: "numeric" for c in cols_r}
    local_names = [names[c] for c in cols_r] if names is not None else None
    if type(trans) in BARE_BRANCH_TYPES:
        req = _step_requirements(trans, len(cols_r), local_names)
        return {cols_r[i]: k for i, k in req.items()}
    if isinstance(trans, Pipeline) and type(trans) is not ColumnTransformer:
        req = {}
        local_map = list(cols_r)
        sub_names = local_names
        for _, sub in trans.steps:
            if local_map is None:
                break
            sub_req = _step_requirements(sub, len(local_map), sub_names)
            for i, k in sub_req.items():
                req.setdefault(local_map[i], k)
            if type(sub) in IDENTITY_STEP_TYPES:
                sub_names = output_names(sub, sub_names, len(local_map))
            else:
                local_map = None
        return req
    return {}


def _column_transformer_requirements(step, width, names):
    req = {}
    used = set()
    try:
        branches = list(step.transformers)
    except Exception:
        return req
    for _name, trans, cols in branches:
        if callable(cols) or callable(trans):
            continue
        try:
            cols_r = _resolve_columns(cols, width, names)
        except ValueError:
            continue
        used.update(cols_r)
        for i, k in _branch_requirements(trans, cols_r, names).items():
            req.setdefault(i, k)
    if step.remainder == "passthrough":
        for c in sorted(set(range(width)) - used):
            req.setdefault(c, "numeric")
    return req


def infer_input_kinds(pre, n, features):
    """Infer per-column input kinds across the full preprocessing chain.

    Requirements are merged while the current columns still map 1:1 onto the
    raw inputs (SimpleImputer/StandardScaler preserve the mapping;
    OneHotEncoder and ColumnTransformer do not). Unconstrained columns default
    to "numeric". The first requirement wins on conflict; the export stage
    re-validates every step against the inferred kinds and rejects conflicts.
    """
    kinds = [None] * n
    width = n
    names = list(features) if features is not None else None
    for step in pre:
        for i, k in _step_requirements(step, width, names).items():
            if kinds[i] is None:
                kinds[i] = k
        if type(step) not in IDENTITY_STEP_TYPES:
            break
        names = output_names(step, names, width)
    return [k if k is not None else "numeric" for k in kinds]
