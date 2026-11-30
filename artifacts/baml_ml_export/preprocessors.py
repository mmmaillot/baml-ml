"""Preprocessing step exporters (versionless typed operators), including ColumnTransformer.

Each step dict carries a `kind` tag plus a typed `state` payload (no optional
bags). Bare supported preprocessors passed directly inside ColumnTransformer
branches (e.g. ("num", StandardScaler(), [0, 1])) are normalized at export
time into a 1-step mode="pipeline" branch; "passthrough" stays passthrough
(sklearn fits it as an identity FunctionTransformer) and any other bare
transformer (e.g. FunctionTransformer) remains strictly rejected.
"""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    FunctionTransformer,
)
from sklearn.feature_selection import SelectKBest, VarianceThreshold
from sklearn.compose import ColumnTransformer
from sklearn.utils.validation import check_is_fitted

from .common import _finite, _resolve_columns

# Transformer types allowed bare inside a ColumnTransformer branch; anything
# else (including identity FunctionTransformer) is rejected as a branch step.
BARE_BRANCH_TYPES = (SimpleImputer, StandardScaler, MinMaxScaler, RobustScaler,
                     MaxAbsScaler, OneHotEncoder, OrdinalEncoder, VarianceThreshold, SelectKBest)


def _export_simple_imputer(step, width, col_kinds):
    if step.strategy not in ("mean", "median", "most_frequent", "constant"):
        raise ValueError("unsupported imputer strategy")
    if step.add_indicator:
        raise ValueError("unsupported imputer indicators")
    if not np.isscalar(step.missing_values) or not np.isnan(step.missing_values):
        raise ValueError("unsupported imputer missing values")
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    stats = np.asarray(step.statistics_)
    if stats.shape != (width,):
        raise ValueError("unsupported imputer statistics shape")
    vals = stats.tolist()
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        arr = np.asarray(vals, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("non-finite imputer statistics")
        if any(k != "numeric" for k in col_kinds):
            raise ValueError("numeric imputer on categorical input")
        return (
            dict(kind="simple_imputer", n_features_in=width, n_features_out=width,
                 state=dict(strategy=step.strategy, value_kind="numeric",
                            statistics=arr.tolist(), fill_strings=[])),
            width,
            list(col_kinds),
        )
    if all(isinstance(v, str) for v in vals):
        if step.strategy in ("mean", "median"):
            raise ValueError("unsupported imputer strategy for string statistics")
        if any(v == "" for v in vals):
            raise ValueError("unsupported imputer fill value")
        if any(k != "categorical" for k in col_kinds):
            raise ValueError("string imputer on numeric input")
        return (
            dict(kind="simple_imputer", n_features_in=width, n_features_out=width,
                 state=dict(strategy=step.strategy, value_kind="string",
                            statistics=[], fill_strings=list(vals))),
            width,
            list(col_kinds),
        )
    raise ValueError("unsupported imputer statistics dtype")


def _require_numeric(col_kinds):
    if any(k != "numeric" for k in col_kinds):
        raise ValueError("scaler on categorical input")


def _export_standard_scaler(step, width, col_kinds):
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    # Relaxed flags normalize to the identity: omitted mean -> 0.0, omitted
    # scale -> 1.0; the flags stay explicit in the wire state so Adaptive
    # extreme_zscore can stay scoped to with_mean && with_std.
    sm = [0.0] * width if not step.with_mean else _finite(step.mean_, (width,))
    ss = [1.0] * width if not step.with_std else _finite(step.scale_, (width,))
    if step.with_std and min(ss) <= 0:
        raise ValueError("nonpositive scale")
    _require_numeric(col_kinds)
    return (
        dict(kind="standard_scaler", n_features_in=width, n_features_out=width,
             state=dict(means=sm, scales=ss,
                        with_mean=bool(step.with_mean), with_std=bool(step.with_std))),
        width,
        list(col_kinds),
    )


def _export_min_max_scaler(step, width, col_kinds):
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    lo, hi = step.feature_range
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError("invalid feature range")
    ss = _finite(step.scale_, (width,))
    off = _finite(step.min_, (width,))
    if min(ss) <= 0:
        raise ValueError("nonpositive scale")
    _require_numeric(col_kinds)
    return (
        dict(kind="min_max_scaler", n_features_in=width, n_features_out=width,
             state=dict(scales=ss, offsets=off, clip=bool(step.clip),
                        clip_low=lo, clip_high=hi)),
        width,
        list(col_kinds),
    )


def _export_robust_scaler(step, width, col_kinds):
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    q_min, q_max = step.quantile_range
    if not (0.0 <= float(q_min) <= float(q_max) <= 100.0):
        raise ValueError("invalid quantile range")
    centers = [0.0] * width if not step.with_centering else _finite(step.center_, (width,))
    ss = [1.0] * width if not step.with_scaling else _finite(step.scale_, (width,))
    if step.with_scaling and min(ss) <= 0:
        raise ValueError("nonpositive scale")
    _require_numeric(col_kinds)
    return (
        dict(kind="robust_scaler", n_features_in=width, n_features_out=width,
             state=dict(centers=centers, scales=ss,
                        with_centering=bool(step.with_centering),
                        with_scaling=bool(step.with_scaling))),
        width,
        list(col_kinds),
    )


def _export_max_abs_scaler(step, width, col_kinds):
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    if getattr(step, "clip", False):
        raise ValueError("unsupported max-abs clipping")
    ss = _finite(step.scale_, (width,))
    if min(ss) <= 0:
        raise ValueError("nonpositive scale")
    _require_numeric(col_kinds)
    return (
        dict(kind="max_abs_scaler", n_features_in=width, n_features_out=width,
             state=dict(scales=ss)),
        width,
        list(col_kinds),
    )


def _export_column_selector(step, width, col_kinds):
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    idx = [int(i) for i in np.asarray(step.get_support(indices=True))]
    if (not idx or idx[0] < 0 or idx[-1] >= width
            or any(idx[i] >= idx[i + 1] for i in range(len(idx) - 1))):
        raise ValueError("invalid selector indices")
    n_out = len(idx)
    return (
        dict(kind="column_selector", n_features_in=width, n_features_out=n_out,
             state=dict(indices=idx)),
        n_out,
        [col_kinds[i] for i in idx],
    )


def _export_one_hot_encoder(step, width, col_kinds):
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    if getattr(step, "sparse_output", getattr(step, "sparse", False)):
        raise ValueError("sparse one-hot output unsupported")
    if step.handle_unknown not in ("error", "ignore"):
        raise ValueError("unsupported one-hot handle_unknown")
    if step.drop not in (None, "first", "if_binary"):
        raise ValueError("unsupported one-hot drop")
    if getattr(step, "min_frequency", None) is not None or getattr(step, "max_categories", None) is not None:
        raise ValueError("infrequent category grouping unsupported")
    if getattr(step, "infrequent_categories", None) is not None:
        raise ValueError("infrequent category mapping unsupported")
    if step.dtype != np.float64:
        raise ValueError("unsupported one-hot dtype")
    if any(k != "categorical" for k in col_kinds):
        raise ValueError("one-hot encoder on numeric input")
    columns = []
    n_out = 0
    for cats in step.categories_:
        cats = np.asarray(cats)
        if cats.ndim != 1 or len(cats) == 0:
            raise ValueError("invalid fitted categories")
        if cats.dtype.kind in "iu":
            if np.any(np.abs(cats.astype(np.int64)) >= 2**53):
                raise ValueError("integer category outside exact float64 range")
            columns.append(dict(kind="integer", strings=[], ints=[float(v) for v in cats.tolist()]))
        elif cats.dtype.kind in "OUS":
            vals = cats.tolist()
            if any(not isinstance(v, str) for v in vals):
                raise ValueError("non-string category in string column")
            columns.append(dict(kind="string", strings=list(vals), ints=[]))
        else:
            raise ValueError("unsupported category dtype")
        n = len(cats)
        adj = 1 if (step.drop == "first" or (step.drop == "if_binary" and n == 2)) else 0
        # A dropped singleton category yields a valid zero-width block as long
        # as the total output width stays positive.
        n_out += max(n - adj, 0)
    fitted_out = getattr(step, "n_features_out_", None)
    if fitted_out is None:
        fitted_out = sum(int(v) for v in getattr(step, "_n_features_outs", [n_out]))
    if n_out < 1 or n_out != fitted_out:
        raise ValueError("one-hot output dimension mismatch")
    return (
        dict(kind="one_hot_encoder", n_features_in=width, n_features_out=n_out,
             state=dict(columns=columns, handle_unknown=step.handle_unknown,
                        drop=step.drop)),
        n_out,
        ["numeric"] * n_out,
    )


def _ordinal_categories(cats):
    """One fitted category list -> wire column payload.

    Wire shape: { kind, strings, ints, has_missing_category }. A NaN fitted
    category has no JSON form, so it is excluded from strings/ints and flagged
    via has_missing_category: at runtime a null cell then maps to
    encoded_missing_value (sklearn's behavior when NaN was seen during fit);
    when the flag is false a null cell is an unseen category, exactly like
    sklearn. Anything else non-string/non-integral, non-finite or out of the
    exact float64 integer range is rejected.
    """
    cats = np.asarray(cats)
    if cats.ndim != 1 or len(cats) == 0:
        raise ValueError("invalid fitted categories")
    if cats.dtype.kind in "OUS":
        strings = []
        has_missing = False
        for v in cats.tolist():
            if isinstance(v, str):
                strings.append(v)
            elif isinstance(v, float) and np.isnan(v):
                has_missing = True
            else:
                raise ValueError("non-string category in string column")
        if not strings and not has_missing:
            raise ValueError("empty ordinal categories")
        if len(set(strings)) != len(strings):
            raise ValueError("duplicate ordinal category")
        return dict(kind="string", strings=strings, ints=[], has_missing_category=has_missing)
    if cats.dtype.kind in "iuf":
        vals = cats.astype(np.float64)
        has_missing = bool(np.any(np.isnan(vals)))
        finite = vals[np.isfinite(vals)]
        if np.any(~np.isfinite(vals) & ~np.isnan(vals)):
            raise ValueError("non-finite ordinal category")
        if len(finite) == 0 and not has_missing:
            raise ValueError("empty ordinal categories")
        if len(finite) and (np.any(finite != np.floor(finite)) or np.any(np.abs(finite) >= 2**53)):
            raise ValueError("ordinal integer category outside exact float64 range")
        ints = [float(v) for v in finite.tolist()]
        if len(set(ints)) != len(ints):
            raise ValueError("duplicate ordinal category")
        return dict(kind="integer", strings=[], ints=ints, has_missing_category=has_missing)
    raise ValueError("unsupported ordinal category dtype")


def _export_ordinal_encoder(step, width, col_kinds):
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    if step.handle_unknown not in ("error", "use_encoded_value"):
        raise ValueError("unsupported ordinal handle_unknown")
    if step.dtype != np.float64:
        raise ValueError("unsupported ordinal dtype")
    if (getattr(step, "infrequent_categories", None) is not None
            or getattr(step, "min_frequency", None) is not None
            or getattr(step, "max_categories", None) is not None):
        raise ValueError("infrequent category grouping unsupported")
    if any(k != "categorical" for k in col_kinds):
        raise ValueError("ordinal encoder on numeric input")
    # sklearn stores unknown_value=None in error mode and an int (or np.nan,
    # rejected here) in use_encoded_value mode.
    if step.handle_unknown == "use_encoded_value":
        uv = step.unknown_value
        if isinstance(uv, bool) or not isinstance(uv, (int, np.integer)) or not np.isfinite(float(uv)):
            raise ValueError("unsupported ordinal unknown_value")
        unknown_value = float(uv)
    else:
        unknown_value = None
    emv = step.encoded_missing_value
    if emv is None or (isinstance(emv, float) and np.isnan(emv)):
        encoded_missing_value = None  # wire null -> NaN at runtime
    else:
        emv_f = float(emv)
        if not np.isfinite(emv_f):
            raise ValueError("non-finite ordinal encoded_missing_value")
        encoded_missing_value = emv_f
    if len(step.categories_) != width:
        raise ValueError("invalid fitted categories")
    columns = [_ordinal_categories(cats) for cats in step.categories_]
    return (
        dict(kind="ordinal_encoder", n_features_in=width, n_features_out=width,
             state=dict(columns=columns, handle_unknown=step.handle_unknown,
                        unknown_value=unknown_value, encoded_missing_value=encoded_missing_value)),
        width,
        ["numeric"] * width,
    )


def _export_branch_pipeline(trans, cols_r, col_kinds):
    if type(trans) is ColumnTransformer:
        raise ValueError("nested column transformer unsupported")
    if not isinstance(trans, Pipeline):
        raise ValueError("unsupported branch transformer")
    sub = [s for _, s in trans.steps]
    for s in sub:
        check_is_fitted(s)
    sub_width = len(cols_r)
    sub_kinds = [col_kinds[c] for c in cols_r]
    step_dicts = []
    for s in sub:
        d, sub_width, sub_kinds = export_preprocessor(s, sub_width, sub_kinds, None)
        step_dicts.append(d)
    if any(k != "numeric" for k in sub_kinds):
        raise ValueError("branch pipeline output is not numeric")
    return step_dicts, sub_width


def _export_bare_branch_step(fitted_trans, cols_r, col_kinds):
    """Normalize a bare supported preprocessor branch into a 1-step pipeline."""
    if type(fitted_trans) not in BARE_BRANCH_TYPES:
        raise ValueError("unsupported branch transformer (only 'drop', 'passthrough', a supported preprocessor or a Pipeline)")
    check_is_fitted(fitted_trans)
    sub_kinds = [col_kinds[c] for c in cols_r]
    d, _, out_kinds = export_preprocessor(fitted_trans, len(cols_r), sub_kinds, None)
    if any(k != "numeric" for k in out_kinds):
        raise ValueError("branch output is not numeric")
    return [d]


def _export_column_transformer(step, width, col_kinds, features):
    if step.transformer_weights is not None:
        raise ValueError("transformer_weights unsupported")
    if getattr(step, "sparse_output_", False):
        raise ValueError("sparse column transformer output unsupported")
    if step.n_features_in_ != width:
        raise ValueError("unsupported dimensionality change")
    # Branch mode comes from the original configuration: a fitted sklearn
    # ColumnTransformer replaces explicit 'passthrough' with an identity
    # FunctionTransformer, which must not be mistaken for a sub-pipeline.
    config = {}
    for name, trans, cols in step.transformers:
        if callable(cols) or callable(trans):
            raise ValueError("callable selectors/transformers unsupported")
        config[name] = (trans, cols)
    branches = []
    used = set()
    fitted_remainder = None
    for name, fitted_trans, fitted_cols in step.transformers_:
        if name == "remainder":
            fitted_remainder = _resolve_columns(fitted_cols, width, features)
            continue
        if name not in config:
            raise ValueError("fitted branch missing from configuration")
        cfg_trans, cfg_cols = config[name]
        if not isinstance(name, str) or not name:
            raise ValueError("invalid branch name")
        cols_r = _resolve_columns(cfg_cols, width, features)
        if _resolve_columns(fitted_cols, width, features) != cols_r:
            raise ValueError("fitted and configured branch columns differ")
        if len(set(cols_r)) != len(cols_r) or used.intersection(cols_r):
            raise ValueError("overlapping branch columns")
        used.update(cols_r)
        if cfg_trans == "drop":
            branches.append(dict(name=name, columns=cols_r, mode="drop", steps=[]))
        elif cfg_trans == "passthrough":
            if any(col_kinds[c] != "numeric" for c in cols_r):
                raise ValueError("passthrough branch on categorical input")
            branches.append(dict(name=name, columns=cols_r, mode="passthrough", steps=[]))
        elif type(cfg_trans) in BARE_BRANCH_TYPES:
            # Bare supported preprocessor: normalize to a 1-step pipeline branch.
            if type(fitted_trans) is not type(cfg_trans):
                raise ValueError("fitted and configured branch transformer differ")
            branches.append(dict(name=name, columns=cols_r, mode="pipeline",
                                 steps=_export_bare_branch_step(fitted_trans, cols_r, col_kinds)))
        elif isinstance(cfg_trans, Pipeline) and not isinstance(fitted_trans, FunctionTransformer):
            step_dicts, branch_out = _export_branch_pipeline(fitted_trans, cols_r, col_kinds)
            branches.append(dict(name=name, columns=cols_r, mode="pipeline", steps=step_dicts))
        else:
            raise ValueError("unsupported branch transformer (only 'drop', 'passthrough', a supported preprocessor or Pipeline)")
    if len({b["name"] for b in branches}) != len(branches):
        raise ValueError("duplicate branch names")
    remainder = step.remainder
    if remainder not in ("drop", "passthrough"):
        raise ValueError("unsupported remainder")
    # The remainder must be exactly the ordered complement of branch columns.
    rem_cols = sorted(set(range(width)) - used)
    if fitted_remainder is not None and fitted_remainder != rem_cols:
        raise ValueError("remainder columns differ from the fitted complement")
    if remainder == "passthrough" and any(col_kinds[c] != "numeric" for c in rem_cols):
        raise ValueError("passthrough remainder on categorical input")
    n_out = sum(b["steps"][-1]["n_features_out"] if b["mode"] == "pipeline"
                else (len(b["columns"]) if b["mode"] == "passthrough" else 0)
                for b in branches)
    if remainder == "passthrough":
        n_out += len(rem_cols)
    if n_out != len(step.get_feature_names_out()):
        raise ValueError("column transformer output dimension mismatch")
    return (
        dict(kind="column_transformer", n_features_in=width, n_features_out=n_out,
             state=dict(branches=branches, remainder=remainder, remainder_columns=rem_cols)),
        n_out,
        ["numeric"] * n_out,
    )


# Explicit preprocessor dispatch registry: type -> exporter.
PREPROCESSOR_EXPORTERS = {
    SimpleImputer: _export_simple_imputer,
    StandardScaler: _export_standard_scaler,
    MinMaxScaler: _export_min_max_scaler,
    RobustScaler: _export_robust_scaler,
    MaxAbsScaler: _export_max_abs_scaler,
    OneHotEncoder: _export_one_hot_encoder,
    OrdinalEncoder: _export_ordinal_encoder,
    VarianceThreshold: _export_column_selector,
    SelectKBest: _export_column_selector,
    ColumnTransformer: _export_column_transformer,
}


def export_preprocessor(step, width, col_kinds, features=None):
    """Export one preprocessing step of the versionless typed pipeline.

    Returns (step_dict, n_features_out, output_column_kinds).
    """
    exporter = PREPROCESSOR_EXPORTERS.get(type(step))
    if exporter is None:
        raise ValueError("unsupported pipeline step")
    if type(step) is ColumnTransformer:
        return exporter(step, width, col_kinds, features or list(range(width)))
    return exporter(step, width, col_kinds)
