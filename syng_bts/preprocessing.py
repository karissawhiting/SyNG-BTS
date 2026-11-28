"""Optional per-feature preprocessing and its inverse.

This module provides the transforms that :func:`syng_bts.generate`,
:func:`syng_bts.pilot_study` and :func:`syng_bts.transfer` apply when they
receive a ``preprocessing`` configuration:

1. ``log2(x + 1)`` (optional),
2. Yeo-Johnson, on every feature (``"all"``) or only on features whose
   skewness exceeds a threshold (``"selected"``),
3. z-score scaling (population standard deviation, ``ddof=0``).

Models are trained in the resulting *model space*.  Generated samples are
mapped back to the original feature scale by :meth:`FeaturePreprocessor.inverse_transform`,
which first clips values that the inverse transform cannot map to finite,
plausible values (see :data:`CLIP_MODES`).

Features listed in ``nonnegative`` are additionally clamped, in model space,
at the image of raw ``0`` (:meth:`FeaturePreprocessor.clamp_nonnegative`), so
their inverse is never negative.

Example
-------
>>> from syng_bts.preprocessing import FeaturePreprocessor, PreprocessConfig
>>> config = PreprocessConfig.from_value({"yeo_johnson": "all", "zscore": True})
>>> prep = FeaturePreprocessor(config).fit(df)
>>> z = prep.transform(df)
>>> raw, clip_summary = prep.inverse_transform(z)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import PowerTransformer

#: Accepted values of the ``yeo_johnson`` option.
YEO_JOHNSON_MODES = ("all", "selected")

#: Clipping strategies used before the inverse transform.
#:
#: ``"bounds"``
#:     Clip to ``bound_factor`` times the observed raw range, extended away
#:     from zero (``lo = min(0, f * raw_min)``, ``hi = max(0, f * raw_max)``),
#:     with ``lo = 0`` for non-negative features.  The bounds are mapped into
#:     the transformed space and intersected with the Yeo-Johnson
#:     invertibility limits; the inverse is clipped to the raw bounds again.
#: ``"invertible"``
#:     Clip non-negative features at raw ``0`` and otherwise only keep values
#:     inside the Yeo-Johnson invertibility limits.  Can produce extreme values.
CLIP_MODES = ("bounds", "invertible")

#: Columns of :attr:`FeaturePreprocessor.params`, one row per feature.
PARAM_COLUMNS = [
    "feature",
    "yeo_johnson_lambda",
    "zscore_mean",
    "zscore_std",
    "nonnegative",
    "model_space_min",
    "raw_min",
    "raw_max",
]

# Values within this tolerance below zero still count as non-negative.
NONNEGATIVE_TOLERANCE = 1e-12

_CONFIG_KEYS = {
    "log2",
    "yeo_johnson",
    "skewness_threshold",
    "zscore",
    "nonnegative",
    "inverse",
}
_INVERSE_KEYS = {"clip_mode", "bound_factor"}


# =========================================================================
# Configuration
# =========================================================================


@dataclass(frozen=True)
class PreprocessConfig:
    """Validated preprocessing configuration.

    Build it from a plain dictionary with :meth:`from_value`; the dictionary
    form (see :meth:`to_dict`) is::

        {
            "log2": False,
            "yeo_johnson": "all",          # False, "all" or "selected"
            "skewness_threshold": 1.0,     # used by "selected"
            "zscore": True,
            "nonnegative": ["feat_a", ...],
            "inverse": {"clip_mode": "bounds", "bound_factor": 2.0},
        }

    Every key is optional.
    """

    log2: bool = False
    yeo_johnson: str | bool = False
    skewness_threshold: float = 1.0
    zscore: bool = False
    nonnegative: tuple[str, ...] = field(default_factory=tuple)
    clip_mode: str = "bounds"
    bound_factor: float = 2.0

    def __post_init__(self) -> None:
        if not isinstance(self.log2, bool):
            raise ValueError(f"'log2' must be True or False, got {self.log2!r}")
        if not isinstance(self.zscore, bool):
            raise ValueError(f"'zscore' must be True or False, got {self.zscore!r}")
        if self.yeo_johnson is not False and self.yeo_johnson not in YEO_JOHNSON_MODES:
            raise ValueError(
                "'yeo_johnson' must be False, 'all' or 'selected', "
                f"got {self.yeo_johnson!r}"
            )
        if isinstance(self.skewness_threshold, bool) or not np.isfinite(
            float(self.skewness_threshold)
        ):
            raise ValueError(
                "'skewness_threshold' must be a finite number, "
                f"got {self.skewness_threshold!r}"
            )
        if self.clip_mode not in CLIP_MODES:
            raise ValueError(
                f"'inverse.clip_mode' must be one of {CLIP_MODES}, "
                f"got {self.clip_mode!r}"
            )
        if (
            isinstance(self.bound_factor, bool)
            or not np.isfinite(float(self.bound_factor))
            or float(self.bound_factor) <= 0
        ):
            raise ValueError(
                "'inverse.bound_factor' must be a positive number, "
                f"got {self.bound_factor!r}"
            )
        if not all(isinstance(c, str) for c in self.nonnegative):
            raise ValueError("'nonnegative' must be a list of column names.")
        if len(set(self.nonnegative)) != len(self.nonnegative):
            raise ValueError("'nonnegative' contains duplicate column names.")

    @classmethod
    def from_value(
        cls, value: PreprocessConfig | Mapping[str, Any]
    ) -> PreprocessConfig:
        """Build a config from a :class:`PreprocessConfig` or a dictionary.

        Raises
        ------
        ValueError
            If the dictionary has unknown keys or invalid values.
        TypeError
            If *value* is neither a mapping nor a ``PreprocessConfig``.
        """
        if isinstance(value, PreprocessConfig):
            return value
        if not isinstance(value, Mapping):
            raise TypeError(
                "'preprocessing' must be a dict or PreprocessConfig, "
                f"got {type(value).__name__}"
            )
        unknown = set(value) - _CONFIG_KEYS
        if unknown:
            raise ValueError(
                f"Unknown preprocessing option(s): {sorted(unknown)}. "
                f"Allowed: {sorted(_CONFIG_KEYS)}."
            )
        inverse = value.get("inverse") or {}
        if not isinstance(inverse, Mapping):
            raise ValueError("'inverse' must be a dict.")
        unknown_inv = set(inverse) - _INVERSE_KEYS
        if unknown_inv:
            raise ValueError(
                f"Unknown inverse option(s): {sorted(unknown_inv)}. "
                f"Allowed: {sorted(_INVERSE_KEYS)}."
            )

        yeo_johnson = value.get("yeo_johnson", False)
        if yeo_johnson is None:
            yeo_johnson = False
        nonnegative = value.get("nonnegative") or ()
        if isinstance(nonnegative, str):
            raise ValueError("'nonnegative' must be a list of column names.")

        return cls(
            log2=value.get("log2", False),
            yeo_johnson=yeo_johnson,
            skewness_threshold=value.get("skewness_threshold", 1.0),
            zscore=value.get("zscore", False),
            nonnegative=tuple(nonnegative),
            clip_mode=inverse.get("clip_mode", "bounds"),
            bound_factor=inverse.get("bound_factor", 2.0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible dictionary form."""
        return {
            "log2": self.log2,
            "yeo_johnson": self.yeo_johnson,
            "skewness_threshold": float(self.skewness_threshold),
            "zscore": self.zscore,
            "nonnegative": list(self.nonnegative),
            "inverse": {
                "clip_mode": self.clip_mode,
                "bound_factor": float(self.bound_factor),
            },
        }


# =========================================================================
# Yeo-Johnson helpers
# =========================================================================


def yeo_johnson_forward(x: np.ndarray, lam: float) -> np.ndarray:
    """Yeo-Johnson transform with parameter *lam* (same formula as sklearn)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    neg = ~pos
    with np.errstate(over="ignore"):
        if abs(lam) < 1e-10:
            out[pos] = np.log1p(x[pos])
        else:
            out[pos] = (np.power(x[pos] + 1, lam) - 1) / lam
        if abs(lam - 2) < 1e-10:
            out[neg] = -np.log1p(-x[neg])
        else:
            out[neg] = -(np.power(-x[neg] + 1, 2 - lam) - 1) / (2 - lam)
    return out


def yeo_johnson_inverse(y: np.ndarray, lam: float) -> np.ndarray:
    """Inverse Yeo-Johnson transform.

    Values outside :func:`yeo_johnson_invertible_bounds` give NaN or
    infinity; clip them first.
    """
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    pos = y >= 0
    neg = ~pos
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if abs(lam) < 1e-10:
            out[pos] = np.expm1(y[pos])
        else:
            out[pos] = np.power(y[pos] * lam + 1, 1 / lam) - 1
        if abs(lam - 2) < 1e-10:
            out[neg] = -np.expm1(-y[neg])
        else:
            out[neg] = 1 - np.power(-(2 - lam) * y[neg] + 1, 1 / (2 - lam))
    return out


def yeo_johnson_invertible_bounds(
    lam: float, t_min: float = 1e-15
) -> tuple[float, float]:
    """Interval of Yeo-Johnson values whose inverse is finite.

    Only one side is ever finite:

    - ``lam < 0``: ``y < -1/lam`` (positive branch, base ``lam*y + 1 > 0``);
    - ``lam > 2``: ``y > 1/(2 - lam)`` (negative branch, base
      ``1 - (2 - lam)*y > 0``);
    - otherwise the whole real line.

    The base is kept at least ``max(t_min, exp(700*k))`` (``k = lam`` or
    ``2 - lam``) so that ``base ** (1/k)`` neither reaches 0 nor overflows,
    i.e. the bound is strictly inside the asymptote.
    """
    lo, hi = -np.inf, np.inf
    if lam < 0:
        t = max(t_min, float(np.exp(700.0 * lam)))
        hi = (1.0 - t) / -lam
    elif lam > 2:
        k = 2.0 - lam
        t = max(t_min, float(np.exp(700.0 * k)))
        lo = (1.0 - t) / k
    return lo, hi


def _fit_yeo_johnson_lambda(col: np.ndarray) -> float:
    pt = PowerTransformer(method="yeo-johnson", standardize=False)
    pt.fit(np.asarray(col, dtype=float).reshape(-1, 1))
    return float(pt.lambdas_[0])


# =========================================================================
# Fitted preprocessor
# =========================================================================


class FeaturePreprocessor:
    """Fit, apply and invert the configured per-feature transforms.

    Parameters
    ----------
    config : PreprocessConfig or dict
        What to apply (see :class:`PreprocessConfig`).

    Attributes
    ----------
    config : PreprocessConfig
    params : pd.DataFrame or None
        One row per feature (columns :data:`PARAM_COLUMNS`) once fitted.
        ``yeo_johnson_lambda`` is NaN where Yeo-Johnson was not applied;
        ``zscore_mean``/``zscore_std`` are 0/1 without z-scoring;
        ``model_space_min`` is the model-space image of raw 0 for
        non-negative features and NaN otherwise; ``raw_min``/``raw_max``
        are the observed range of the input data.
    """

    def __init__(self, config: PreprocessConfig | Mapping[str, Any]):
        self.config = PreprocessConfig.from_value(config)
        self.params: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    @property
    def feature_names(self) -> list[str]:
        self._check_fitted()
        return self.params["feature"].tolist()

    def fit(self, df: pd.DataFrame) -> FeaturePreprocessor:
        """Estimate the per-feature parameters on *df*.

        *df* must contain only finite numeric feature columns.
        """
        cfg = self.config
        X = self._as_finite_array(df)
        columns = [str(c) for c in df.columns]

        missing = [c for c in cfg.nonnegative if c not in columns]
        if missing:
            raise ValueError(
                f"'nonnegative' lists column(s) not in the data: {missing[:10]!r}"
            )
        nonneg = np.array([c in set(cfg.nonnegative) for c in columns])
        col_min = X.min(axis=0) if X.shape[0] else np.zeros(X.shape[1])
        violating = [
            c
            for c, m, flag in zip(columns, col_min, nonneg, strict=True)
            if flag and m < -NONNEGATIVE_TOLERANCE
        ]
        if violating:
            raise ValueError(
                "'nonnegative' lists column(s) that contain negative values: "
                f"{violating[:10]!r}"
            )

        Y = self._log2(X)
        n_features = X.shape[1]
        lambdas = np.full(n_features, np.nan)
        means = np.zeros(n_features)
        stds = np.ones(n_features)

        for j in range(n_features):
            col = Y[:, j]
            if self._use_yeo_johnson(col):
                lambdas[j] = _fit_yeo_johnson_lambda(col)
                col = yeo_johnson_forward(col, lambdas[j])
            if cfg.zscore:
                means[j] = float(np.mean(col))
                sigma = float(np.std(col))
                stds[j] = sigma if sigma >= 1e-12 else 1.0

        params = pd.DataFrame(
            {
                "feature": columns,
                "yeo_johnson_lambda": lambdas,
                "zscore_mean": means,
                "zscore_std": stds,
                "nonnegative": nonneg,
                "model_space_min": np.full(n_features, np.nan),
                "raw_min": X.min(axis=0) if X.shape[0] else np.nan,
                "raw_max": X.max(axis=0) if X.shape[0] else np.nan,
            },
            columns=PARAM_COLUMNS,
        )
        self.params = params
        zero_image = self._forward(np.zeros((1, n_features)))[0]
        self.params.loc[nonneg, "model_space_min"] = zero_image[nonneg]
        return self

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on *df* and return it in model space."""
        return self.fit(df).transform(df)

    # ------------------------------------------------------------------
    # Forward / clamp / inverse
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map raw features to model space."""
        self._check_columns(df)
        X = self._as_finite_array(df)
        return pd.DataFrame(self._forward(X), index=df.index, columns=df.columns)

    def clamp_nonnegative(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raise model-space values of non-negative features to raw 0's image."""
        self._check_columns(df)
        out = df.copy()
        rows = self.params[self.params["nonnegative"]]
        for name, lower in zip(rows["feature"], rows["model_space_min"], strict=True):
            out[name] = np.maximum(out[name].to_numpy(dtype=float), lower)
        return out

    def inverse_transform(
        self, df: pd.DataFrame, count_tol: float = 1e-6
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Map model-space values back to the raw feature scale.

        Values are clipped first according to ``config.clip_mode`` (see
        :data:`CLIP_MODES`).  Clipping happens after undoing the z-score, in
        Yeo-Johnson (or log2, or raw) space, where the invertibility limits
        are exact.

        Parameters
        ----------
        df : pd.DataFrame
            Model-space values with the fitted feature columns.
        count_tol : float
            Values beyond a bound by at most this much (in model-space
            units) are clipped but not counted, so float32 rounding of
            values already at a bound is not reported.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            ``(raw_df, clip_summary)``.  *clip_summary* has one row per
            feature with ``n_clipped_low``, ``n_clipped_high`` and
            ``n_nonfinite`` (values still non-finite after the inverse).
        """
        self._check_columns(df)
        cfg = self.config
        p = self.params
        X = df.to_numpy(dtype=float)
        n_features = X.shape[1]

        lambdas = p["yeo_johnson_lambda"].to_numpy(dtype=float)
        means = p["zscore_mean"].to_numpy(dtype=float)
        stds = p["zscore_std"].to_numpy(dtype=float)
        nonneg = p["nonnegative"].to_numpy(dtype=bool)

        if cfg.clip_mode == "bounds":
            raw_lo, raw_hi = self._raw_bounds()
            lo_y, hi_y = raw_lo.copy(), raw_hi.copy()
            if cfg.log2:
                with np.errstate(invalid="ignore", divide="ignore"):
                    lo_y = np.where(lo_y > -1, np.log2(lo_y + 1), -np.inf)
                    hi_y = np.log2(hi_y + 1)
        out = np.empty_like(X)
        n_low = np.zeros(n_features, dtype=int)
        n_high = np.zeros(n_features, dtype=int)

        for j in range(n_features):
            y = X[:, j] * stds[j] + means[j]
            lam = lambdas[j]
            use_yj = not np.isnan(lam)

            if cfg.clip_mode == "bounds":
                lo, hi = lo_y[j], hi_y[j]
                if use_yj:
                    lo = (
                        yeo_johnson_forward(np.array([lo]), lam)[0]
                        if np.isfinite(lo)
                        else -np.inf
                    )
                    hi = yeo_johnson_forward(np.array([hi]), lam)[0]
            else:
                # Every forward step maps raw 0 to 0 before the z-score.
                lo = 0.0 if nonneg[j] else -np.inf
                hi = np.inf
            if use_yj:
                inv_lo, inv_hi = yeo_johnson_invertible_bounds(lam)
                lo, hi = max(lo, inv_lo), min(hi, inv_hi)

            tol = count_tol * stds[j]
            n_low[j] = int(np.sum(y < lo - tol))
            n_high[j] = int(np.sum(y > hi + tol))
            y = np.clip(y, lo, hi)
            out[:, j] = yeo_johnson_inverse(y, lam) if use_yj else y

        if cfg.log2:
            with np.errstate(over="ignore"):
                out = np.power(2.0, out) - 1
        if cfg.clip_mode == "bounds":
            # The inverse Yeo-Johnson is ill-conditioned near its asymptote, so
            # a value clipped at the image of a bound can land slightly beyond
            # it; enforce the raw bounds on the result.
            out = np.clip(out, raw_lo, raw_hi)

        raw_df = pd.DataFrame(out, index=df.index, columns=df.columns)
        summary = pd.DataFrame(
            {
                "feature": p["feature"].to_numpy(),
                "n_clipped_low": n_low,
                "n_clipped_high": n_high,
                "n_nonfinite": np.sum(~np.isfinite(out), axis=0),
            }
        )
        return raw_df, summary

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    @classmethod
    def from_params(
        cls,
        config: PreprocessConfig | Mapping[str, Any],
        params: pd.DataFrame,
    ) -> FeaturePreprocessor:
        """Rebuild a fitted preprocessor from its config and parameter table."""
        missing = [c for c in PARAM_COLUMNS if c not in params.columns]
        if missing:
            raise ValueError(f"Preprocessing parameters lack column(s): {missing}")
        prep = cls(config)
        params = params[PARAM_COLUMNS].copy()
        params["feature"] = params["feature"].astype(str)
        nonneg = params["nonnegative"]
        if nonneg.dtype == object:  # e.g. "True"/"False" strings
            nonneg = nonneg.map(
                lambda v: v if isinstance(v, bool) else str(v).strip() == "True"
            )
        params["nonnegative"] = nonneg.astype(bool)
        prep.params = params.reset_index(drop=True)
        return prep

    @classmethod
    def read_params_csv(cls, path) -> pd.DataFrame:
        """Read a parameter table written with ``params.to_csv(index=False)``.

        Uses round-trip float parsing so the parameters are bit-identical.
        """
        # pandas >= 3 parses floats exactly by default and deprecates the option.
        if int(pd.__version__.split(".")[0]) >= 3:
            return pd.read_csv(path)
        return pd.read_csv(path, float_precision="round_trip")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if self.params is None:
            raise RuntimeError("FeaturePreprocessor is not fitted; call fit() first.")

    def _check_columns(self, df: pd.DataFrame) -> None:
        self._check_fitted()
        columns = [str(c) for c in df.columns]
        if columns != self.feature_names:
            raise ValueError(
                "Columns do not match the fitted features (same names in the "
                "same order are required)."
            )

    @staticmethod
    def _as_finite_array(df: pd.DataFrame) -> np.ndarray:
        X = df.to_numpy(dtype=float)
        if not np.isfinite(X).all():
            raise ValueError(
                "Preprocessing requires finite values; impute or remove missing "
                "and infinite values first."
            )
        return X

    def _use_yeo_johnson(self, col: np.ndarray) -> bool:
        mode = self.config.yeo_johnson
        if mode == "all":
            return True
        if mode == "selected":
            skew = float(stats.skew(col)) if col.shape[0] >= 3 else 0.0
            return skew > self.config.skewness_threshold
        return False

    def _log2(self, X: np.ndarray) -> np.ndarray:
        if not self.config.log2:
            return X
        if (X < 0).any():
            raise ValueError("Input contains negative values; cannot apply log2.")
        return np.log2(X + 1)

    def _forward(self, X: np.ndarray) -> np.ndarray:
        p = self.params
        Y = self._log2(X)
        out = np.empty_like(Y, dtype=float)
        lambdas = p["yeo_johnson_lambda"].to_numpy(dtype=float)
        means = p["zscore_mean"].to_numpy(dtype=float)
        stds = p["zscore_std"].to_numpy(dtype=float)
        for j in range(Y.shape[1]):
            col = Y[:, j]
            if not np.isnan(lambdas[j]):
                col = yeo_johnson_forward(col, lambdas[j])
            out[:, j] = (col - means[j]) / stds[j]
        return out

    def _raw_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        f = float(self.config.bound_factor)
        raw_min = self.params["raw_min"].to_numpy(dtype=float)
        raw_max = self.params["raw_max"].to_numpy(dtype=float)
        lo = np.minimum(0.0, f * raw_min)
        hi = np.maximum(0.0, f * raw_max)
        lo[self.params["nonnegative"].to_numpy(dtype=bool)] = 0.0
        return lo, hi


def resolve_preprocessing(
    preprocessing: PreprocessConfig | Mapping[str, Any] | None,
    apply_log: bool | None,
) -> tuple[PreprocessConfig | None, bool]:
    """Reconcile the ``preprocessing`` and ``apply_log`` arguments.

    Returns ``(config_or_None, effective_log2)``:

    - Without *preprocessing*, ``apply_log=None`` means ``True`` (the
      historical default) and the legacy log2 path is used.
    - With *preprocessing*, log2 is taken from its ``"log2"`` key; when the
      key is absent, from *apply_log* (``None`` meaning ``False``).  An
      explicit *apply_log* that contradicts ``"log2"`` raises ``ValueError``.
    """
    if apply_log is not None and not isinstance(apply_log, bool):
        raise TypeError(f"apply_log must be True, False or None, got {apply_log!r}")
    if preprocessing is None:
        return None, True if apply_log is None else apply_log

    log2_given = isinstance(preprocessing, PreprocessConfig) or (
        isinstance(preprocessing, Mapping) and "log2" in preprocessing
    )
    config = PreprocessConfig.from_value(preprocessing)
    if log2_given:
        if apply_log is not None and apply_log != config.log2:
            raise ValueError(
                f"apply_log={apply_log} contradicts preprocessing log2="
                f"{config.log2}. Set log2 in 'preprocessing' only."
            )
    elif apply_log:
        config = PreprocessConfig.from_value({**config.to_dict(), "log2": True})
    return config, config.log2
