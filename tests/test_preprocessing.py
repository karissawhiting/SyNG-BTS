"""Tests for syng_bts.preprocessing (log2 / Yeo-Johnson / z-score and inverse)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import PowerTransformer

from syng_bts.preprocessing import (
    PARAM_COLUMNS,
    FeaturePreprocessor,
    PreprocessConfig,
    resolve_preprocessing,
    yeo_johnson_forward,
    yeo_johnson_inverse,
    yeo_johnson_invertible_bounds,
)


@pytest.fixture
def mixed_data():
    """Skewed non-negative columns plus signed columns, 60 rows."""
    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame(
        {
            "skewed": rng.lognormal(0.0, 1.0, n),
            "counts": rng.poisson(5.0, n).astype(float),
            "signed": rng.normal(0.0, 3.0, n),
            "heavy_signed": rng.standard_t(3, n) * 100,
        },
        index=[f"s{i}" for i in range(n)],
    )


@pytest.fixture
def nonneg_data(mixed_data):
    return mixed_data[["skewed", "counts"]]


# =========================================================================
# PreprocessConfig
# =========================================================================
class TestPreprocessConfig:
    def test_defaults(self):
        cfg = PreprocessConfig.from_value({})
        assert cfg.log2 is False
        assert cfg.yeo_johnson is False
        assert cfg.zscore is False
        assert cfg.nonnegative == ()
        assert cfg.clip_mode == "bounds"
        assert cfg.bound_factor == 2.0

    def test_round_trip(self):
        d = {
            "log2": True,
            "yeo_johnson": "selected",
            "skewness_threshold": 0.5,
            "zscore": True,
            "nonnegative": ["a", "b"],
            "inverse": {"clip_mode": "invertible", "bound_factor": 3.0},
        }
        cfg = PreprocessConfig.from_value(d)
        assert cfg.to_dict() == d
        assert PreprocessConfig.from_value(cfg.to_dict()) == cfg

    def test_yeo_johnson_none_means_off(self):
        assert PreprocessConfig.from_value({"yeo_johnson": None}).yeo_johnson is False

    @pytest.mark.parametrize(
        "value, match",
        [
            ({"zscale": True}, "Unknown preprocessing option"),
            ({"inverse": {"mode": "bounds"}}, "Unknown inverse option"),
            ({"yeo_johnson": True}, "'yeo_johnson' must be"),
            ({"yeo_johnson": "some"}, "'yeo_johnson' must be"),
            ({"zscore": 1}, "'zscore' must be"),
            ({"log2": "yes"}, "'log2' must be"),
            ({"inverse": {"clip_mode": "none"}}, "clip_mode"),
            ({"inverse": {"bound_factor": 0}}, "bound_factor"),
            ({"inverse": {"bound_factor": float("inf")}}, "bound_factor"),
            ({"nonnegative": "a"}, "list of column names"),
            ({"nonnegative": ["a", "a"]}, "duplicate"),
            ({"skewness_threshold": float("nan")}, "skewness_threshold"),
        ],
    )
    def test_invalid(self, value, match):
        with pytest.raises(ValueError, match=match):
            PreprocessConfig.from_value(value)

    def test_wrong_type(self):
        with pytest.raises(TypeError):
            PreprocessConfig.from_value(["zscore"])


# =========================================================================
# Yeo-Johnson helpers
# =========================================================================
class TestYeoJohnsonHelpers:
    @pytest.mark.parametrize("lam", [-3.0, -0.5, 0.0, 0.7, 1.0, 2.0, 2.5, 4.0])
    def test_forward_matches_sklearn(self, lam):
        x = np.linspace(-5, 5, 41)
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        pt.fit(x.reshape(-1, 1))
        pt.lambdas_ = np.array([lam])
        expected = pt.transform(x.reshape(-1, 1)).ravel()
        np.testing.assert_allclose(yeo_johnson_forward(x, lam), expected, rtol=1e-12)

    @pytest.mark.parametrize("lam", [-3.0, -0.5, 0.0, 0.7, 1.0, 2.0, 2.5, 4.0])
    def test_inverse_round_trip(self, lam):
        x = np.linspace(-5, 5, 41)
        y = yeo_johnson_forward(x, lam)
        np.testing.assert_allclose(yeo_johnson_inverse(y, lam), x, atol=1e-9)

    def test_invertible_bounds_sides(self):
        assert yeo_johnson_invertible_bounds(1.0) == (-np.inf, np.inf)
        lo, hi = yeo_johnson_invertible_bounds(-2.0)
        assert lo == -np.inf and hi < 0.5  # asymptote at -1/lam = 0.5
        lo, hi = yeo_johnson_invertible_bounds(3.0)
        assert hi == np.inf and lo > -1.0  # asymptote at 1/(2-lam) = -1

    @pytest.mark.parametrize("lam", [-9998.0, -20.0, -0.5, 2.5, 50.0, 2647.0])
    def test_inverse_finite_at_bounds(self, lam):
        lo, hi = yeo_johnson_invertible_bounds(lam)
        edge = np.array([v for v in (lo, hi) if np.isfinite(v)])
        assert np.isfinite(yeo_johnson_inverse(edge, lam)).all()


# =========================================================================
# Fit / transform / inverse
# =========================================================================
CONFIGS = {
    "zscore": {"zscore": True},
    "yj_all": {"yeo_johnson": "all"},
    "yj_zscore": {"yeo_johnson": "all", "zscore": True},
    "yj_selected_zscore": {"yeo_johnson": "selected", "zscore": True},
}


class TestFeaturePreprocessor:
    @pytest.mark.parametrize("name", list(CONFIGS))
    def test_round_trip_signed_data(self, mixed_data, name):
        prep = FeaturePreprocessor(CONFIGS[name])
        z = prep.fit_transform(mixed_data)
        assert list(z.columns) == list(mixed_data.columns)
        assert list(z.index) == list(mixed_data.index)
        raw, summary = prep.inverse_transform(z)
        np.testing.assert_allclose(raw.to_numpy(), mixed_data.to_numpy(), rtol=1e-8)
        assert (
            summary[["n_clipped_low", "n_clipped_high", "n_nonfinite"]].sum().sum() == 0
        )

    @pytest.mark.parametrize(
        "cfg",
        [
            {"log2": True},
            {"log2": True, "zscore": True},
            {"log2": True, "yeo_johnson": "all", "zscore": True},
        ],
    )
    def test_round_trip_log2(self, nonneg_data, cfg):
        prep = FeaturePreprocessor(cfg)
        z = prep.fit_transform(nonneg_data)
        raw, _ = prep.inverse_transform(z)
        np.testing.assert_allclose(raw.to_numpy(), nonneg_data.to_numpy(), rtol=1e-8)

    def test_log2_rejects_negative_values(self, mixed_data):
        with pytest.raises(ValueError, match="negative values"):
            FeaturePreprocessor({"log2": True}).fit(mixed_data)

    def test_zscore_moments(self, mixed_data):
        z = FeaturePreprocessor({"yeo_johnson": "all", "zscore": True}).fit_transform(
            mixed_data
        )
        np.testing.assert_allclose(z.mean().to_numpy(), 0.0, atol=1e-10)
        np.testing.assert_allclose(z.std(ddof=0).to_numpy(), 1.0, atol=1e-10)

    def test_constant_column_keeps_unit_std(self):
        df = pd.DataFrame({"c": [3.0] * 10, "x": np.arange(10.0)})
        prep = FeaturePreprocessor({"zscore": True}).fit(df)
        assert prep.params.loc[0, "zscore_std"] == 1.0

    def test_lambda_matches_sklearn(self, mixed_data):
        prep = FeaturePreprocessor({"yeo_johnson": "all"}).fit(mixed_data)
        pt = PowerTransformer(method="yeo-johnson", standardize=False).fit(mixed_data)
        np.testing.assert_allclose(
            prep.params["yeo_johnson_lambda"].to_numpy(), pt.lambdas_, rtol=1e-12
        )

    def test_selected_uses_skewness_threshold(self, mixed_data):
        prep = FeaturePreprocessor(
            {"yeo_johnson": "selected", "skewness_threshold": 1.0}
        ).fit(mixed_data)
        lam = prep.params.set_index("feature")["yeo_johnson_lambda"]
        skew = mixed_data.skew()  # bias-corrected, same sign/order of magnitude
        assert np.isfinite(lam["skewed"]) and skew["skewed"] > 1.0
        assert np.isnan(lam["signed"]) and abs(skew["signed"]) < 1.0

    def test_params_table(self, mixed_data):
        prep = FeaturePreprocessor({"yeo_johnson": "all", "zscore": True}).fit(
            mixed_data
        )
        assert list(prep.params.columns) == PARAM_COLUMNS
        assert prep.params["feature"].tolist() == list(mixed_data.columns)
        np.testing.assert_allclose(prep.params["raw_min"], mixed_data.min())
        np.testing.assert_allclose(prep.params["raw_max"], mixed_data.max())

    def test_transform_before_fit_raises(self, mixed_data):
        with pytest.raises(RuntimeError, match="not fitted"):
            FeaturePreprocessor({"zscore": True}).transform(mixed_data)

    def test_column_mismatch_raises(self, mixed_data):
        prep = FeaturePreprocessor({"zscore": True}).fit(mixed_data)
        with pytest.raises(ValueError, match="Columns do not match"):
            prep.transform(mixed_data[mixed_data.columns[::-1]])

    def test_nonfinite_input_raises(self, mixed_data):
        bad = mixed_data.copy()
        bad.iloc[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            FeaturePreprocessor({"zscore": True}).fit(bad)


# =========================================================================
# Non-negative features
# =========================================================================
class TestNonnegative:
    def test_model_space_min_is_image_of_zero(self, mixed_data):
        prep = FeaturePreprocessor(
            {"yeo_johnson": "all", "zscore": True, "nonnegative": ["skewed", "counts"]}
        ).fit(mixed_data)
        p = prep.params.set_index("feature")
        # Yeo-Johnson maps 0 to 0, so the bound is -mean/std.
        for col in ("skewed", "counts"):
            expected = -p.loc[col, "zscore_mean"] / p.loc[col, "zscore_std"]
            assert p.loc[col, "model_space_min"] == pytest.approx(expected)
        assert np.isnan(p.loc["signed", "model_space_min"])
        assert p["nonnegative"].tolist() == [True, True, False, False]

    def test_clamp_raises_values_below_bound(self, mixed_data):
        prep = FeaturePreprocessor(
            {"yeo_johnson": "all", "zscore": True, "nonnegative": ["skewed"]}
        ).fit(mixed_data)
        z = prep.transform(mixed_data)
        z.loc[:, :] = -50.0
        clamped = prep.clamp_nonnegative(z)
        lower = prep.params.set_index("feature").loc["skewed", "model_space_min"]
        assert (clamped["skewed"] == lower).all()
        assert (clamped["signed"] == -50.0).all()  # not listed, untouched
        raw, _ = prep.inverse_transform(clamped)
        assert raw["skewed"].abs().max() < 1e-9  # back to raw 0

    def test_unknown_column_raises(self, mixed_data):
        with pytest.raises(ValueError, match="not in the data"):
            FeaturePreprocessor({"nonnegative": ["nope"]}).fit(mixed_data)

    def test_column_with_negative_values_raises(self, mixed_data):
        with pytest.raises(ValueError, match="contain negative values"):
            FeaturePreprocessor({"nonnegative": ["signed"]}).fit(mixed_data)


# =========================================================================
# Clipping before the inverse
# =========================================================================
class TestInverseClipping:
    def _extreme(self, prep, df, value):
        z = prep.transform(df)
        z.loc[:, :] = value
        return z

    def test_bounds_mode_limits_to_factor_times_range(self, mixed_data):
        cfg = {
            "yeo_johnson": "all",
            "zscore": True,
            "nonnegative": ["skewed", "counts"],
            "inverse": {"clip_mode": "bounds", "bound_factor": 2.0},
        }
        prep = FeaturePreprocessor(cfg).fit(mixed_data)
        hi_raw, hi_summary = prep.inverse_transform(
            self._extreme(prep, mixed_data, 1e3)
        )
        lo_raw, lo_summary = prep.inverse_transform(
            self._extreme(prep, mixed_data, -1e3)
        )
        mx, mn = mixed_data.max(), mixed_data.min()
        for col in mixed_data.columns:
            assert hi_raw[col].max() <= max(0.0, 2 * mx[col]) + 1e-9
            assert lo_raw[col].min() >= min(0.0, 2 * mn[col]) - 1e-9
        assert (lo_raw[["skewed", "counts"]] >= 0).all().all()
        assert (
            np.isfinite(hi_raw.to_numpy()).all()
            and np.isfinite(lo_raw.to_numpy()).all()
        )
        assert (hi_summary["n_clipped_high"] == len(mixed_data)).all()
        assert (lo_summary["n_clipped_low"] == len(mixed_data)).all()

    def test_invertible_mode_only_enforces_invertibility(self, mixed_data):
        cfg = {
            "yeo_johnson": "all",
            "zscore": True,
            "nonnegative": ["skewed"],
            "inverse": {"clip_mode": "invertible"},
        }
        prep = FeaturePreprocessor(cfg).fit(mixed_data)
        raw, summary = prep.inverse_transform(self._extreme(prep, mixed_data, -20.0))
        assert (raw["skewed"] >= 0).all()
        assert np.isfinite(raw.to_numpy()).all()
        assert summary.set_index("feature").loc["skewed", "n_clipped_low"] == len(
            mixed_data
        )

    def test_negative_lambda_upper_asymptote(self):
        # Left-skewed data get lambda > 1; right-skewed with a long tail get
        # lambda < 0, whose inverse is only finite below -1/lambda.
        rng = np.random.default_rng(3)
        df = pd.DataFrame({"x": rng.lognormal(0.0, 2.0, 200)})
        prep = FeaturePreprocessor(
            {"yeo_johnson": "all", "inverse": {"clip_mode": "invertible"}}
        ).fit(df)
        lam = prep.params.loc[0, "yeo_johnson_lambda"]
        assert lam < 0
        z = pd.DataFrame({"x": [-1.0 / lam + 5.0]})  # beyond the asymptote
        raw, summary = prep.inverse_transform(z)
        assert np.isfinite(raw.to_numpy()).all()
        assert summary.loc[0, "n_clipped_high"] == 1

    def test_bounds_with_log2(self, nonneg_data):
        prep = FeaturePreprocessor(
            {"log2": True, "zscore": True, "nonnegative": ["skewed", "counts"]}
        ).fit(nonneg_data)
        hi_raw, _ = prep.inverse_transform(self._extreme(prep, nonneg_data, 1e3))
        lo_raw, _ = prep.inverse_transform(self._extreme(prep, nonneg_data, -1e3))
        np.testing.assert_allclose(
            hi_raw.max().to_numpy(), 2 * nonneg_data.max().to_numpy()
        )
        assert (lo_raw.to_numpy() >= 0).all()


# =========================================================================
# Serialization
# =========================================================================
class TestSerialization:
    def test_params_csv_round_trip_is_exact(self, mixed_data, tmp_path):
        cfg = {"yeo_johnson": "all", "zscore": True, "nonnegative": ["skewed"]}
        prep = FeaturePreprocessor(cfg).fit(mixed_data)
        path = tmp_path / "params.csv"
        prep.params.to_csv(path, index=False)
        rebuilt = FeaturePreprocessor.from_params(
            prep.config.to_dict(), FeaturePreprocessor.read_params_csv(path)
        )
        pd.testing.assert_frame_equal(rebuilt.params, prep.params)
        pd.testing.assert_frame_equal(
            rebuilt.transform(mixed_data), prep.transform(mixed_data)
        )

    def test_from_params_missing_column(self, mixed_data):
        prep = FeaturePreprocessor({"zscore": True}).fit(mixed_data)
        with pytest.raises(ValueError, match="lack column"):
            FeaturePreprocessor.from_params(
                prep.config, prep.params.drop(columns=["raw_max"])
            )


# =========================================================================
# apply_log / preprocessing reconciliation
# =========================================================================
class TestResolvePreprocessing:
    def test_legacy_default(self):
        assert resolve_preprocessing(None, None) == (None, True)
        assert resolve_preprocessing(None, False) == (None, False)

    def test_preprocessing_without_log2_key(self):
        cfg, log2 = resolve_preprocessing({"zscore": True}, None)
        assert log2 is False and cfg.log2 is False
        cfg, log2 = resolve_preprocessing({"zscore": True}, True)
        assert log2 is True and cfg.log2 is True
        cfg, log2 = resolve_preprocessing({"zscore": True}, False)
        assert log2 is False

    def test_preprocessing_with_log2_key(self):
        cfg, log2 = resolve_preprocessing({"log2": True}, None)
        assert log2 is True
        cfg, log2 = resolve_preprocessing({"log2": True}, True)
        assert log2 is True

    def test_contradiction_raises(self):
        with pytest.raises(ValueError, match="contradicts"):
            resolve_preprocessing({"log2": False, "zscore": True}, True)

    def test_bad_apply_log_type(self):
        with pytest.raises(TypeError):
            resolve_preprocessing(None, "yes")
