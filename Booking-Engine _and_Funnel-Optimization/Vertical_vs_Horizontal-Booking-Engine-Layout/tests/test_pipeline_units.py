import numpy as np
import pytest
from scipy import stats

from src.data.generator import encode_features, feature_columns, generate_sessions
from src.models import policy_evaluator as pe
from src.models.bayesian_ab import beta_binomial_ab
from src.models.frequentist_cuped import cuped, msprt_trajectory, two_proportion_ztest
from src.models.meta_learners import LEARNERS, build_learner
from src.utils.logger import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def df(cfg):
    return generate_sessions(cfg)


def test_generator_calibration(df, cfg):
    g = df.groupby("layout_variant")["converted"].mean()
    assert 0.0020 <= g[0] <= 0.0026 and 0.0030 <= g[1] <= 0.0036
    assert abs(df["p0_true"].mean() - 0.0023) < 1e-5 and abs(df["p1_true"].mean() - 0.0033) < 1e-5
    assert len(df) == 75000 and abs(df.layout_variant.mean() - 0.5) < 0.01


def test_funnel_is_nested(df):
    assert (df.step2_room_selected <= df.step1_date_selected).all()
    assert (df.step3_checkout_started <= df.step2_room_selected).all()
    assert (df.converted <= df.step3_checkout_started).all()
    assert (df.booking_value_usd[df.converted == 0] == 0).all()


def test_heterogeneity_direction(df):
    g = df.groupby(["device_type"]).true_cate.mean()
    assert g["mobile"] > g["desktop"]
    fam = df[df.traveler_segment == "family_multi_room"].true_cate.mean()
    ret_biz = df[(df.is_returning_guest == 1) & (df.device_type == "desktop") & (df.traveler_segment == "solo_business")].true_cate.mean()
    assert fam > ret_biz


def test_no_leakage_columns():
    cols = feature_columns()
    for bad in ("converted", "true_cate", "booking_value_usd", "layout_variant", "step1_date_selected", "time_to_book_sec"):
        assert not any(c.startswith(bad) for c in cols)


def test_cuped_reduces_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    t = rng.integers(0, 2, 20000)
    y = 2 * x + 0.3 * t + rng.normal(size=20000)
    r = cuped(y, t, x)
    assert r["variance_reduction"] > 0.6 and r["ci_width_adj"] < r["ci_width_raw"]
    assert abs(r["adjusted"]["ate"] - 0.3) < 0.1


def test_ztest_matches_scipy():
    y = np.r_[np.ones(30), np.zeros(970), np.ones(50), np.zeros(950)]
    t = np.r_[np.zeros(1000), np.ones(1000)]
    r = two_proportion_ztest(y, t)
    assert pytest.approx(r["ate"]) == 0.02
    assert r["p_value"] == pytest.approx(stats.chi2_contingency([[970, 30], [950, 50]], correction=False)[1], rel=1e-6)


def test_msprt_p_monotone_and_valid(df):
    tr = msprt_trajectory(df.converted.values, df.layout_variant.values)
    assert (np.diff(tr.p_always_valid.values) <= 1e-12).all()
    # under the null the always-valid p should rarely cross alpha
    rng = np.random.default_rng(1)
    hits = sum((msprt_trajectory(rng.random(20000) < 0.003, rng.integers(0, 2, 20000)).p_always_valid < .05).any() for _ in range(40))
    assert hits <= 4


def test_beta_binomial_closed_form():
    y = np.r_[np.ones(10), np.zeros(990), np.ones(10), np.zeros(990)]
    t = np.r_[np.zeros(1000), np.ones(1000)]
    r = beta_binomial_ab(y, t, 1, 1, 200000)
    assert r["prob_treatment_better"] == pytest.approx(0.5, abs=0.01)
    assert r["posterior_control"]["alpha"] == 11


def test_pehe_oracle_zero_and_qini_oracle_positive(df):
    assert pe.pehe(df.true_cate, df.true_cate) == 0
    q = pe.qini_metrics(df.true_cate.values, df.layout_variant.values, df.converted.values)
    rnd = pe.qini_metrics(np.random.default_rng(0).random(len(df)), df.layout_variant.values, df.converted.values)
    assert q["qini"] > rnd["qini"] - 1e-4


def test_ope_unbiased_on_randomised_data(df):
    n = len(df)
    pi = np.ones(n)
    v = pe.ope(pi, df.layout_variant.values, df.converted.values, np.full(n, df.converted.mean()), np.full(n, df.converted.mean()), np.full(n, .5))
    assert abs(v["IPS"] - df.p1_true.mean()) < 0.001 and abs(v["SNIPS"] - df.p1_true.mean()) < 0.001


@pytest.mark.parametrize("kind", list(LEARNERS))
def test_meta_learners_api(kind, df, cfg):
    d = df.sample(6000, random_state=0)
    X = encode_features(d).values
    cfg2 = {**cfg, "learners": {**cfg["learners"], "n_estimators": 20, "n_folds": 2}}
    m = build_learner(kind, "xgb", cfg2, 0, 0.5).fit(X, d.layout_variant.values, d.converted.values)
    p = m.predict(X[:50])
    assert p.shape == (50,) and np.isfinite(p).all()
