import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones

from reticore.ml import Committee, acquisition, calibrate, flag_uncertain, select
from reticore.ml.tabular import EnsembleRegressor, GPRegressor, conformal_scale, regression_metrics


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 3))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.05, n)
    return X, y


# ----------------------------------------------------------------- committee


def test_committee_mean_and_spread():
    a = bulk("Cu", "fcc", a=3.6).repeat(2)
    a.rattle(0.05, seed=2)
    c = Committee([EMT(), LennardJones(sigma=2.3, epsilon=0.4, rc=5.0)])
    a.calc = c
    e = a.get_potential_energy()
    es = c.results["energies"]
    assert e == pytest.approx(es.mean())
    assert c.results["energy_std"] == pytest.approx(es.std())
    assert c.results["forces_std"].shape == (len(a),)
    assert a.get_forces().shape == (len(a), 3)
    same = Committee([EMT(), EMT()])
    assert flag_uncertain([a], same, 1e-6) == [False]
    assert flag_uncertain([a], c, 1e-6) == [True]
    with pytest.raises(ValueError):
        Committee([EMT()])


def test_calibrate_recovers_scale_and_coverage():
    rng = np.random.default_rng(1)
    s = rng.uniform(0.1, 1.0, 5000)
    err = rng.normal(0, 3 * s)
    cal = calibrate(err, np.zeros_like(err), s)
    assert cal.scale == pytest.approx(3.0, rel=0.05)
    assert cal.coverage_1sigma == pytest.approx(0.683, abs=0.03)
    assert cal.coverage_2sigma == pytest.approx(0.954, abs=0.02)
    assert cal.spearman > 0.3


# ----------------------------------------------------------------- tabular


@pytest.mark.parametrize("cls", [EnsembleRegressor, GPRegressor])
def test_models_fit_predict_and_cv(cls, tmp_path):
    X, y = _data()
    kw = {"n_members": 4, "max_iter": 100} if cls is EnsembleRegressor else {"n_restarts": 0}
    m = cls(feature_names=("a", "b", "c"), **kw).fit(X[:100], y[:100])
    mean, std = m.predict(X[100:])
    assert regression_metrics(y[100:], mean)["mae"] < 0.3
    assert (std >= 0).all()
    with pytest.raises(ValueError):
        m.predict(X[:, :2])
    cv = cls(**kw).cross_validate(X, y, n_splits=3)
    assert cv["r2"] > 0.7 and len(cv["y_pred"]) == len(y)
    assert "calibration" in cv
    p = m.save(tmp_path / "m.joblib")
    assert np.allclose(cls.load(p).predict(X[:5])[0], m.predict(X[:5])[0])


def test_gp_uncertainty_grows_away_from_data():
    X, y = _data(60)
    m = GPRegressor(n_restarts=0).fit(X, y)
    _, s_in = m.predict(X[:5])
    _, s_out = m.predict(X[:5] + 10.0)
    assert (s_out > 3 * s_in).all()


def test_finetune_upweights_new_points_and_clip():
    X, y = _data(80)
    m = EnsembleRegressor(n_members=3, max_iter=50, clip_min=0.0).fit(X, y)
    assert (m.predict(X)[0] >= 0).all()
    m.finetune(X[:5], y[:5] + 1.0, weight=10)
    assert len(m.X_train) == 85 and m.w_train[-1] == 10
    assert m.history[-1]["step"].startswith("finetune")
    with pytest.raises(RuntimeError):
        EnsembleRegressor().finetune(X, y)


def test_group_cv_and_conformal():
    X, y = _data(90)
    groups = np.repeat(np.arange(9), 10)
    cv = EnsembleRegressor(n_members=3, max_iter=50).cross_validate(X, y, 3, groups=groups)
    assert cv["n"] == 90
    m = GPRegressor(n_restarts=0).fit(X[:60], y[:60])
    q = conformal_scale(m, X[60:], y[60:], coverage=0.9)
    mean, std = m.predict(X[60:])
    assert (np.abs(y[60:] - mean) <= q * std + 1e-12).mean() >= 0.9


# ----------------------------------------------------------------- active learning


def test_acquisition_strategies():
    mean, std = np.array([0.0, 1.0, 0.5]), np.array([0.1, 0.5, 1.0])
    assert np.argmax(acquisition(mean, std, "uncertainty")) == 2
    assert np.argmax(acquisition(mean, std, "greedy", "min")) == 0
    assert np.argmax(acquisition(mean, std, "greedy", "max")) == 1
    ei = acquisition(mean, std, "ei", "min", best=0.0)
    assert (ei >= 0).all() and np.argmax(ei) == 2
    with pytest.raises(ValueError):
        acquisition(mean, std, "nope")
    with pytest.raises(ValueError):
        acquisition(mean, std, "ucb", goal="lowest")


def test_select_budget_exclude_and_diversity():
    mean = np.zeros(6)
    std = np.array([1.0, 0.99, 0.98, 0.2, 0.1, 0.05])
    # candidates 0, 1, 2 are near duplicates; 3 is far away
    X = np.array([[0, 0], [0.01, 0], [0.02, 0], [5, 5], [9, 0], [0, 9]], float)
    plain = select(mean, std, 2, "uncertainty")
    assert plain.indices == [0, 1]
    div = select(mean, std, 2, "uncertainty", X=X, diversity=0.9, length_scale=0.5)
    assert div.indices[0] == 0 and div.indices[1] not in (1, 2)
    ex = select(mean, std, 2, "uncertainty", exclude=[0])
    assert 0 not in ex.indices
    cost = np.array([10, 1, 1, 1, 1, 1])
    b = select(mean, std, 6, "uncertainty", cost=cost, budget=3)
    assert b.cost <= 3 and 0 not in b.indices and len(b.indices) == 3
    # training data near candidate 0 pushes it down
    t = select(mean, std, 1, "uncertainty", X=X, X_train=[[0, 0]], diversity=1.0, length_scale=0.5)
    assert t.indices[0] not in (0, 1, 2)
