"""Property models with uncertainty, for any descriptor table.

Two models share one interface (``fit``, ``predict`` -> mean and standard
deviation, ``finetune``, ``cross_validate``, ``save`` / ``load``):

* :class:`EnsembleRegressor`, a bootstrap ensemble of gradient-boosted trees
  (a band-gap ensemble model, generalised). Fast and robust for thousands of
  points; the ensemble spread is the uncertainty.
* :class:`GPRegressor`, a Gaussian process with a Matern kernel and a noise
  term. Better for tens to a few hundred points (excitation energies,
  adsorption free energies), and its uncertainty grows away from the data.

For a correction to a cheap method (Δ-learning, for example TD-DFT minus sTDA
excitation energies), train on the difference and add it back to the cheap
value. :func:`conformal_scale` turns any model's spread into intervals with a
chosen coverage on held-out data.

Needs scikit-learn and joblib: ``pip install "reticore[ml]"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE, R^2 and rank correlations (Spearman, Kendall), ignoring NaNs."""
    from scipy.stats import kendalltau, spearmanr

    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    nan = float("nan")
    if len(y) == 0:
        return {"n": 0, "mae": nan, "rmse": nan, "r2": nan, "spearman": nan, "kendall": nan}
    ss = ((y - y.mean()) ** 2).sum()
    many = len(y) >= 3
    return {
        "n": int(len(y)),
        "mae": float(np.abs(y - p).mean()),
        "rmse": float(np.sqrt(((y - p) ** 2).mean())),
        "r2": float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else nan,
        "spearman": float(spearmanr(y, p).statistic) if many else nan,
        "kendall": float(kendalltau(y, p).statistic) if many else nan,
    }


@dataclass
class _Base:
    target: str = "y"
    feature_names: tuple[str, ...] | None = None
    clip_min: float | None = None
    seed: int = 0
    X_train: np.ndarray | None = field(default=None, repr=False)
    y_train: np.ndarray | None = field(default=None, repr=False)
    w_train: np.ndarray | None = field(default=None, repr=False)
    history: list[dict] = field(default_factory=list)

    # -- subclasses implement _fit(X, y, w) and _predict(X) -> (mean, std)

    def _check(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        if self.feature_names is not None and X.shape[1] != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} features, got {X.shape[1]}")
        return X

    def fit(self, X, y, sample_weight=None, label: str = "fit"):
        X = self._check(X)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        ok = ~np.isnan(y)
        X, y, w = X[ok], y[ok], w[ok]
        if len(y) < 2:
            raise ValueError("need at least two labelled points")
        self._fit(X, y, w)
        self.X_train, self.y_train, self.w_train = X, y, w
        self.history.append({"step": label, "n": int(len(y))})
        return self

    def finetune(self, X_new, y_new, weight: float = 5.0):
        """Refit on the stored data plus new points, up-weighting the new ones."""
        if self.X_train is None:
            raise RuntimeError("fit the model before fine-tuning")
        X_new = self._check(X_new)
        y_new = np.asarray(y_new, float)
        X = np.vstack([self.X_train, X_new])
        y = np.concatenate([self.y_train, y_new])
        w = np.concatenate([self.w_train, np.full(len(y_new), float(weight))])
        return self.fit(X, y, w, label=f"finetune(n_new={len(y_new)}, weight={weight})")

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation for each row of ``X``."""
        if self.X_train is None:
            raise RuntimeError("model is not trained")
        mean, std = self._predict(self._check(X))
        if self.clip_min is not None:
            mean = np.clip(mean, self.clip_min, None)
        return mean, std

    def _clone(self):
        raise NotImplementedError

    def cross_validate(self, X, y, n_splits: int = 5, groups: Sequence | None = None) -> dict:
        """K-fold (or group K-fold) metrics, uncertainty quality and per-point predictions."""
        from sklearn.model_selection import GroupKFold, KFold

        from .uncertainty import calibrate

        X, y = self._check(X), np.asarray(y, float)
        ok = ~np.isnan(y)
        X, y = X[ok], y[ok]
        g = None if groups is None else np.asarray(groups)[ok]
        n_splits = min(n_splits, len(y) if g is None else len(set(g)))
        splitter = (
            GroupKFold(n_splits=n_splits)
            if g is not None
            else KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        )
        pred, std = np.zeros_like(y), np.zeros_like(y)
        for tr, te in splitter.split(X, y, g):
            m = self._clone().fit(X[tr], y[tr])
            pred[te], std[te] = m.predict(X[te])
        res = regression_metrics(y, pred)
        if np.all(std > 0):
            res["calibration"] = calibrate(y, pred, std).to_dict()
        res["y_true"], res["y_pred"], res["y_std"] = y.tolist(), pred.tolist(), std.tolist()
        return res

    def save(self, path: str | Path) -> Path:
        import joblib

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p, compress=3)
        return p

    @classmethod
    def load(cls, path: str | Path):
        import joblib

        m = joblib.load(path)
        if not isinstance(m, cls):
            raise TypeError(f"{path} does not hold a {cls.__name__}")
        return m


@dataclass
class EnsembleRegressor(_Base):
    """Bootstrap ensemble of gradient-boosted trees; spread of members is the uncertainty."""

    n_members: int = 10
    max_iter: int = 400
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    members: list = field(default_factory=list, repr=False)

    def _member(self, k: int):
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            l2_regularization=1e-3,
            random_state=self.seed + k,
        )

    def _fit(self, X, y, w):
        rng = np.random.default_rng(self.seed)
        self.members = []
        for k in range(self.n_members):
            idx = rng.choice(len(y), size=len(y), replace=True, p=w / w.sum())
            self.members.append(self._member(k).fit(X[idx], y[idx]))

    def _predict(self, X):
        preds = np.array([m.predict(X) for m in self.members])
        if self.clip_min is not None:
            preds = np.clip(preds, self.clip_min, None)
        return preds.mean(axis=0), preds.std(axis=0)

    def _clone(self):
        return EnsembleRegressor(
            target=self.target,
            feature_names=self.feature_names,
            clip_min=self.clip_min,
            seed=self.seed,
            n_members=self.n_members,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
        )


@dataclass
class GPRegressor(_Base):
    """Gaussian process (Matern 5/2 with automatic relevance + white noise) on standardised data.

    Sample weights act through the noise: a point with weight w gets noise / w.
    """

    nu: float = 2.5
    n_restarts: int = 3
    model: object = field(default=None, repr=False)
    _xm: np.ndarray | None = field(default=None, repr=False)
    _xs: np.ndarray | None = field(default=None, repr=False)
    _ym: float = 0.0
    _ys: float = 1.0

    def _fit(self, X, y, w):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        self._xm, self._xs = X.mean(0), X.std(0)
        self._xs[self._xs == 0] = 1.0
        self._ym, self._ys = float(y.mean()), float(y.std() or 1.0)
        Xs, ys = (X - self._xm) / self._xs, (y - self._ym) / self._ys
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e3), nu=self.nu
        ) + WhiteKernel(1e-2, (1e-6, 1.0))
        import warnings

        from sklearn.exceptions import ConvergenceWarning

        with warnings.catch_warnings():
            # hyperparameters at a bound are normal with automatic relevance:
            # an irrelevant descriptor gets the largest length scale
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model = GaussianProcessRegressor(
                kernel=kernel,
                alpha=1e-8 / (w / w.mean()),
                n_restarts_optimizer=self.n_restarts,
                random_state=self.seed,
            ).fit(Xs, ys)

    def _predict(self, X):
        m, s = self.model.predict((X - self._xm) / self._xs, return_std=True)
        return m * self._ys + self._ym, s * self._ys

    def _clone(self):
        return GPRegressor(
            target=self.target,
            feature_names=self.feature_names,
            clip_min=self.clip_min,
            seed=self.seed,
            nu=self.nu,
            n_restarts=self.n_restarts,
        )


def conformal_scale(model, X_cal, y_cal, coverage: float = 0.9) -> float:
    """Factor q so that ``mean ± q * std`` covers ``coverage`` of new points.

    Normalised split conformal prediction: q is the finite-sample-corrected
    quantile of ``|y - mean| / std`` on calibration data the model has not
    seen. Valid whatever the model, if calibration and new points are
    exchangeable.
    """
    mean, std = model.predict(X_cal)
    y = np.asarray(y_cal, float)
    r = np.abs(y - mean) / np.maximum(std, 1e-12)
    n = len(r)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(r, level, method="higher"))
