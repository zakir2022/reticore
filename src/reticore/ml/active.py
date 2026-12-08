"""Active learning: which DFT runs to do next.

Given model predictions (mean and standard deviation) for candidates that
have not been computed, :func:`select` picks a batch that is informative
and not redundant, optionally under a core-hour budget. The tools then write
the chosen candidates as job bundles with :mod:`reticore.jobs`, run them,
add the results to the training set and repeat.

Strategies (``strategy=``):

``"uncertainty"``  largest standard deviation: improves the model where it knows least.
``"ucb"``          ``goal * mean + kappa * std``: good and uncertain candidates.
``"ei"``           expected improvement over the best value found so far.
``"greedy"``       best predicted value only (exploitation, for a final check).

``goal`` is ``"min"`` (for example limiting potential, formation energy) or
``"max"``. With features ``X``, the batch is diversified: each pick is
penalised by its similarity to candidates already chosen and to the training
data, so one batch does not spend its budget on near duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class Selection:
    indices: list[int]
    scores: list[float]
    cost: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def acquisition(
    mean,
    std,
    strategy: str = "ucb",
    goal: str = "min",
    kappa: float = 2.0,
    best: float | None = None,
    xi: float = 0.01,
) -> np.ndarray:
    """Acquisition score for every candidate (higher = run it sooner).

    >>> acquisition([1.0, 0.0], [0.1, 0.1], "greedy", goal="min").tolist()
    [-1.0, -0.0]
    """
    m, s = np.asarray(mean, float), np.maximum(np.asarray(std, float), 1e-12)
    if goal not in ("min", "max"):
        raise ValueError("goal must be 'min' or 'max'")
    sign = -1.0 if goal == "min" else 1.0
    if strategy == "uncertainty":
        return s.copy()
    if strategy == "greedy":
        return sign * m
    if strategy == "ucb":
        return sign * m + kappa * s
    if strategy == "ei":
        if best is None:
            best = float(m.min() if goal == "min" else m.max())
        imp = sign * (m - best) - xi
        z = imp / s
        return imp * norm.cdf(z) + s * norm.pdf(z)
    raise ValueError(f"unknown strategy {strategy!r}")


def _standardise(X, ref):
    mu, sd = ref.mean(0), ref.std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def select(
    mean,
    std,
    n: int,
    strategy: str = "ucb",
    goal: str = "min",
    X=None,
    X_train=None,
    diversity: float = 0.5,
    length_scale: float | None = None,
    cost=None,
    budget: float | None = None,
    exclude=None,
    **acq_kwargs,
) -> Selection:
    """Pick up to ``n`` candidates greedily by acquisition score.

    ``X`` (candidates x features) turns on diversity: a candidate's score is
    multiplied by ``1 - diversity * exp(-d^2 / 2 l^2)`` for its nearest chosen
    or training point at distance d (standardised features; ``l`` defaults to
    the median nearest-neighbour distance among candidates). ``cost`` per
    candidate (core-hours) with ``budget`` stops the batch when the next
    affordable pick would overrun. ``exclude`` lists indices never to pick.

    >>> select([3, 1, 2], [0.1, 0.1, 0.1], n=2, strategy="greedy").indices
    [1, 2]
    """
    a = acquisition(mean, std, strategy, goal, **acq_kwargs)
    # shift so that all scores are positive before the multiplicative penalty
    score = a - a.min() + 1e-9
    nc = len(score)
    c = np.zeros(nc) if cost is None else np.asarray(cost, float)
    blocked = np.zeros(nc, bool)
    if exclude is not None:
        blocked[list(exclude)] = True

    Z = Zt = None
    if X is not None and diversity > 0:
        X = np.asarray(X, float)
        ref = X if X_train is None else np.vstack([X, np.asarray(X_train, float)])
        Z = _standardise(X, ref)
        Zt = None if X_train is None else _standardise(np.asarray(X_train, float), ref)
        if length_scale is None:
            from scipy.spatial import cKDTree

            if len(Z) > 1:
                d, _ = cKDTree(Z).query(Z, k=2)
                length_scale = float(np.median(d[:, 1])) or 1.0
            else:
                length_scale = 1.0
        nearest = np.full(nc, np.inf)
        if Zt is not None and len(Zt):
            from scipy.spatial import cKDTree

            nearest, _ = cKDTree(Zt).query(Z, k=1)

    chosen, scores, spent = [], [], 0.0
    while len(chosen) < n:
        s = score.copy()
        if Z is not None:
            s *= 1 - diversity * np.exp(-(nearest**2) / (2 * length_scale**2))
        s[blocked] = -np.inf
        if budget is not None:
            s[spent + c > budget] = -np.inf
        k = int(np.argmax(s))
        if not np.isfinite(s[k]):
            break
        chosen.append(k)
        scores.append(float(a[k]))
        spent += float(c[k])
        blocked[k] = True
        if Z is not None:
            nearest = np.minimum(nearest, np.linalg.norm(Z - Z[k], axis=1))
    return Selection(chosen, scores, spent)
