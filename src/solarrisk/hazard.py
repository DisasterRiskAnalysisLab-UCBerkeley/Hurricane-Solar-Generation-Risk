"""Return periods of generation losses from Monte Carlo storm simulations (Eq. 20)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import chi2


def exceedance_rates(values: ArrayLike, n_years: float, confidence: float | None = 0.95):
    """Empirical annual exceedance rates of a loss metric (Eq. 20).

    ``values`` holds one value per simulation (e.g. A_c * A_d at a fixed t_f)
    for ``n_years`` equivalent years of simulated storm activity. Simulations
    in which no storm affects the site can be omitted if ``n_years`` is still
    the total simulated time. If each storm was simulated ``k`` times, pass
    ``n_years * k``.

    Returns ``(sorted_values, rate)`` with values in decreasing order and
    ``rate[i]`` the rate of exceeding ``sorted_values[i]``; with
    ``confidence``, also ``(lower, upper)`` bounds from chi-square limits for
    Poisson rates (Ulm, 1990).
    """
    v = -np.sort(-np.asarray(values, dtype=float).ravel())
    k = np.arange(1, v.size + 1)
    rate = k / n_years
    if confidence is None:
        return v, rate
    a = 1 - confidence
    lower = chi2.ppf(a / 2, 2 * k) / 2 / n_years
    upper = chi2.ppf(1 - a / 2, 2 * (k + 1)) / 2 / n_years
    return v, rate, (lower, upper)


def value_at_return_period(values: ArrayLike, return_period: float, n_years: float) -> float:
    """Loss metric with annual exceedance rate closest to 1 / return_period."""
    v, rate = exceedance_rates(values, n_years, confidence=None)
    return float(v[np.abs(rate - 1.0 / return_period).argmin()])
