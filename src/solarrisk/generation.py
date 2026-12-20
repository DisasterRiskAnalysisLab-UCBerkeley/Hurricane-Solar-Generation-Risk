"""Solar generation during a hurricane at one site (Ceferino & Lin, 2023, Eqs. 1-19).

The site's generation is driven by two compounding effects:

* hurricane clouds reduce irradiance, I^h = I * exp(f(R, C))       (Eq. 17)
* high winds can make the panel fail at time t_d, after which it
  generates nothing (F = 0)                                          (Eqs. 6, 19)

All series are on a regular time grid with step ``dt_hours``; index 0 is the
start of the analysis window (e.g. 24 h before landfall).
"""

from __future__ import annotations

from dataclasses import dataclass

import ghidecay
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

# Rooftop fragility used in the paper (Eq. 19): maximum a posteriori estimates
# from Ceferino, Lin & Xi (2023), 3-s gust in m/s.
FRAGILITY_THETA = 80.0
FRAGILITY_BETA = 0.32


def cloud_decay(distance_km: ArrayLike, category: ArrayLike, roci_km: ArrayLike) -> np.ndarray:
    """Log reduction f of irradiance at each time step (Eq. 18).

    Uses the f4 / ROCI model of Ceferino, Lin & Xi (2022) via ``ghidecay``.
    Steps with no storm (``roci_km`` = 0 or category < 0) give f = 0.
    """
    return ghidecay.decay(distance_km, category, roci_km)


def panel_failure_probability(gust_ms: ArrayLike, theta: float = FRAGILITY_THETA,
                              beta: float = FRAGILITY_BETA) -> np.ndarray:
    """Fragility function, Eq. (19): q = Phi(ln(W/theta) / beta), W = 3-s gust (m/s)."""
    w = np.asarray(gust_ms, dtype=float)
    q = np.zeros_like(w)
    pos = w > 0
    q[pos] = norm.cdf(np.log(w[pos] / theta) / beta)
    return q


def normal_irradiance(median: ArrayLike, log_std: ArrayLike, n_sim: int,
                      seed: int | None = None) -> np.ndarray:
    """Random realizations of irradiance under normal conditions.

    ``median`` and ``log_std`` are series over the time grid (e.g. the site's
    median GHI and its logarithmic standard deviation for each month and time
    of day). Each step is drawn independently from a lognormal distribution.
    Returns an array of shape (n_sim, n_steps).
    """
    med = np.asarray(median, dtype=float)
    ls = np.asarray(log_std, dtype=float)
    rng = np.random.default_rng(seed)
    return med * np.exp(ls * rng.standard_normal((n_sim, med.size)))


def sample_failure_times(q: ArrayLike, n_sim: int, seed: int | None = None) -> np.ndarray:
    """Time step at which the panel fails in each simulation (or -1 if it survives).

    Following the paper, the panel fails with probability q_max (the largest
    failure probability during the storm), and the time of failure is drawn
    with probability proportional to q at each step.
    """
    q = np.asarray(q, dtype=float)
    rng = np.random.default_rng(seed)
    qmax = float(q.max()) if q.size else 0.0
    t_d = np.full(n_sim, -1, dtype=int)
    if qmax <= 0:
        return t_d
    fails = rng.random(n_sim) < qmax
    t_d[fails] = rng.choice(q.size, size=int(fails.sum()), p=q / q.sum())
    return t_d


@dataclass(frozen=True)
class SiteSimulation:
    """Irradiance (or, times panel area x efficiency, power) at one site."""

    dt_hours: float
    normal: np.ndarray        # I, counterfactual without the hurricane   (n_sim, n_steps)
    clouds: np.ndarray        # I^h, hurricane clouds only, panel intact  (n_sim, n_steps)
    clouds_damage: np.ndarray  # F I^h, clouds and panel damage          (n_sim, n_steps)
    failure_step: np.ndarray  # t_d index per simulation, -1 if no failure

    def energy(self, which: str = "clouds_damage") -> np.ndarray:
        """Cumulative energy E(t_f) for each end time t_f = (k + 1) dt (Eq. 1)."""
        return np.cumsum(getattr(self, which), axis=1) * self.dt_hours

    def reduction_factors(self) -> tuple[np.ndarray, np.ndarray]:
        """A_c and A_d as functions of t_f (Eqs. 10-11), shape (n_sim, n_steps).

        A_c = E_bar / E_clouds and A_d = E_clouds / E, so A_c * A_d = E_bar / E
        (Eq. 3). Where a cumulative energy is 0 (night before any sunlight),
        the factor is set to 1; after a failure with no further generation
        A_d is infinite (Eq. 16).
        """
        e0, ec, e = (self.energy(k) for k in ("normal", "clouds", "clouds_damage"))
        with np.errstate(divide="ignore", invalid="ignore"):
            a_c = np.where(ec > 0, e0 / ec, 1.0)
            a_d = np.where(ec > 0, ec / e, 1.0)
        return a_c, a_d


def simulate_site(
    normal_irradiance: ArrayLike,
    distance_km: ArrayLike,
    category: ArrayLike,
    roci_km: ArrayLike,
    gust_ms: ArrayLike,
    dt_hours: float = 2.0,
    fragility: tuple[float, float] = (FRAGILITY_THETA, FRAGILITY_BETA),
    seed: int | None = None,
) -> SiteSimulation:
    """Simulate solar generation at a site during one storm.

    Parameters
    ----------
    normal_irradiance : array (n_sim, n_steps) or (n_steps,)
        Irradiance without the hurricane (counterfactual), e.g. from
        :func:`normal_irradiance`. One row per simulation.
    distance_km, category, roci_km, gust_ms : arrays (n_steps,)
        Storm state at each step, as seen from the site: distance to the
        storm center, Saffir-Simpson category (0 = tropical storm, -1 = no
        storm or weaker), radius of outermost closed isobar, and 3-s gust at
        the site (m/s). Steps before the storm exists should have
        ``roci_km = 0`` and ``gust_ms = 0``.
    dt_hours : float
        Time step.
    fragility : (theta, beta)
        Fragility parameters, Eq. (19). Defaults to the paper's rooftop values.
    """
    I0 = np.atleast_2d(np.asarray(normal_irradiance, dtype=float))
    n_sim, n_steps = I0.shape
    for name, arr in [("distance_km", distance_km), ("category", category),
                      ("roci_km", roci_km), ("gust_ms", gust_ms)]:
        if np.asarray(arr).shape != (n_steps,):
            raise ValueError(f"{name} must have shape ({n_steps},)")

    f = cloud_decay(distance_km, category, roci_km)
    Ih = I0 * np.exp(f)
    q = panel_failure_probability(gust_ms, *fragility)
    t_d = sample_failure_times(q, n_sim, seed=seed)
    alive = np.ones((n_sim, n_steps))
    for s, t in enumerate(t_d):
        if t >= 0:
            alive[s, t:] = 0.0
    return SiteSimulation(dt_hours, I0, Ih, Ih * alive, t_d)
