import numpy as np
import pytest

import solarrisk as sr

N = 60  # 5 days of 2-h steps


def calm_storm(n=N):
    """No storm at all."""
    return np.full(n, 1e4), np.full(n, -1), np.zeros(n), np.zeros(n)


def strong_passage(n=N, t0=12):
    """Cat-4 storm passing close to the site at step t0, then dissipating."""
    k = np.arange(n)
    dist = np.abs(k - t0) * 40.0 + 10.0
    cat = np.where(k <= t0 + 6, 4, -1)
    roci = np.where(cat >= 0, 450.0, 0.0)
    gust = np.where(k <= t0 + 6, 95.0 * np.exp(-((k - t0) / 3.0) ** 2), 0.0)
    return dist, cat, roci, gust


def daylight(n=N, n_sim=200, seed=0):
    hours = (np.arange(n) * 2) % 24
    med = np.clip(900 * np.sin(np.pi * (hours - 6) / 12), 0, None)
    return sr.normal_irradiance(med, np.where(med > 0, 0.3, 0.0), n_sim, seed=seed)


def test_fragility_matches_paper():
    # Section "Damage to Panels": q = 0.02 for a Category-1 gust of 42 m/s,
    # and q = 0.4 for a Category-4 gust of 74 m/s.
    q = sr.panel_failure_probability([42.0, 74.0, 80.0, 0.0])
    np.testing.assert_allclose(q[:3], [0.02, 0.40, 0.5], atol=0.005)
    assert q[3] == 0.0


def test_cloud_decay_uses_published_eq18():
    # Eq. 18: f = (0.0965C + 1.97) ln[(R + 1.15 - 0.126C) / (2.48 - 0.139C)]
    f = sr.cloud_decay(250.0, 4, 500.0)
    C, R = 4, 0.5
    expected = (0.0965 * C + 1.97) * np.log((R + 1.15 - 0.126 * C) / (2.48 - 0.139 * C))
    assert float(f) == pytest.approx(expected, abs=0.01)
    # No storm (ROCI = 0) or weaker than a tropical storm: no decay
    np.testing.assert_array_equal(sr.cloud_decay([100.0, 100.0], [3, -1], [0.0, 400.0]), [0.0, 0.0])


def test_no_storm_means_no_losses():
    I0 = daylight()
    sim = sr.simulate_site(I0, *calm_storm(), seed=0)
    a_c, a_d = sim.reduction_factors()
    np.testing.assert_allclose(a_c, 1.0)
    np.testing.assert_allclose(a_d, 1.0)
    assert np.all(sim.failure_step == -1)


def test_reduction_factor_identity():
    sim = sr.simulate_site(daylight(), *strong_passage(), seed=1)
    a_c, a_d = sim.reduction_factors()
    e0, e = sim.energy("normal"), sim.energy()
    ok = np.isfinite(a_d) & (e > 0)
    np.testing.assert_allclose((a_c * a_d)[ok], e0[ok] / e[ok], rtol=1e-12)   # Eq. 3
    assert np.all(a_c >= 1 - 1e-12)


def test_cloud_losses_are_transient():
    # A_c -> 1 as t_f grows after the storm leaves (Eq. 14)
    n = 400
    dist, cat, roci, gust = strong_passage(n)
    sim = sr.simulate_site(daylight(n), dist, cat, roci, np.zeros(n), seed=2)
    a_c, _ = sim.reduction_factors()
    assert np.median(a_c[:, 24]) > 1.5
    assert np.median(a_c[:, -1]) < np.median(a_c[:, 60]) < np.median(a_c[:, 24])


def test_damage_losses_grow_after_failure():
    sim = sr.simulate_site(daylight(n_sim=2000), *strong_passage(), seed=3)
    _, a_d = sim.reduction_factors()
    failed = sim.failure_step >= 0
    assert failed.any() and (~failed).any()
    np.testing.assert_allclose(a_d[~failed], 1.0)
    # for failed panels A_d keeps growing (to infinity, Eq. 16)
    assert np.all(a_d[failed, -1] > a_d[failed, sim.failure_step[failed].max()] - 1e-9)
    assert np.all(sim.clouds_damage[failed, -1] == 0)


def test_failure_probability_and_timing():
    q = np.array([0.0, 0.1, 0.3, 0.6, 0.2, 0.0])
    td = sr.sample_failure_times(q, 200_000, seed=4)
    assert np.mean(td >= 0) == pytest.approx(0.6, abs=0.005)        # q_max
    share = np.bincount(td[td >= 0], minlength=q.size) / np.sum(td >= 0)
    np.testing.assert_allclose(share, q / q.sum(), atol=0.005)       # time ~ q(t)
    assert np.all(sr.sample_failure_times(np.zeros(5), 10) == -1)


def test_exceedance_rates():
    v, rate, (lo, hi) = sr.exceedance_rates([1.0, 3.0, 2.0, 5.0], n_years=10.0)
    np.testing.assert_array_equal(v, [5.0, 3.0, 2.0, 1.0])
    np.testing.assert_allclose(rate, [0.1, 0.2, 0.3, 0.4])
    assert np.all(lo < rate) and np.all(rate < hi)
    assert sr.value_at_return_period([1.0, 3.0, 2.0, 5.0], 10, 10.0) == 5.0
    assert sr.value_at_return_period([1.0, 3.0, 2.0, 5.0], 5, 10.0) == 3.0


def test_input_validation():
    with pytest.raises(ValueError):
        sr.simulate_site(daylight(), np.zeros(3), np.zeros(N), np.zeros(N), np.zeros(N))
