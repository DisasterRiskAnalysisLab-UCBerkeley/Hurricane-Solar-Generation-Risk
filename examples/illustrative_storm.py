"""Simulate solar generation at one site during an ILLUSTRATIVE storm.

The storm track, intensity, size, wind profile and normal-conditions
irradiance below are simple placeholders chosen to show how the framework
works. They are not the synthetic storms (Marsooli et al., 2019), the wind
model (Chavas et al., 2015, with background winds) or the NSRDB irradiance
statistics used in the paper. Replace them with your own inputs.

Run:  python examples/illustrative_storm.py   (writes examples/illustrative_storm.png)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import solarrisk as sr

DT = 2.0                      # hours
N_STEPS = 7 * 24 // int(DT)   # 7 days, starting 24 h before landfall
N_SIM = 300
t = np.arange(N_STEPS) * DT   # hours since start of window (landfall at 24 h)

# --- illustrative storm, as seen from the site -------------------------------
speed_kmh, closest_km = 18.0, 30.0
along = (t - 24.0) * speed_kmh                       # km along track from landfall point
distance = np.hypot(along, closest_km)
category = np.where(t < 24, 4, np.clip(4 - (t - 24) // 12, -1, 4)).astype(int)  # weakens over land
roci = np.where(category >= 0, 450.0, 0.0)           # km; 0 once the storm has dissipated
vmax_ms = np.array([0, 33, 43, 50, 58, 70])[np.clip(category + 1, 0, 5)]  # 1-min sustained
rmw = 40.0
v1min = np.where(distance <= rmw, vmax_ms * distance / rmw, vmax_ms * np.sqrt(rmw / np.maximum(distance, 1e-6)))
gust = 1.27 * v1min                                  # 3-s gust (placeholder gust factor)

# --- illustrative normal-conditions irradiance (W/m^2) -----------------------
hour_of_day = (t + 8) % 24                           # window starts at 08:00 local time
median = np.clip(950 * np.sin(np.pi * (hour_of_day - 6) / 12), 0, None)
log_std = np.where(median > 0, 0.35, 0.0)
I0 = sr.normal_irradiance(median, log_std, N_SIM, seed=1)

sim = sr.simulate_site(I0, distance, category, roci, gust, dt_hours=DT, seed=2)
a_c, a_d = sim.reduction_factors()


def main() -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    ax = axes[0]
    ax.plot(t, sim.clouds_damage[:40].T / 1000, color="#9a9a9a", lw=0.6, alpha=0.6)
    ax.plot(t, sim.clouds_damage.mean(0) / 1000, color="#191919", lw=2, label="During storm (mean)")
    ax.plot(t, sim.normal.mean(0) / 1000, color="#191919", lw=1.5, ls=":", label="Without storm (mean)")
    ax.axvline(24, color="#9a9a9a", lw=1, ls="--")
    ax.set(xlabel="Hours since start (landfall at 24 h)", ylabel="Irradiance on panel (kW/m$^2$)",
           title="Instantaneous (P / a$\\eta$)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.plot(t, sim.energy()[:40].T / 1000, color="#9a9a9a", lw=0.6, alpha=0.6)
    ax.plot(t, sim.energy().mean(0) / 1000, color="#191919", lw=2, label="During storm (mean)")
    ax.plot(t, sim.energy("normal").mean(0) / 1000, color="#191919", lw=1.5, ls=":", label="Without storm (mean)")
    ax.axvline(24, color="#9a9a9a", lw=1, ls="--")
    ax.set(xlabel="Hours since start", ylabel="Cumulative (kWh/m$^2$)", title="Cumulative (E / a$\\eta$)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    tf = t + DT
    ax.plot(tf, np.median(a_c, 0), color="#257de0", lw=2, label="$A_c$ (clouds), median")
    ax.plot(tf, np.nanmean(np.where(np.isfinite(a_d), a_d, np.nan), 0), color="#f47230", lw=2,
            label="$A_d$ (damage), mean over finite")
    ax.axhline(1, color="#9a9a9a", lw=1)
    ax.set(xlabel="$t_f$ (hours since start)", ylabel="Reduction factor", ylim=(0.9, None),
           title=f"Panel failed in {np.mean(sim.failure_step >= 0):.0%} of simulations")
    ax.legend(frameon=False, fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Illustrative storm (placeholder inputs, not results from the paper)", x=0.01, ha="left")
    fig.tight_layout()
    out = Path(__file__).with_name("illustrative_storm.png")
    fig.savefig(out, dpi=150, facecolor="white")
    return out


if __name__ == "__main__":
    print(f"max gust {gust.max():.0f} m/s, max failure probability "
          f"{sr.panel_failure_probability(gust).max():.2f}")
    print(f"wrote {main()}")
