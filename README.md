# Hurricane Risk of Solar Generation in the United States

## Overview

This repository accompanies our 2023 Natural Hazards Review paper introducing a probabilistic framework to evaluate how much energy solar panels can generate during hurricanes.

The framework combines two compounding effects of hurricanes on solar generation:

- Transient cloud conditions that reduce irradiance, captured with the data-driven irradiance decay model of Ceferino, Lin & Xi (2022)
- High winds that can cause permanent panel damage, captured with the Bayesian fragility functions of Ceferino, Lin & Xi (2023)

Solar power and energy are simulated over a storm's life span, and the energy losses are split into two reduction factors: A_c for clouds and A_d for panel damage. In the paper, the framework is applied to Miami-Dade, Florida, and to the 2,694 counties of 38 central and eastern US states using synthetic hurricanes representative of current climate conditions.

<p align="center"><img src="examples/illustrative_storm.png" width="900" alt="Simulated solar generation during an illustrative storm"></p>

## Publication

Ceferino, L., & Lin, N. (2023). Hurricane risk of solar generation in the United States. Natural Hazards Review, 24(4), 04023029.

[Read the paper](https://doi.org/10.1061/NHREFO.NHENG-1764)

## Code and Data

The framework is implemented in this repository as a lightweight Python package, `solarrisk`. It uses the irradiance decay model from the companion repository [ghi-hurricane-decay](https://github.com/DisasterRiskAnalysisLab-UCBerkeley/ghi-hurricane-decay), which is installed automatically.

The repository includes:

- Simulation of irradiance at a site during a storm, with and without hurricane clouds and panel damage (Eqs. 6–9 and 17–19)
- Stochastic panel failure and time to failure, using the rooftop fragility function of Eq. 19
- The reduction factors A_c and A_d as functions of the analysis time t_f (Eqs. 3–5 and 10–11)
- An empirical estimator of return periods of energy losses with confidence bounds (Eq. 20)
- An example that applies the framework to an illustrative storm
- Tests of the framework's equations and limiting behavior

This repository provides the framework only. It does not reproduce the paper's figures, because those rely on the synthetic hurricane catalog of Marsooli et al. (2019), per-storm wind fields, and county-level irradiance statistics derived from the NREL National Solar Radiation Database (NSRDB), which are not distributed here.

The code is released under the MIT License.

### Installation

```bash
pip install git+https://github.com/DisasterRiskAnalysisLab-UCBerkeley/Hurricane-Solar-Generation-Risk.git
```

To run the example, install the optional plotting dependency:

```bash
pip install "hurricane-solar-generation-risk[examples] @ git+https://github.com/DisasterRiskAnalysisLab-UCBerkeley/Hurricane-Solar-Generation-Risk.git"
```

Python 3.10 or later is required.

### Quick Start

```python
import solarrisk as sr

# Inputs on a regular time grid (e.g. 2-h steps from 24 h before landfall):
#   distance_km, category, roci_km, gust_ms : storm state as seen from the site
#   median, log_std                         : normal-conditions irradiance statistics
I0 = sr.normal_irradiance(median, log_std, n_sim=500, seed=0)
sim = sr.simulate_site(I0, distance_km, category, roci_km, gust_ms, dt_hours=2, seed=1)

E = sim.energy()                    # cumulative energy per simulation (per unit a·η)
a_c, a_d = sim.reduction_factors()  # A_c(t_f) and A_d(t_f) per simulation

# Return period of a loss level across many simulated storms (Eq. 20)
losses = (a_c * a_d)[:, 48 // 2]    # e.g. total reduction factor at t_f = 48 h
sr.value_at_return_period(losses, return_period=100, n_years=n_simulated_years)
```

### Model

Solar power during a storm is $P = F\,I^h a\eta$ (Eq. 6), where $F$ is 1 while the panel is functional and 0 after it fails, and $a\eta$ is the panel area times its efficiency. Irradiance during the hurricane follows the decay model (Eqs. 17–18):

$$I^h = I\,e^{f(R,C)}, \qquad f = (0.0965C + 1.97)\,\ln\frac{R + 1.15 - 0.126C}{2.48 - 0.139C} \;\text{ inside the decay region, else } 0$$

Here $R = d/\text{ROCI}$ and $C$ is the hurricane category. The panel's failure probability for a 3-s gust $W$ is $q = \Phi\big(\ln(W/80)/0.32\big)$ (Eq. 19). In each simulation the panel fails with probability $q_{max}$, the largest $q$ during the storm, at a time drawn in proportion to $q(t)$.

The energy losses are summarized with two factors (Eqs. 3–5):

$$\bar{E} = E\,A_c\,A_d, \qquad A_c = \frac{\bar E}{\bar E - \Delta E_c}, \qquad A_d = \frac{\bar E - \Delta E_c}{E}$$

$\bar E$ is the energy without the hurricane, and $\Delta E_c$ is the energy lost to clouds. $A_c$ returns to 1 after the storm leaves. $A_d$ grows without limit once a panel fails.

### Scope and Inputs

- **Storm inputs.** You supply the storm's distance, category, ROCI and the 3-s gust at the site for each time step. The paper used synthetic storms (Marsooli et al., 2019) at 2-h steps, a complete wind profile model (Chavas et al., 2015) with background winds (Lin & Chavas, 2012), and ROCI estimated from R0 (`ghidecay.roci_from_r0`).
- **No storm.** Steps before a storm exists or after it dissipates should have `roci_km = 0` and `gust_ms = 0`. These give no cloud decay and no damage.
- **Normal-conditions irradiance.** This is an input. The paper used each county's 20-year NSRDB history to compute median and logarithmic standard deviation by month and 2-h time of day.
- **Default fragility.** Eq. 19 uses the rooftop-panel fragility (maximum a posteriori estimates). Other fragility parameters can be passed to `simulate_site`, for example from [Hurricane-SolarPanel-Fragility](https://github.com/DisasterRiskAnalysisLab-UCBerkeley/Hurricane-SolarPanel-Fragility).

### Examples

- [`examples/illustrative_storm.py`](examples/illustrative_storm.py): simulates instantaneous and cumulative generation, A_c and A_d at one site for an illustrative storm. The storm, wind profile and irradiance inputs are simple placeholders, not the paper's data.

### Tests

```bash
pip install -e ".[test]"
pytest
```

### Notes

- This package uses the irradiance decay coefficients as published in Eq. 18. The original simulation code exchanged the slope coefficients (0.0965C + 1.97) and the scale coefficients (2.48 − 0.139C) of that equation. As a result, the cloud reduction factor A_c reported in the paper differs from the one obtained with Eq. 18: for Miami-Dade, A_c is higher for frequent events and lower at the peak of rare events.

## Funding

This research was supported by the Tandon School of Engineering at New York University, the Andlinger Center for Energy and the Environment at Princeton University, and the National Science Foundation under grant 1652448.

## Citation

If you use these research resources, please cite the associated publication.

```bibtex
@article{ceferino2023hurricane,
  title   = {Hurricane risk of solar generation in the United States},
  author  = {Ceferino, Luis and Lin, Ning},
  journal = {Natural Hazards Review},
  volume  = {24},
  number  = {4},
  pages   = {04023029},
  year    = {2023},
  doi     = {10.1061/NHREFO.NHENG-1764}
}
```

## Research Group

[Disaster Risk Analysis Lab | UC Berkeley](https://disasterrisklab.berkeley.edu/)
