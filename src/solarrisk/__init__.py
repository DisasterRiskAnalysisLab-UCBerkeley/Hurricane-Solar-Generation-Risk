"""solarrisk: probabilistic framework for solar generation during hurricanes.

Implementation of the framework in Ceferino, L., & Lin, N. (2023). Hurricane
risk of solar generation in the United States. Natural Hazards Review, 24(4),
04023029. https://doi.org/10.1061/NHREFO.NHENG-1764

It combines hurricane cloud effects on irradiance (Ceferino, Lin & Xi, 2022;
package ``ghidecay``) with wind-induced panel failure (Ceferino, Lin & Xi,
2023) to simulate solar power, energy and the reduction factors A_c and A_d.
"""

from .generation import (
    FRAGILITY_BETA,
    FRAGILITY_THETA,
    SiteSimulation,
    cloud_decay,
    normal_irradiance,
    panel_failure_probability,
    sample_failure_times,
    simulate_site,
)
from .hazard import exceedance_rates, value_at_return_period

__version__ = "1.0.0"

__all__ = [
    "simulate_site",
    "SiteSimulation",
    "cloud_decay",
    "panel_failure_probability",
    "normal_irradiance",
    "sample_failure_times",
    "exceedance_rates",
    "value_at_return_period",
    "FRAGILITY_THETA",
    "FRAGILITY_BETA",
    "__version__",
]
