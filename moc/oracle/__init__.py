"""Oracle package: shared evaluate(), BOUNDS, SCENARIOS for the LBG testbed.

Importable by oracle.run_oracle, the BO baseline, and the agent comparison so
all three optimize against the identical evaluation path.
"""

from .evaluate import (
    BOUNDS,
    SCENARIOS,
    FIXED_ICS,
    PARAM_NAMES,
    evaluate,
    config_from_vector,
    vector_from_config,
    default_config,
    composite_score,
)

__all__ = [
    "BOUNDS",
    "SCENARIOS",
    "FIXED_ICS",
    "PARAM_NAMES",
    "evaluate",
    "config_from_vector",
    "vector_from_config",
    "default_config",
    "composite_score",
]
