"""pbdetect: personal-baseline deviation detector for per-period summaries.

One value per period (one night or one day) and per indicator. The detector
compares each period with a rolling robust baseline built only from the
person's own past periods.
"""

from .detector import (
    MAD_SCALE,
    OUTPUT_COLUMNS,
    DetectorConfig,
    PersonalBaselineDetector,
)
from . import baselines, inject, metrics

__all__ = [
    "MAD_SCALE",
    "OUTPUT_COLUMNS",
    "DetectorConfig",
    "PersonalBaselineDetector",
    "baselines",
    "inject",
    "metrics",
]

__version__ = "0.1.0"
