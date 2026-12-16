"""Exchange rates of the forecast (``ARCF_FX_RATE_MONTHLY``).

The SAP rule that resolves a rate from the raw tables is in the data load (``bdc_etl_reference/fx_resolver.py``).
Background: ``docs/fx-rates.md``.
"""

from .store import FxRate, FxRateBook, FxRateMissing

__all__ = ["FxRate", "FxRateBook", "FxRateMissing"]
