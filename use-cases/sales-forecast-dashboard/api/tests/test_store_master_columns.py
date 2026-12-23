"""Store master loader: HANA column names are mapped to the names the agent uses.

Checks, without HANA (``load_table`` is replaced by a fake PROFIT_CENTER):

* ``load_store_master`` maps LOCATION_TYPE to ``location_type``.
* ``get_bm_stores`` then drops distribution centres (location_type "DC")
  instead of failing with KeyError 'location_type'.

Run:
    cd api && ../.venv/bin/python -m pytest tests/test_store_master_columns.py -v
"""

from __future__ import annotations

import unittest
from unittest import mock

import pandas as pd

from app.agent import data_loader, hana_loader


def _fake_profit_center(*_args, **_kwargs) -> pd.DataFrame:
    """Three fictional stores: one store, one outlet, one distribution centre."""
    return pd.DataFrame(
        {
            "PROFIT_CENTER_NBR": [1, 2, 3],
            "PROFIT_CENTER_NAME": ["Oak Square #1", "Pine Mall #2", "Elm Court #3"],
            "MARKET___CITY": ["Celle", "Celle", "Gotha"],
            "LATITUDE": [52.6, 52.61, 50.9],
            "LONGITUDE": [10.1, 10.11, 10.7],
            "LOCATION_TYPE": ["Store", "Outlet", "DC"],
        }
    )


class StoreMasterColumnsTest(unittest.TestCase):
    """load_store_master / get_bm_stores column handling."""

    def setUp(self) -> None:
        self._clear_caches()
        patcher = mock.patch.object(hana_loader, "load_table", side_effect=_fake_profit_center)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._clear_caches)

    @staticmethod
    def _clear_caches() -> None:
        hana_loader.load_store_master.cache_clear()
        data_loader.get_store_master.cache_clear()
        data_loader.get_bm_stores.cache_clear()

    def test_location_type_is_mapped(self) -> None:
        stores = hana_loader.load_store_master()
        self.assertIn("location_type", stores.columns)
        self.assertNotIn("LOCATION_TYPE", stores.columns)

    def test_bm_stores_drop_distribution_centres(self) -> None:
        stores = data_loader.get_bm_stores()
        self.assertEqual(sorted(stores["profit_center_nbr"]), [1, 2])


if __name__ == "__main__":
    unittest.main()
