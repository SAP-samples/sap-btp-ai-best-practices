"""Regression tests for the decision-workbook OOXML writer."""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "match_decision_data.py"
SPEC = importlib.util.spec_from_file_location("match_decision_data", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_normalize_ignorable_namespaces_removes_prefixes_not_written_by_elementtree() -> None:
    """Avoid Excel's repair prompt from an undeclared mc:Ignorable prefix."""
    root = ET.fromstring(
        """
        <worksheet
            xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
            xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
            xmlns:x14ac="http://schemas.microsoft.com/office/spreadsheetml/2009/9/ac"
            mc:Ignorable="x14ac xr xr2 xr3">
          <sheetFormatPr x14ac:dyDescent="0.2" />
        </worksheet>
        """
    )

    MODULE.normalize_ignorable_namespaces(root)

    ignorable = root.attrib[
        "{http://schemas.openxmlformats.org/markup-compatibility/2006}Ignorable"
    ]
    assert ignorable == "x14ac"
    serialized = ET.tostring(root, encoding="unicode")
    assert 'xmlns:x14ac="http://schemas.microsoft.com/office/spreadsheetml/2009/9/ac"' in serialized
    assert "xr2" not in serialized
    assert "xr3" not in serialized
