"""Tests for installation metadata."""

import json
from pathlib import Path

from homeassistant.const import __version__ as HA_VERSION


def test_hacs_minimum_matches_tested_home_assistant() -> None:
    """The advertised minimum must match the API level used by the tests."""
    hacs = json.loads(
        (Path(__file__).parent.parent / "hacs.json").read_text(encoding="utf-8")
    )
    assert hacs["homeassistant"] == HA_VERSION
