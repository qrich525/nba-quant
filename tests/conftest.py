"""Test-wide guards."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def _no_live_thescore(monkeypatch):
    """theScore is read alongside ESPN by default; tests never touch the real api.thescore.com.
    A test that wants theScore data injects ``get_json`` / ``thescore_get`` or a fixture dir."""
    from nba_quant.feeds import thescore as ts

    def offline(*_a, **_k):
        def get(url, params=None):
            raise ts.FeedUnavailable("network off in tests")
        return get

    monkeypatch.setattr(ts, "_real_http_get_json", ts.http_get_json, raising=False)
    monkeypatch.setattr(ts, "http_get_json", offline)
    ts.clear_cache()
    yield
    ts.clear_cache()
