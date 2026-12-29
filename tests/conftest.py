"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def _trained_classical():
    from voiceguard.models.classical import ClassicalDetector

    return ClassicalDetector().fit_csv(Path(__file__).parent / "fixtures" / "osr_features.csv")


@pytest.fixture(autouse=True)
def _detectors(_trained_classical, monkeypatch):
    """Every test sees one real detector (classical, trained on the fixture CSV) and
    no others, whatever checkpoints or network the host has."""
    from voiceguard.models.registry import _REGISTRY_DEF, registry

    for key in _REGISTRY_DEF:
        monkeypatch.setitem(registry._cache, key, None)
    monkeypatch.setitem(registry._cache, "classical", _trained_classical)


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """Clear slowapi rate-limit counters between tests so the shared per-test
    /token logins (auth_client fixture) and burst tests don't bleed across tests."""
    from voiceguard.api.middleware import limiter

    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture(autouse=True)
def _clear_result_store():
    """Isolate the in-memory detection-result store between tests."""
    from voiceguard.forensics import result_store

    result_store.clear()
    yield
    result_store.clear()
