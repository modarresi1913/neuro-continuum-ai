"""Tests for the config loader."""
from __future__ import annotations

from pathlib import Path

import pytest

from neuro_continuum.config.loader import (
    NeuroContinuumConfig,
    load_config,
)


def test_load_default_config():
    cfg = load_config()
    assert cfg.project.name == "neuro-continuum"
    assert 0.0 <= cfg.router.confidence_threshold <= 1.0


def test_load_research_config_inherits_default():
    research_yaml = Path(__file__).resolve().parents[1] / "configs" / "research.yaml"
    cfg = load_config(research_yaml)
    assert cfg.federation.enabled is True
    assert cfg.federation.num_clients == 8
    # Inherited from default (not overridden).
    assert cfg.safety.enforce_no_medical_diagnosis is True


def test_config_validation_rejects_bad_threshold():
    with pytest.raises(Exception):
        NeuroContinuumConfig(router={"confidence_threshold": 1.5})


def test_config_forbidden_labels_default():
    cfg = load_config()
    assert len(cfg.safety.forbidden_labels) > 0
