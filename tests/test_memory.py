"""Tests for the longitudinal memory."""
from __future__ import annotations

import json

from neuro_continuum.memory import LongitudinalMemory, MemoryConfigModel, MemoryEntry


def _entry(step: int, length: float = 0.5, structure: str = "concise",
            friction: float = 0.3, mode: str = "NEUTRAL") -> MemoryEntry:
    return MemoryEntry(
        timestamp=float(step),
        preferred_response_length=length,
        preferred_structure=structure,
        historical_interaction_friction=friction,
        successful_response_mode=mode,
        step_index=step,
    )


def test_memory_add_and_size():
    m = LongitudinalMemory()
    m.add(_entry(0))
    m.add(_entry(1))
    assert m.size == 2


def test_memory_forget_all():
    m = LongitudinalMemory()
    m.add(_entry(0))
    m.add(_entry(1))
    n = m.forget()
    assert n == 2
    assert m.size == 0


def test_memory_forget_before_timestamp():
    m = LongitudinalMemory()
    m.add(_entry(0))
    m.add(_entry(1))
    m.add(_entry(2))
    n = m.forget(before_timestamp=1.5)
    assert n == 2
    assert m.size == 1


def test_memory_reset():
    m = LongitudinalMemory()
    m.add(_entry(0))
    m.reset()
    assert m.size == 0


def test_memory_export_json():
    m = LongitudinalMemory()
    m.add(_entry(0))
    s = m.export()
    data = json.loads(s)
    assert "config" in data
    assert "entries" in data
    assert len(data["entries"]) == 1


def test_memory_summary_empty():
    m = LongitudinalMemory()
    s = m.summary()
    assert s["n_entries"] == 0
    assert s["preferred_structure"] == "unknown"


def test_memory_summary_picks_dominant_structure():
    m = LongitudinalMemory()
    m.add(_entry(0, structure="concise"))
    m.add(_entry(1, structure="concise"))
    m.add(_entry(2, structure="long-form"))
    s = m.summary(current_step=2)
    assert s["preferred_structure"] == "concise"


def test_memory_capacity_cap():
    cfg = MemoryConfigModel(max_entries=3)
    m = LongitudinalMemory(config=cfg)
    for i in range(10):
        m.add(_entry(i))
    assert m.size == 3  # FIFO eviction
