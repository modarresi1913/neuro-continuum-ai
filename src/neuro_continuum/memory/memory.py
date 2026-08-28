"""Longitudinal memory — stores only abstract interaction patterns.

The memory subsystem records *interaction-level* patterns (preferred
response length, preferred structure, historical friction) — never raw
biosignals, never medical labels, never identifying content.

It supports user-controlled ``forget()``, ``reset()`` and ``export()``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

from pydantic import BaseModel, Field


class MemoryConfigModel(BaseModel):
    enabled: bool = True
    max_entries: int = 200
    decay_half_life_steps: int = 50


@dataclass
class MemoryEntry:
    """A single longitudinal memory entry."""

    timestamp: float
    preferred_response_length: float        # 0..1, scalar summary
    preferred_structure: str                # e.g. "step-by-step", "concise", "long-form"
    historical_interaction_friction: float  # 0..1
    successful_response_mode: str           # the PolicyMode that worked
    step_index: int = 0


class LongitudinalMemory:
    """Append-only memory with decay and user-controlled reset.

    The memory is intentionally tiny — it stores summaries, not raw events.
    """

    def __init__(self, config: MemoryConfigModel | None = None) -> None:
        self.config = config or MemoryConfigModel()
        self._entries: list[MemoryEntry] = []

    # ------------------------------------------------------------------ #
    # Mutation API
    # ------------------------------------------------------------------ #
    def add(self, entry: MemoryEntry) -> None:
        if not self.config.enabled:
            return
        self._entries.append(entry)
        if len(self._entries) > self.config.max_entries:
            self._entries = self._entries[-self.config.max_entries :]

    def forget(self, before_timestamp: float | None = None) -> int:
        """Forget entries older than ``before_timestamp`` (default: forget all)."""
        if before_timestamp is None:
            n = len(self._entries)
            self._entries.clear()
            return n
        before_count = len(self._entries)
        self._entries = [e for e in self._entries if e.timestamp >= before_timestamp]
        return before_count - len(self._entries)

    def reset(self) -> None:
        """Wipe the entire memory."""
        self._entries.clear()

    # ------------------------------------------------------------------ #
    # Read API
    # ------------------------------------------------------------------ #
    def summary(self, current_step: int = 0) -> dict[str, float | str]:
        if not self._entries:
            return {
                "preferred_response_length": 0.5,
                "preferred_structure": "unknown",
                "historical_interaction_friction": 0.5,
                "successful_response_mode": "NEUTRAL",
                "n_entries": 0,
            }

        half_life = max(self.config.decay_half_life_steps, 1)
        weights = [
            0.5 ** ((current_step - e.step_index) / half_life)
            for e in self._entries
        ]
        total_w = sum(weights) or 1.0

        avg_len = sum(w * e.preferred_response_length for w, e in zip(weights, self._entries)) / total_w
        avg_fric = sum(w * e.historical_interaction_friction for w, e in zip(weights, self._entries)) / total_w

        struct_scores: dict[str, float] = {}
        for w, e in zip(weights, self._entries):
            struct_scores[e.preferred_structure] = struct_scores.get(e.preferred_structure, 0.0) + w
        preferred_structure = max(struct_scores, key=struct_scores.get) if struct_scores else "unknown"

        mode_scores: dict[str, float] = {}
        for w, e in zip(weights, self._entries):
            mode_scores[e.successful_response_mode] = mode_scores.get(e.successful_response_mode, 0.0) + w
        successful_mode = max(mode_scores, key=mode_scores.get) if mode_scores else "NEUTRAL"

        return {
            "preferred_response_length": float(avg_len),
            "preferred_structure": preferred_structure,
            "historical_interaction_friction": float(avg_fric),
            "successful_response_mode": successful_mode,
            "n_entries": len(self._entries),
        }

    def export(self) -> str:
        """Export the entire memory as a JSON string (user-controlled)."""
        return json.dumps(
            {
                "config": self.config.model_dump(),
                "entries": [asdict(e) for e in self._entries],
            },
            indent=2,
        )

    @property
    def size(self) -> int:
        return len(self._entries)


__all__ = [
    "MemoryConfigModel",
    "MemoryEntry",
    "LongitudinalMemory",
]
