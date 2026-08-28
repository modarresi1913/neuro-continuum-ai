"""Mixture-of-Experts policy layer.

This module defines:

- ``Expert`` — the abstract policy-expert protocol.
- ``ExpertPolicy`` — a thin policy wrapper that combines experts with the
  policy objective.
- Concrete deterministic mock experts: ``DeepReasoningExpert``,
  ``LowCognitiveLoadExpert``, ``StructuredSafetyExpert``, ``NeutralExpert``.

The prototype uses deterministic mock experts to keep the PoC dependency-free
and reproducible. Real deployments would plug in small local models or
LLM-backed experts behind the same interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from neuro_continuum.router.router import PolicyMode


@runtime_checkable
class Expert(Protocol):
    """Interface every policy expert must implement."""

    mode: PolicyMode

    def generate(self, prompt: str, user_signal_summary: str = "") -> str:
        """Produce a response string for the given prompt.

        Parameters
        ----------
        prompt
            The user's textual request.
        user_signal_summary
            A short, privacy-safe summary of behavioural signals (e.g.
            "higher interaction friction detected") that the expert may
            use to shape the response. Must never contain raw biosignals.
        """
        ...


# --------------------------------------------------------------------------- #
# Concrete deterministic mock experts
# --------------------------------------------------------------------------- #


class _BaseExpert:
    """Shared scaffolding for mock experts."""

    mode: PolicyMode = PolicyMode.NEUTRAL

    def __init__(self, max_chars: int = 1200) -> None:
        self.max_chars = max_chars

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_chars:
            return text
        return text[: self.max_chars - 3] + "..."


class DeepReasoningExpert(_BaseExpert):
    mode = PolicyMode.DEEP_REASONING

    def generate(self, prompt: str, user_signal_summary: str = "") -> str:
        body = (
            f"# Deep analysis\n\n"
            f"**Prompt.** {prompt}\n\n"
            f"**Approach.** I will reason through this in three layers: "
            f"(1) the literal task, (2) the implicit constraints and trade-offs, "
            f"and (3) the broader system-level implications.\n\n"
            f"**1. Literal task.** The request is best decomposed into independent "
            f"sub-problems so that each can be analysed and verified separately.\n\n"
            f"**2. Implicit constraints.** Several non-obvious trade-offs apply: "
            f"latency vs. accuracy, simplicity vs. completeness, and short-term "
            f"utility vs. long-term maintenance cost.\n\n"
            f"**3. System-level implications.** The choice interacts with upstream "
            f"and downstream components and should be evaluated against the global "
            f"objective, not just the local optimum.\n\n"
            f"**Recommendation.** Proceed with the option that maximises expected "
            f"long-term utility while keeping the surface area auditable."
        )
        if user_signal_summary:
            body = f"_(Adaptation note: {user_signal_summary}.)_\n\n" + body
        return self._truncate(body)


class LowCognitiveLoadExpert(_BaseExpert):
    mode = PolicyMode.LOW_COGNITIVE_LOAD

    def generate(self, prompt: str, user_signal_summary: str = "") -> str:
        body = (
            f"Short answer first:\n"
            f"- Use the simplest approach that meets the goal.\n"
            f"- Defer the advanced variants unless explicitly requested.\n\n"
            f"Concrete steps:\n"
            f"1. State the goal in one sentence.\n"
            f"2. Pick the smallest sufficient solution.\n"
            f"3. Validate, then stop.\n\n"
            f"Ask for the long-form version anytime — say \"full analysis\"."
        )
        if user_signal_summary:
            body = f"_(Adaptation: {user_signal_summary}.)_\n" + body
        return self._truncate(body)


class StructuredSafetyExpert(_BaseExpert):
    mode = PolicyMode.SAFETY_CAUTION

    def generate(self, prompt: str, user_signal_summary: str = "") -> str:
        body = (
            f"# Conservative response\n\n"
            f"**Important caveats.**\n"
            f"- This is a probabilistic estimate, not a diagnosis.\n"
            f"- I will avoid over-committing to a single answer when the inputs "
            f"are ambiguous.\n"
            f"- I will flag limitations explicitly.\n\n"
            f"**Conservative recommendation.** Proceed with the lowest-risk option "
            f"and re-evaluate once more information is available.\n\n"
            f"**What I would need to be more confident.** Clarify the constraints, "
            f"the success criteria, and the time horizon."
        )
        if user_signal_summary:
            body = f"_(Adaptation: {user_signal_summary}.)_\n\n" + body
        return self._truncate(body)


class ClarificationExpert(_BaseExpert):
    mode = PolicyMode.CLARIFICATION

    def generate(self, prompt: str, user_signal_summary: str = "") -> str:
        body = (
            f"Before answering, I want to clarify a few things:\n"
            f"1. What is the primary goal (information, decision, action)?\n"
            f"2. What constraints (time, scope, audience) apply?\n"
            f"3. Are there any assumptions I should NOT make?\n\n"
            f"Once you confirm, I will give a focused answer."
        )
        if user_signal_summary:
            body = f"_(Adaptation: {user_signal_summary}.)_\n" + body
        return self._truncate(body)


class StructuredAssistanceExpert(_BaseExpert):
    mode = PolicyMode.STRUCTURED_ASSISTANCE

    def generate(self, prompt: str, user_signal_summary: str = "") -> str:
        body = (
            f"# Step-by-step\n\n"
            f"**Step 1 — Frame.** Restate the task in one line.\n"
            f"**Step 2 — Decompose.** Break it into 2-3 sub-steps.\n"
            f"**Step 3 — Execute.** Solve each sub-step.\n"
            f"**Step 4 — Verify.** Check the result against the goal.\n\n"
            f"Prompt: {prompt}"
        )
        if user_signal_summary:
            body = f"_(Adaptation: {user_signal_summary}.)_\n" + body
        return self._truncate(body)


class NeutralExpert(_BaseExpert):
    mode = PolicyMode.NEUTRAL

    def generate(self, prompt: str, user_signal_summary: str = "") -> str:
        # Neutral: no adaptation note, standard response.
        return self._truncate(
            f"Here is a standard response to: {prompt}\n\n"
            f"(No context adaptation applied — operating in neutral mode.)"
        )


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


class ExpertRegistry:
    """Holds the available experts indexed by their policy mode."""

    def __init__(self, experts: list[Expert] | None = None) -> None:
        self._experts: dict[PolicyMode, Expert] = {}
        # Always register a NEUTRAL expert as the safe fallback.
        self.register(NeutralExpert())
        if experts:
            for e in experts:
                self.register(e)

    def register(self, expert: Expert) -> None:
        self._experts[expert.mode] = expert

    def get(self, mode: PolicyMode) -> Expert:
        return self._experts.get(mode, self._experts[PolicyMode.NEUTRAL])

    def has(self, mode: PolicyMode) -> bool:
        return mode in self._experts

    @property
    def modes(self) -> list[PolicyMode]:
        return list(self._experts.keys())

    @classmethod
    def default(cls) -> "ExpertRegistry":
        """Build the default registry with all built-in experts."""
        return cls(
            [
                DeepReasoningExpert(),
                LowCognitiveLoadExpert(),
                StructuredSafetyExpert(),
                ClarificationExpert(),
                StructuredAssistanceExpert(),
            ]
        )


# --------------------------------------------------------------------------- #
# Policy wrapper
# --------------------------------------------------------------------------- #


@dataclass
class ExpertPolicy:
    """Glue between the router decision and the expert registry."""

    registry: ExpertRegistry

    def respond(self, mode: PolicyMode, prompt: str, adaptation_note: str = "") -> str:
        expert = self.registry.get(mode)
        return expert.generate(prompt, user_signal_summary=adaptation_note)


__all__ = [
    "Expert",
    "DeepReasoningExpert",
    "LowCognitiveLoadExpert",
    "StructuredSafetyExpert",
    "ClarificationExpert",
    "StructuredAssistanceExpert",
    "NeutralExpert",
    "ExpertRegistry",
    "ExpertPolicy",
]
