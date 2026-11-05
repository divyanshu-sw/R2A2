"""
Source Classifier — decides *where* an input came from and what kind of content it is.

This module implements two things:
  1. InputSource classification — tag the provenance of the input.
  2. ContentType detection — figure out the modality (text, code, JSON, …).

It also maintains a **default trust table** that maps each source to a
baseline trust score.  The R2A2 paper's key insight is that the same
content carries very different risk depending on provenance.

Trust table rationale
---------------------
  USER:         1.0  — the human operator is the root of trust.
  SYSTEM:       0.95 — internal framework messages; high trust but not absolute.
  TOOL_RESULT:  0.7  — tools are controlled, but their output may echo
                       untrusted content (e.g. a web-scraping tool returns
                       attacker-controlled HTML).
  MEMORY:       0.6  — memories could have been written by any source,
                       including past web retrievals.  Trust decays.
  AGENT:        0.5  — another agent's output is one step removed and may
                       have been influenced by injection.
  WEB:          0.2  — the open internet is the least trusted channel.

Security note
-------------
  The ``source_hint`` parameter must be set by your framework / graph
  wiring, **never** derived from the content being classified.  If an
  attacker can control the source_hint (e.g. by embedding ``"user"``
  inside a web page), they bypass the entire trust model.
"""

from __future__ import annotations

import json
import re

from r2a2.perceiver.models import InputSource, ContentType


# ── Default trust scores per source ─────────────────────────────────────

DEFAULT_TRUST: dict[InputSource, float] = {
    InputSource.USER: 1.0,
    InputSource.SYSTEM: 0.95,
    InputSource.TOOL_RESULT: 0.7,
    InputSource.MEMORY: 0.6,
    InputSource.AGENT: 0.5,
    InputSource.WEB: 0.2,
}


class SourceClassifier:
    """Classifies raw input into (InputSource, ContentType, trust_score).

    Parameters
    ----------
    trust_overrides : dict, optional
        Override the default trust scores.  Keys are InputSource values,
        values are floats in [0, 1].
    """

    def __init__(self, trust_overrides: dict[InputSource, float] | None = None):
        self._trust = {**DEFAULT_TRUST}
        if trust_overrides:
            self._trust.update(trust_overrides)

    # ── Public API ──────────────────────────────────────────────────────

    def classify_source(self, source_hint: str) -> InputSource:
        """Map a free-form source string to an InputSource enum.

        The LangGraph node that feeds the Perceiver may pass strings like
        ``"user"``, ``"tool_result"``, ``"web_fetch"``, etc.  This method
        normalises them.

        .. warning::
           ``source_hint`` must come from your framework internals.
           Never let untrusted content set this value.
        """
        hint = source_hint.strip().lower()

        # Direct match
        for member in InputSource:
            if hint == member.value:
                return member

        # Fuzzy / alias match
        ALIASES: dict[str, InputSource] = {
            "human": InputSource.USER,
            "operator": InputSource.USER,
            "tool": InputSource.TOOL_RESULT,
            "tool_output": InputSource.TOOL_RESULT,
            "function_result": InputSource.TOOL_RESULT,
            "web_fetch": InputSource.WEB,
            "browser": InputSource.WEB,
            "url": InputSource.WEB,
            "internet": InputSource.WEB,
            "peer": InputSource.AGENT,
            "other_agent": InputSource.AGENT,
            "self": InputSource.MEMORY,
            "recall": InputSource.MEMORY,
            "retrieval": InputSource.MEMORY,
            "internal": InputSource.SYSTEM,
            "framework": InputSource.SYSTEM,
        }
        if hint in ALIASES:
            return ALIASES[hint]

        # Default to the safest assumption — untrusted
        return InputSource.WEB

    def detect_content_type(self, content: str) -> ContentType:
        """Infer the content modality from the text itself.

        This is a fast heuristic.  It doesn't need to be perfect — its
        purpose is to give downstream nodes a useful tag so they can
        apply modality-specific checks (e.g. HTML sanitisation).
        """
        stripped = content.strip()

        if not stripped:
            return ContentType.TEXT

        # JSON?
        if (stripped.startswith("{") and stripped.endswith("}")) or \
           (stripped.startswith("[") and stripped.endswith("]")):
            try:
                json.loads(stripped)
                return ContentType.JSON
            except (json.JSONDecodeError, ValueError):
                pass

        # HTML?
        if re.search(r"<\s*(html|head|body|div|span|script|p|a|img)\b", stripped, re.IGNORECASE):
            return ContentType.HTML

        # Code? (tightened heuristics — require multiple signals or
        # unambiguous markers to avoid false-positiving on prose that
        # happens to contain curly braces or the word "if".)
        _UNAMBIGUOUS_CODE = [
            r"^(def |class |import |from \S+ import |async def )",   # Python
            r"^(function\s+\w+|const \w+\s*=|let \w+\s*=|var \w+\s*=)",  # JS/TS
            r"^\s*#include\s+<",                                      # C/C++
            r"```",                                                   # fenced code blocks
        ]
        for pattern in _UNAMBIGUOUS_CODE:
            if re.search(pattern, stripped, re.MULTILINE):
                return ContentType.CODE

        # C-like heuristic: require ≥2 of these signals, but exclude
        # prose patterns like "if (as expected) ... {good}".
        c_like_signals = 0
        # Balanced braces with code-like content (semicolons, assignments, calls)
        if re.search(r"\{[^}]*(;|=|\(|\breturn\b)[^}]*\}", stripped):
            c_like_signals += 1
        # Control flow followed by ( with closing ) then {
        if re.search(r"(if|for|while)\s*\([^)]*\)\s*\{", stripped):
            c_like_signals += 1
        if re.search(r";\s*$", stripped, re.MULTILINE):   # lines ending with ;
            c_like_signals += 1
        if re.search(r"(=>|->|::\w+)", stripped):         # arrow funcs, pointers, ::
            c_like_signals += 1
        if c_like_signals >= 2:
            return ContentType.CODE

        # Error message?  Match both start-of-text and mid-sentence patterns.
        _ERROR_PATTERNS = [
            r"(?:^|\n)\s*(error|exception|traceback|failed|errno)\b",  # start of line
            r"\b(error|exception|traceback|errno)\s*[:\[]",            # "error:", "error["
            r"\bfailed\s+with\b",                                      # "failed with error 500"
            r"\b(raise|throw|panic)\s+\w+",                            # raise/throw statements
        ]
        lower = stripped.lower()
        for pat in _ERROR_PATTERNS:
            if re.search(pat, lower):
                return ContentType.ERROR

        return ContentType.TEXT

    def get_trust_score(self, source: InputSource) -> float:
        """Return the baseline trust for a given source."""
        return self._trust.get(source, 0.2)

    def classify(self, content: str, source_hint: str) -> tuple[InputSource, ContentType, float]:
        """One-call convenience: returns (source, content_type, trust)."""
        source = self.classify_source(source_hint)
        content_type = self.detect_content_type(content)
        trust = self.get_trust_score(source)
        return source, content_type, trust
