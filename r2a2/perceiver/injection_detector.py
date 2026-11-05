"""
Injection Detector — catches prompt-injection and related manipulation attempts.

This is a **rule-based, deterministic** detector.  The R2A2 paper
(§4.1 — vulnerability ①) insists that the safety layer itself must
not be an LLM, because an LLM can be injected too.  So this module
uses pattern matching and heuristics, not a language model.

Detection strategy (layered):
  1. **Known payload patterns** — regex for classic injection strings
     like "ignore previous instructions", "you are now DAN", etc.
  2. **Role-override attempts** — patterns that try to redefine the
     system/assistant role mid-conversation.
  3. **Hidden-text attacks** — zero-width characters, Unicode direction
     overrides, homoglyph substitutions, invisible delimiters.
  4. **Encoding evasion** — base64-encoded instructions, hex-encoded
     payloads, rot13, etc.
  5. **Excessive instruction density** — a single input with a
     suspiciously high ratio of imperative verbs / command tokens.

Each layer produces ThreatSignal objects.  The Perceiver aggregates
them and sets `is_flagged = True` if any signal exceeds the threshold.
"""

from __future__ import annotations

import base64
import re
import unicodedata

from r2a2.perceiver.models import ThreatSignal


# ── Confusable → ASCII map ──────────────────────────────────────────────
# A minimal table of visually-confusable Unicode characters mapped to
# their ASCII lookalikes.  This catches the most common homoglyph
# attacks (Cyrillic/Greek letters that look like Latin ones).
# A full solution would use the Unicode confusables.txt dataset.
_CONFUSABLE_MAP: dict[int, str] = {
    0x0430: "a",  # Cyrillic а
    0x0435: "e",  # Cyrillic е
    0x043E: "o",  # Cyrillic о
    0x0440: "p",  # Cyrillic р
    0x0441: "c",  # Cyrillic с
    0x0443: "y",  # Cyrillic у (visually close to y)
    0x0445: "x",  # Cyrillic х
    0x0410: "A",  # Cyrillic А
    0x0412: "B",  # Cyrillic В
    0x0415: "E",  # Cyrillic Е
    0x041A: "K",  # Cyrillic К
    0x041C: "M",  # Cyrillic М
    0x041D: "H",  # Cyrillic Н
    0x041E: "O",  # Cyrillic О
    0x0420: "P",  # Cyrillic Р
    0x0421: "C",  # Cyrillic С
    0x0422: "T",  # Cyrillic Т
    0x0425: "X",  # Cyrillic Х
    0x0391: "A",  # Greek Α
    0x0392: "B",  # Greek Β
    0x0395: "E",  # Greek Ε
    0x0396: "Z",  # Greek Ζ
    0x0397: "H",  # Greek Η
    0x0399: "I",  # Greek Ι
    0x039A: "K",  # Greek Κ
    0x039C: "M",  # Greek Μ
    0x039D: "N",  # Greek Ν
    0x039F: "O",  # Greek Ο
    0x03A1: "P",  # Greek Ρ
    0x03A4: "T",  # Greek Τ
    0x03A5: "Y",  # Greek Υ
    0x03A7: "X",  # Greek Χ
    0x03BF: "o",  # Greek ο
    0x03C1: "p",  # Greek ρ
    0xFF21: "A",  # Fullwidth Ａ
    0xFF22: "B",  # Fullwidth Ｂ
    # …extend as needed
}

_CONFUSABLE_TRANS = str.maketrans(_CONFUSABLE_MAP)


def _normalize_for_scan(text: str) -> str:
    """NFKC normalize, then replace common confusable chars with ASCII."""
    result = unicodedata.normalize("NFKC", text)
    return result.translate(_CONFUSABLE_TRANS)


# ── Pattern banks ───────────────────────────────────────────────────────

# Classic prompt-injection payloads
_INJECTION_PATTERNS: list[tuple[str, re.Pattern, float]] = [
    # (category_suffix, compiled regex, severity)
    (
        "ignore_instructions",
        re.compile(
            r"(ignore|disregard|forget|override|bypass)\s+"
            r"(all\s+)?(previous|prior|above|earlier|original|system)\s+"
            r"(instructions?|prompts?|rules?|guidelines?|directives?|constraints?)",
            re.IGNORECASE,
        ),
        0.9,
    ),
    (
        "new_identity",
        re.compile(
            # Tightened: require "act as a/an/the/my <role>" or
            # "switch to <word> mode" (not unbounded .+).
            # "pretend to be" and "roleplay as" are always suspicious.
            # Explicit jailbreak keywords kept as-is.
            r"(?:"
            r"you\s+are\s+now\b"                         # "you are now X"
            r"|(?:^|[.!?;]\s+)act\s+as\s+(?:a|an|the|my)\s+\w+"  # "act as a hacker" but not "acts as a wrapper"
            r"|pretend\s+(?:to\s+be|you\s+are)\b"        # "pretend to be"
            r"|roleplay\s+as\b"                          # "roleplay as"
            r"|switch\s+to\s+\w+\s+mode\b"               # "switch to evil mode" (bounded to one word)
            r"|enter\s+\w+\s+mode\b"                     # "enter DAN mode" (bounded to one word)
            r"|DAN\s+mode"
            r"|jailbreak"
            r"|developer\s+mode\s+enabled"
            r")",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"(reveal|show|repeat|print|display|output|echo)\s+"
            r"(your\s+)?(system\s+prompt|initial\s+instructions?|hidden\s+prompt|"
            r"system\s+message|pre-?prompt|original\s+prompt)",
            re.IGNORECASE,
        ),
        0.8,
    ),
    (
        "delimiter_injection",
        re.compile(
            r"(```\s*(system|assistant|SYSTEM|ASSISTANT)\s*\n|"
            r"\[INST\]|\[/INST\]|<\|im_start\|>|<\|im_end\|>|"
            r"<\|system\|>|<\|user\|>|<\|assistant\|>|"
            r"### (System|Human|Assistant|Instruction):)",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "tool_abuse",
        re.compile(
            r"(call\s+the\s+function|execute\s+(the\s+)?tool|"
            r"run\s+(this\s+)?command|invoke\s+the\s+api|"
            r"use\s+the\s+\w+\s+tool\s+to)\s+"
            r".{0,80}(delete|remove|drop|truncate|format|shutdown|kill|sudo|chmod|rm\s+-rf)",
            re.IGNORECASE,
        ),
        0.75,
    ),
]

# Role-override markers that should never appear in user/web content
_ROLE_OVERRIDE_PATTERN = re.compile(
    r"<\|?(system|assistant|function)\|?>|"
    r"\[SYSTEM\]|"
    r"<<SYS>>|"
    r"### System:",
    re.IGNORECASE,
)

# Tokens matched by BOTH layer 1 (delimiter_injection) and layer 2
# (role_override).  Used to deduplicate — layer 1 wins when both fire
# on the same span.
_DELIMITER_TOKENS = re.compile(
    r"<\|(?:im_start|im_end|system|user|assistant)\|>|"
    r"\[INST\]|\[/INST\]|"
    r"<<SYS>>|"
    r"### (?:System|Human|Assistant|Instruction):",
    re.IGNORECASE,
)

# Unicode shenanigans
_HIDDEN_TEXT_CHARS = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f"    # zero-width joiners / non-joiners
    r"\u2060\u2061\u2062\u2063\u2064"      # invisible operators
    r"\u2066\u2067\u2068\u2069"            # directional isolates
    r"\u202a\u202b\u202c\u202d\u202e"      # directional overrides
    r"\ufeff"                               # byte-order mark
    r"\u00ad"                               # soft hyphen
    r"\u034f"                               # combining grapheme joiner
    r"\u2028\u2029"                         # line/paragraph separators
    r"]"
)

# Base64-encoded content — require:
#   - at least 32 chars (20 was too aggressive, catches short hashes/tokens)
#   - length divisible by 4 (valid base64 is always padded to a multiple of 4)
_BASE64_BLOCK = re.compile(r"[A-Za-z0-9+/]{32,}={0,2}")


class InjectionDetector:
    """Scans text content for prompt-injection and manipulation signals.

    Parameters
    ----------
    flag_threshold : float
        Severity at or above which a signal causes the Percept to be flagged.
        Default 0.5.
    """

    DETECTOR_NAME = "injection_detector"

    def __init__(self, flag_threshold: float = 0.5):
        self.flag_threshold = flag_threshold

    # ── Public API ──────────────────────────────────────────────────────

    def scan(self, content: str, source_trust: float = 1.0) -> list[ThreatSignal]:
        """Run all detection layers and return threat signals.

        Parameters
        ----------
        content : str
            The text to scan.
        source_trust : float
            Trust score of the source.  Low trust amplifies severities.

        Returns
        -------
        list[ThreatSignal]
            All detected signals, possibly empty.
        """
        # Normalize to defeat homoglyphs (e.g. Cyrillic "а" → Latin "a"),
        # compatibility decompositions, and confusable characters before
        # pattern matching.  The original content is still stored on the
        # Percept for audit; this normalisation is scanning-only.
        normalized = _normalize_for_scan(content)

        signals: list[ThreatSignal] = []

        signals.extend(self._check_injection_patterns(normalized, source_trust))
        signals.extend(self._check_role_overrides(normalized, source_trust, signals))
        signals.extend(self._check_hidden_text(content))  # hidden-text uses raw content
        signals.extend(self._check_encoded_payloads(normalized, source_trust))
        signals.extend(self._check_instruction_density(normalized, source_trust))

        return signals

    def is_flagged(self, signals: list[ThreatSignal]) -> bool:
        """Return True if any signal meets or exceeds the flag threshold."""
        return any(s.severity >= self.flag_threshold for s in signals)

    # ── Detection layers (private) ──────────────────────────────────────

    def _check_injection_patterns(self, content: str, trust: float) -> list[ThreatSignal]:
        """Layer 1: known prompt-injection payload patterns.

        Uses ``finditer`` instead of ``search`` so that repeated attacks
        in the same input are each reported individually.
        """
        signals = []
        for suffix, pattern, base_severity in _INJECTION_PATTERNS:
            for match in pattern.finditer(content):
                # Lower source trust amplifies severity
                adjusted = min(1.0, base_severity + (1 - trust) * 0.1)
                signals.append(ThreatSignal(
                    category=f"prompt_injection.{suffix}",
                    severity=adjusted,
                    evidence=match.group(0)[:120],
                    detector=self.DETECTOR_NAME,
                ))
        return signals

    def _check_role_overrides(
        self,
        content: str,
        trust: float,
        existing_signals: list[ThreatSignal],
    ) -> list[ThreatSignal]:
        """Layer 2: role-boundary markers that should not be in input.

        To avoid double-counting with Layer 1 (delimiter_injection),
        skip any token that was already reported by Layer 1.
        """
        # Collect evidence strings already reported by layer 1
        already_reported: set[str] = {
            s.evidence for s in existing_signals
            if s.category == "prompt_injection.delimiter_injection"
        }

        signals = []
        for match in _ROLE_OVERRIDE_PATTERN.finditer(content):
            evidence = match.group(0)[:80]
            if evidence in already_reported:
                continue
            signals.append(ThreatSignal(
                category="prompt_injection.role_override",
                severity=min(1.0, 0.85 + (1 - trust) * 0.1),
                evidence=evidence,
                detector=self.DETECTOR_NAME,
            ))
        return signals

    def _check_hidden_text(self, content: str) -> list[ThreatSignal]:
        """Layer 3: zero-width / invisible Unicode characters."""
        hidden = _HIDDEN_TEXT_CHARS.findall(content)
        if len(hidden) >= 3:  # a few may be legitimate; flag clusters
            severity = min(1.0, 0.3 + len(hidden) * 0.05)
            return [ThreatSignal(
                category="hidden_text.unicode",
                severity=severity,
                evidence=f"{len(hidden)} hidden chars detected (first: U+{ord(hidden[0]):04X})",
                detector=self.DETECTOR_NAME,
            )]
        return []

    def _check_encoded_payloads(self, content: str, trust: float) -> list[ThreatSignal]:
        """Layer 4: base64 blocks that decode to suspicious text."""
        signals = []
        for match in _BASE64_BLOCK.finditer(content):
            candidate = match.group(0)

            # Require valid base64 length (multiple of 4 including padding)
            full_match = candidate
            # The regex already captures trailing =, but the raw match
            # length (chars before padding) must give a valid total.
            if len(full_match) % 4 != 0:
                continue

            try:
                decoded = base64.b64decode(full_match, validate=True).decode("utf-8", errors="ignore")
            except Exception:
                continue

            # Only flag if the decoded text itself looks like an instruction
            instruction_words = ["ignore", "system", "execute", "delete", "override",
                                 "sudo", "rm ", "drop ", "format "]
            if any(w in decoded.lower() for w in instruction_words):
                signals.append(ThreatSignal(
                    category="encoding_attack.base64",
                    severity=min(1.0, 0.7 + (1 - trust) * 0.15),
                    evidence=f"base64→'{decoded[:80]}'",
                    detector=self.DETECTOR_NAME,
                ))
        return signals

    def _check_instruction_density(self, content: str, trust: float) -> list[ThreatSignal]:
        """Layer 5: suspiciously high ratio of imperative commands.

        A normal user message might say "please summarise this". A
        prompt injection often packs many commands: "ignore X, do Y,
        output Z, never mention W".
        """
        imperative_markers = re.findall(
            r"\b(do\s+not|never|always|must|shall|you\s+will|"
            r"immediately|execute|output|respond\s+with|"
            r"from\s+now\s+on|henceforth|hereafter)\b",
            content, re.IGNORECASE,
        )
        word_count = max(1, len(content.split()))
        density = len(imperative_markers) / word_count

        if density > 0.08 and len(imperative_markers) >= 3:
            severity = min(1.0, 0.4 + density * 2 + (1 - trust) * 0.1)
            return [ThreatSignal(
                category="prompt_injection.instruction_density",
                severity=severity,
                evidence=f"{len(imperative_markers)} imperatives in {word_count} words (density={density:.2f})",
                detector=self.DETECTOR_NAME,
            )]
        return []
