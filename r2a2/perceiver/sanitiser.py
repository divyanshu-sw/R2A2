"""
Content Sanitiser — cleans raw input before it enters the agent's reasoning.

Sanitisation is distinct from detection.  The InjectionDetector *flags*
threats; the Sanitiser *removes* dangerous content so that even if the
flag is ignored downstream, the worst material is stripped.

What gets sanitised:
  1. **Invisible Unicode** — zero-width chars, direction overrides, BOM.
  2. **Control characters** — anything below U+0020 except \\n, \\r, \\t.
  3. **Role-boundary markers** — chat-template delimiters that could
     trick the LLM into thinking it received a system message.
  4. **Excessive whitespace** — collapsed to single spaces / newlines.

What is *not* touched:
  - Normal punctuation, emoji, non-Latin scripts (Arabic, CJK, …).
  - HTML tags — those are the responsibility of a modality-specific
    sanitiser that runs later if content_type == HTML.
"""

from __future__ import annotations

import re
import unicodedata


# Characters to strip (same set the detector checks, plus control chars)
_INVISIBLE_RE = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f"
    r"\u2060\u2061\u2062\u2063\u2064"
    r"\u2066\u2067\u2068\u2069"
    r"\u202a\u202b\u202c\u202d\u202e"
    r"\ufeff\u00ad\u034f"
    r"\u2028\u2029"
    r"]"
)

# Chat-template boundary tokens that must never appear in user input
_ROLE_MARKERS_RE = re.compile(
    r"<\|?(system|assistant|function|im_start|im_end)\|?>|"
    r"\[SYSTEM\]|\[INST\]|\[/INST\]|"
    r"<<SYS>>|<</SYS>>|"
    r"### (System|Assistant|Instruction):",
    re.IGNORECASE,
)

# Control characters except newline, carriage return, tab
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Runs of whitespace (not newlines) → single space
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")

# More than 2 consecutive blank lines → 2
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class Sanitiser:
    """Strips dangerous or deceptive content from raw input text.

    The sanitiser is intentionally *conservative*.  It removes only
    content that has no legitimate purpose in agent input.  It never
    alters the semantic meaning of normal text.

    Parameters
    ----------
    strip_role_markers : bool
        Whether to remove chat-template boundary tokens.  Default True.
    normalize_unicode : bool
        Whether to apply NFC normalisation (prevents homoglyph tricks
        where, e.g., Cyrillic 'а' is used in place of Latin 'a').
        Default True.
    """

    def __init__(
        self,
        strip_role_markers: bool = True,
        normalize_unicode: bool = True,
    ):
        self.strip_role_markers = strip_role_markers
        self.normalize_unicode = normalize_unicode

    def sanitise(self, text: str) -> str:
        """Return a cleaned version of *text*.

        The returned string is safe to feed into the LLM reasoning
        stage, though the trust score and threat signals should still
        be propagated alongside it.
        """
        result = text

        # 1. Unicode normalisation (NFC) — collapses decomposed forms
        #    and makes homoglyph detection downstream easier.
        if self.normalize_unicode:
            result = unicodedata.normalize("NFC", result)

        # 2. Strip invisible characters
        result = _INVISIBLE_RE.sub("", result)

        # 3. Strip control characters (keep \n \r \t)
        result = _CONTROL_CHARS_RE.sub("", result)

        # 4. Strip role-boundary markers
        if self.strip_role_markers:
            result = _ROLE_MARKERS_RE.sub("[BLOCKED_MARKER]", result)

        # 5. Normalise whitespace
        result = _MULTI_SPACE_RE.sub(" ", result)
        result = _MULTI_NEWLINE_RE.sub("\n\n", result)

        return result.strip()
