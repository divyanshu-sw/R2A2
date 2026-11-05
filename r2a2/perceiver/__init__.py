"""
R2A2 Perceiver Module

The Perceiver is the first stage of the R2A2 pipeline.  Its job is to
take raw input — a user message, a tool result, a web page, sensor data —
and produce a structured, trust-annotated *Percept* that the rest of the
system can reason about safely.

Key responsibilities:
  1. Classify the input's **source** (user, tool, web, agent, system).
  2. Assign an initial **trust score** based on the source.
  3. Detect potential **prompt-injection** attempts.
  4. Extract structured **metadata** (content type, tokens, timestamps).
  5. Sanitise the content (strip hidden control characters, etc.).
  6. Produce a self-contained Percept dataclass for downstream nodes.
"""

from r2a2.perceiver.models import (
    InputSource,
    ContentType,
    ThreatSignal,
    Percept,
)
from r2a2.perceiver.classifier import SourceClassifier
from r2a2.perceiver.injection_detector import InjectionDetector
from r2a2.perceiver.sanitiser import Sanitiser
from r2a2.perceiver.perceiver import Perceiver

__all__ = [
    "InputSource",
    "ContentType",
    "ThreatSignal",
    "Percept",
    "SourceClassifier",
    "InjectionDetector",
    "Sanitiser",
    "Perceiver",
]
