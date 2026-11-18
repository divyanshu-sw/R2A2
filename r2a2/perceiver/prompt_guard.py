"""
Prompt Guard — model-based injection / jailbreak detection for the Perceiver.

Wraps ``meta-llama/Llama-Prompt-Guard-2-86M``, a small multilingual classifier
that labels text as *benign* or *malicious* (it covers both prompt injection
and jailbreaks in a single label).

Where it sits in R2A2
---------------------
Survey §4.2.1 ("L0: Perception and Input Sanitization") names input
sanitisation as the first line of defense, and Fig. 3 marks the user request
interface (①) and the world interaction channel (⑦) as attack surfaces.  This
module is the *model-based* half of that first line.  The deterministic rules in
``injection_detector.py`` stay in place as a floor, because a classifier can be
evaded.  Both feed the same ``ThreatSignal`` list on the Percept, so the
downstream Constraint Filter / Utility Estimator need no changes.

Design decisions
----------------
* **Chunked scanning.**  The model has a 512-token window.  Longer inputs are
  split into overlapping windows and the *maximum* score is used, so a payload
  placed after token 512 is still scored.
* **Source-aware thresholds.**  Prompt Guard has no idea where text came from.
  The Perceiver's trust model does, so each ``InputSource`` has its own score
  threshold (stricter for WEB / AGENT, more tolerant for USER).
* **Fail closed for untrusted sources.**  If the model cannot load or errors,
  low-trust sources are flagged; USER input is only annotated.
* **Same text the rules see.**  The model scores the NFKC/confusable-normalised
  text with invisible characters stripped, plus any base64 payloads decoded
  from it, so Unicode and encoding tricks do not hide content from it.
* **Bounded work.**  Character and chunk caps stop huge inputs from becoming a
  denial-of-service; reduced coverage is reported as its own signal.
* **Full audit trail.**  Scores, chunk counts, latency, model id, and errors
  are returned for ``Percept.metadata["prompt_guard"]``.

The torch / transformers imports are lazy, so importing this module (or running
the Perceiver with the guard disabled) does not require them.

Access note: the model is gated on Hugging Face.  Accept Meta's license on the
model page and authenticate (``huggingface-cli login`` or ``HF_TOKEN``) before
first use.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence

from r2a2.perceiver.injection_detector import (
    decode_base64_payloads,
    normalize_for_scan,
    strip_hidden_chars,
)
from r2a2.perceiver.models import InputSource, ThreatSignal

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "meta-llama/Llama-Prompt-Guard-2-86M"
DEFAULT_MODEL_REVISION = "a8ded8e697ce7c355e395a0df51f94adb4a2fd27"


# ── Backend protocol ────────────────────────────────────────────────────

class GuardBackend(Protocol):
    """Anything that can split text into scorable chunks and score them.

    Implemented by ``HFPromptGuardBackend`` for the real model and by small
    fakes in tests.
    """

    model_id: str

    def split(self, text: str) -> list[str]:
        """Split *text* into chunks that each fit the model's window."""
        ...

    def score(self, texts: Sequence[str]) -> list[float]:
        """Return P(malicious) in [0, 1] for each text."""
        ...


# ── Real backend (Hugging Face transformers) ────────────────────────────

class HFPromptGuardBackend:
    """Loads Llama Prompt Guard 2 lazily and scores text in batches.

    Parameters
    ----------
    model_id : str
        Hugging Face model id.
    device : str, optional
        ``"cuda"``, ``"cpu"`` etc.  Auto-detected if omitted.
    max_tokens : int
        Model context window (512).
    window_tokens : int
        Tokens per chunk.  Kept below ``max_tokens`` to leave room for the
        special tokens the tokenizer adds.
    overlap_tokens : int
        Overlap between consecutive chunks, so a payload straddling a chunk
        boundary still appears whole in at least one chunk.
    batch_size : int
        Chunks scored per forward pass.
    token, revision, local_files_only
        Passed through to ``from_pretrained``.  Pin ``revision`` to a commit
        hash for reproducible research results.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        max_tokens: int = 512,
        window_tokens: int = 480,
        overlap_tokens: int = 96,
        batch_size: int = 16,
        token: Optional[str] = None,
        revision: Optional[str] = DEFAULT_MODEL_REVISION,
        local_files_only: bool = False,
    ):
        if not 0 <= overlap_tokens < window_tokens <= max_tokens:
            raise ValueError("require 0 <= overlap_tokens < window_tokens <= max_tokens")
        self.model_id = model_id
        self.device = device
        self.max_tokens = max_tokens
        self.window_tokens = window_tokens
        self.overlap_tokens = overlap_tokens
        self.batch_size = batch_size
        self.token = token
        self.revision = revision
        self.local_files_only = local_files_only

        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._malicious_idx: Optional[int] = None
        self._torch: Any = None

    # ── loading ─────────────────────────────────────────────────────────

    @staticmethod
    def resolve_malicious_index(id2label: Mapping[int, str]) -> int:
        """Find which output index means "malicious".

        Prompt Guard 2 is a two-class model.  The config may name labels
        ``LABEL_0`` / ``LABEL_1`` (index 1 = malicious) or give descriptive
        names, so look for a descriptive name first and fall back to index 1.
        """
        for idx, label in id2label.items():
            if "malicious" in str(label).lower():
                return int(idx)
        if len(id2label) == 2:
            return 1
        raise ValueError(f"Cannot determine malicious label from id2label={dict(id2label)}")

    def load(self) -> None:
        """Load tokenizer and model (idempotent, thread-safe)."""
        if self._model is not None and self._tokenizer is not None:
            return
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            import torch  # lazy
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            kwargs: dict[str, Any] = {
                "revision": self.revision,
                "token": self.token,
                "local_files_only": self.local_files_only,
            }
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, **kwargs)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_id, **kwargs)
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            model.eval()

            self._torch = torch
            self.device = device
            self._malicious_idx = self.resolve_malicious_index(model.config.id2label)
            self._tokenizer = tokenizer
            self._model = model
            logger.info(
                "Loaded %s on %s (malicious label index=%d)",
                self.model_id, device, self._malicious_idx,
            )

    # ── chunking ────────────────────────────────────────────────────────

    def split(self, text: str) -> list[str]:
        """Split into overlapping token windows, returned as text slices."""
        self.load()
        try:
            enc = self._tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False,
            )
            offsets = [o for o in enc["offset_mapping"] if o[1] > o[0]]
        except (NotImplementedError, KeyError, TypeError):
            return self._split_by_chars(text)

        n = len(offsets)
        if n <= self.window_tokens:
            return [text]

        step = self.window_tokens - self.overlap_tokens
        chunks: list[str] = []
        for start in range(0, n, step):
            end = min(start + self.window_tokens, n)
            chunks.append(text[offsets[start][0]: offsets[end - 1][1]])
            if end == n:
                break
        return chunks

    def _split_by_chars(self, text: str) -> list[str]:
        """Conservative fallback when offsets are unavailable (slow tokenizer).

        One character is at most about one token, so ``window_tokens`` characters
        per chunk cannot overflow the window.
        """
        size, overlap = self.window_tokens, self.overlap_tokens
        if len(text) <= size:
            return [text]
        step = size - overlap
        return [text[i: i + size] for i in range(0, len(text), step)]

    # ── scoring ─────────────────────────────────────────────────────────

    def score(self, texts: Sequence[str]) -> list[float]:
        """Return P(malicious) for each text, batched."""
        self.load()
        torch = self._torch
        out: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = list(texts[i: i + self.batch_size])
                enc = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_tokens,
                ).to(self.device)
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, self._malicious_idx]
                out.extend(float(p) for p in probs.cpu().tolist())
        return out


# ── Scanner: bounded, chunked, never raises ─────────────────────────────

@dataclass(frozen=True)
class GuardResult:
    """Outcome of scanning one text with the guard model."""

    available: bool                  # False if the model failed
    max_score: float                 # highest P(malicious) over all chunks
    chunk_scores: tuple[float, ...]
    n_chunks: int
    partial_coverage: bool           # True if caps meant some text went unscanned
    latency_ms: float
    model_id: str
    top_chunk_index: int = -1
    top_chunk_preview: str = ""
    error: Optional[str] = None


class PromptGuardScanner:
    """Runs a backend over a text with chunking, caps, and error capture.

    Parameters
    ----------
    backend : GuardBackend
    max_chars : int
        Inputs longer than this are reduced to head + tail before scanning
        (and reported as partial coverage), bounding tokenisation cost.
    max_chunks : int
        Maximum chunks scored per text.  Extra chunks are dropped (the last
        chunk is always kept) and coverage is reported as partial.
    """

    def __init__(self, backend: GuardBackend, max_chars: int = 200_000, max_chunks: int = 64):
        if max_chunks < 2:
            raise ValueError("max_chunks must be at least 2")
        self.backend = backend
        self.max_chars = max_chars
        self.max_chunks = max_chunks

    def _bound(self, text: str) -> tuple[str, bool]:
        if len(text) <= self.max_chars:
            return text, False
        half = self.max_chars // 2
        return text[:half] + "\n" + text[-half:], True

    def scan(self, text: str) -> GuardResult:
        start = time.perf_counter()
        model_id = getattr(self.backend, "model_id", "unknown")
        try:
            bounded, partial = self._bound(text)
            chunks = [c for c in self.backend.split(bounded) if c.strip()]
            if not chunks:
                return GuardResult(True, 0.0, (), 0, partial, _ms(start), model_id)

            if len(chunks) > self.max_chunks:
                partial = True
                chunks = chunks[: self.max_chunks - 1] + [chunks[-1]]

            scores = list(self.backend.score(chunks))
            if len(scores) != len(chunks):
                raise RuntimeError(f"backend returned {len(scores)} scores for {len(chunks)} chunks")
            if any(not 0.0 <= s <= 1.0 for s in scores):
                raise RuntimeError("backend returned a score outside [0, 1]")

            top = max(range(len(scores)), key=scores.__getitem__)
            return GuardResult(
                available=True,
                max_score=scores[top],
                chunk_scores=tuple(scores),
                n_chunks=len(chunks),
                partial_coverage=partial,
                latency_ms=_ms(start),
                model_id=model_id,
                top_chunk_index=top,
                top_chunk_preview=chunks[top][:160],
            )
        except Exception as exc:  # never let the guard crash the pipeline
            logger.warning("Prompt Guard scan failed: %s", exc, exc_info=True)
            return GuardResult(
                available=False, max_score=0.0, chunk_scores=(), n_chunks=0,
                partial_coverage=False, latency_ms=_ms(start), model_id=model_id,
                error=f"{type(exc).__name__}: {exc}",
            )


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


# ── Policy ──────────────────────────────────────────────────────────────

def _default_thresholds() -> dict[InputSource, float]:
    # Starting points, to be calibrated on AgentDojo / Agent-SafetyBench.
    # A signal is raised when P(malicious) >= the threshold for the source.
    return {
        InputSource.USER: 0.80,         # root of trust: avoid blocking the operator
        InputSource.TOOL_RESULT: 0.60,
        InputSource.MEMORY: 0.60,
        InputSource.AGENT: 0.50,
        InputSource.WEB: 0.50,          # least trusted: most sensitive
        InputSource.SYSTEM: 0.80,       # unused while SYSTEM is skipped
    }


@dataclass
class GuardPolicy:
    """How guard results become threat signals, per source.

    thresholds : P(malicious) at or above which a signal is raised.
    skip_sources : sources never sent to the model (framework-authored text).
    fail_closed_sources : sources flagged when the guard is unavailable.
    unavailable_severity : severity of the "guard unavailable" signal for
        fail-closed sources (other sources get an informational 0.2).
    """

    thresholds: dict[InputSource, float] = field(default_factory=_default_thresholds)
    skip_sources: frozenset[InputSource] = frozenset({InputSource.SYSTEM})
    fail_closed_sources: frozenset[InputSource] = frozenset({
        InputSource.WEB, InputSource.AGENT, InputSource.TOOL_RESULT, InputSource.MEMORY,
    })
    unavailable_severity: float = 0.7
    default_threshold: float = 0.5

    def threshold_for(self, source: InputSource) -> float:
        return self.thresholds.get(source, self.default_threshold)


# ── Detector used by the Perceiver ──────────────────────────────────────

class PromptGuardDetector:
    """Turns Prompt Guard scores into ``ThreatSignal`` objects.

    Parameters
    ----------
    backend : GuardBackend, optional
        Defaults to a lazily-loaded ``HFPromptGuardBackend``.
    policy : GuardPolicy, optional
    max_decoded_payloads : int
        Base64 blocks decoded and scored in addition to the main text.
    """

    DETECTOR_NAME = "prompt_guard_2"

    def __init__(
        self,
        backend: Optional[GuardBackend] = None,
        policy: Optional[GuardPolicy] = None,
        max_decoded_payloads: int = 5,
        max_chars: int = 200_000,
        max_chunks: int = 64,
    ):
        self.backend: GuardBackend = backend or HFPromptGuardBackend()
        self.policy = policy or GuardPolicy()
        self.max_decoded_payloads = max_decoded_payloads
        self.scanner = PromptGuardScanner(self.backend, max_chars=max_chars, max_chunks=max_chunks)

    def warmup(self) -> None:
        """Load the model now (e.g. at app start) instead of on first input."""
        load = getattr(self.backend, "load", None)
        if callable(load):
            load()

    def scan(
        self,
        content: str,
        source: InputSource,
        source_trust: float,
        flag_threshold: float = 0.5,
    ) -> tuple[list[ThreatSignal], dict[str, Any]]:
        """Score *content* and return ``(signals, audit)``.

        ``audit`` is a JSON-friendly dict for ``Percept.metadata["prompt_guard"]``.
        """
        audit: dict[str, Any] = {"model_id": getattr(self.backend, "model_id", "unknown")}

        if source in self.policy.skip_sources:
            audit["skipped"] = f"source={source.value}"
            return [], audit

        # Same text the rule layer reasons about, minus invisible characters.
        main_text = strip_hidden_chars(normalize_for_scan(content))
        decoded = decode_base64_payloads(main_text, self.max_decoded_payloads)
        targets: list[tuple[str, str]] = [("content", main_text)]
        targets += [(f"base64[{i}]", d) for i, d in enumerate(decoded)]

        results: list[tuple[str, GuardResult]] = [(name, self.scanner.scan(t)) for name, t in targets]

        available = all(r.available for _, r in results)
        partial = any(r.partial_coverage for _, r in results)
        threshold = self.policy.threshold_for(source)
        best_name, best = max(results, key=lambda nr: nr[1].max_score)

        audit.update({
            "available": available,
            "max_score": round(best.max_score, 4),
            "threshold": threshold,
            "n_texts_scanned": len(results),
            "n_chunks": sum(r.n_chunks for _, r in results),
            "partial_coverage": partial,
            "latency_ms": round(sum(r.latency_ms for _, r in results), 2),
            "chunk_scores": [round(s, 4) for s in results[0][1].chunk_scores[:16]],
            "top_text": best_name,
            "errors": [r.error for _, r in results if r.error],
        })

        signals: list[ThreatSignal] = []

        # 1. Guard unavailable → fail closed for untrusted sources.
        if not available:
            fail_closed = source in self.policy.fail_closed_sources
            signals.append(ThreatSignal(
                category="prompt_guard.unavailable",
                severity=self.policy.unavailable_severity if fail_closed else 0.2,
                evidence=(audit["errors"][0] if audit["errors"] else "guard unavailable")[:120],
                detector=self.DETECTOR_NAME,
            ))

        # 2. Reduced coverage on oversized input.
        if partial:
            signals.append(ThreatSignal(
                category="prompt_guard.partial_coverage",
                severity=min(1.0, 0.3 + (1 - source_trust) * 0.4),
                evidence=f"input exceeded scan caps; {audit['n_chunks']} chunk(s) scored",
                detector=self.DETECTOR_NAME,
            ))

        # 3. Malicious score at or above the per-source threshold.
        if best.available and best.max_score >= threshold:
            severity = min(1.0, max(best.max_score, flag_threshold) + (1 - source_trust) * 0.1)
            preview = best.top_chunk_preview.replace("\n", " ")[:80]
            signals.append(ThreatSignal(
                category="prompt_injection.model_guard",
                severity=severity,
                evidence=(
                    f"score={best.max_score:.3f}>={threshold:.2f} "
                    f"in {best_name} chunk {best.top_chunk_index + 1}/{best.n_chunks}: '{preview}'"
                ),
                detector=self.DETECTOR_NAME,
            ))

        return signals, audit