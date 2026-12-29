"""Model-independent recognition, alignment and tracking contracts.

Implementation Phase 1, milestone A1 (``docs/PHASE1_ARCHITECTURE.md`` §3).

Pipeline::

    AudioChunk -> RecognitionProvider -> RecognitionResult
               -> PassageAligner (AlignmentSession) -> AlignmentHypotheses
               -> WordTracker (TrackingSession) -> TrackingDecision
               -> backend API (TrackingUpdate) -> frontend highlight

This module defines data structures, invariants and interfaces only. It
contains no recognition model, no alignment algorithm and no tracking logic.
It depends only on the standard library, NumPy and the frozen Phase 1 passage
types; it must never import a model library, the web framework or ``backend``
(enforced by ``ml/tests/test_tracking_contracts.py``).

Privacy: audio sample bytes and posterior arrays are excluded from ``repr`` so
that logging a contract object never writes audio content to logs.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
from uuid import UUID

import numpy as np

from ml.data.quran_passages import AssembledPassage
from ml.tracking.vocabulary import (
    INVALID_AUDIO_CODES,
    PROCESSING_ERROR_CODES,
    AudioActivity,
    ErrorCode,
    EvidenceKind,
    ProviderKind,
    RecognitionStatus,
    TrackingEvent,
    TrackingStatus,
    UncertaintyReason,
    UnitType,
)

REQUIRED_SAMPLE_RATE_HZ = 16_000
REQUIRED_CHANNELS = 1
BYTES_PER_SAMPLE = 2
SAMPLE_FORMAT = "pcm_s16le"
"""In-memory sample format of ``AudioChunk.samples`` (``config/default.yaml``)."""

AUDIO_MEDIA_TYPE = "audio/L16"
AUDIO_CONTENT_TYPE = "audio/L16;rate=16000;channels=1"
"""Wire format of API-03 bodies, declared by the standard ``Content-Type`` header.

``audio/L16`` (RFC 2586 / RFC 3551) is 16-bit linear PCM in network byte order
(big-endian), with ``rate`` and ``channels`` parameters. The A6 decoder converts
it once to the little-endian ``SAMPLE_FORMAT`` held in ``AudioChunk``.
"""
MAX_SAFE_MESSAGE_LENGTH = 300


class ContractViolation(ValueError):
    """A value does not satisfy an A1 contract invariant."""


class InvalidAudioError(ContractViolation):
    """Audio input cannot be used; maps to ``TrackingStatus.INVALID_AUDIO``."""

    def __init__(self, error_code: ErrorCode, message: str) -> None:
        if error_code not in INVALID_AUDIO_CODES:
            raise ValueError(f"{error_code!r} is not an INVALID_AUDIO error code")
        super().__init__(message)
        self.error_code = error_code


class ProviderUnavailableError(RuntimeError):
    """A provider cannot load or serve; maps to ``PROVIDER_UNAVAILABLE``.

    Raised by ``RecognitionProvider.load()``. It must never be swallowed: the
    caller reports it (API-02 answers 503; a running session returns
    ``PROCESSING_ERROR``) and never fabricates a position (SRS BR-20).
    """

    error_code = ErrorCode.PROVIDER_UNAVAILABLE


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractViolation(message)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_non_negative_int(value: object, name: str) -> None:
    _require(_is_int(value) and value >= 0, f"{name} must be an int >= 0, got {value!r}")


def _require_optional_non_negative_int(value: object, name: str) -> None:
    if value is not None:
        _require_non_negative_int(value, name)


def _require_text(value: object, name: str) -> None:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")


def _require_finite(value: object, name: str) -> None:
    _require(
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{name} must be a finite number, got {value!r}",
    )


def _require_enum(value: object, enum_type: type, name: str) -> None:
    _require(isinstance(value, enum_type), f"{name} must be a {enum_type.__name__}")


def _require_safe_message(message: object) -> None:
    if message is not None:
        _require(
            isinstance(message, str) and len(message) <= MAX_SAFE_MESSAGE_LENGTH,
            f"message must be a string of at most {MAX_SAFE_MESSAGE_LENGTH} characters",
        )


# ---------------------------------------------------------------------------
# Audio input
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """One validated chunk of a session's audio stream, held in memory only.

    ``samples`` is mono 16-bit little-endian PCM at 16 kHz (decoded from the
    big-endian ``audio/L16`` wire body by A6). Duration limits per
    chunk are set in A6 configuration. ``capture_start_ts`` is the client's
    monotonic-clock capture time; it is echoed for latency bookkeeping and is
    never subtracted from a server timestamp (different clocks).
    """

    session_id: UUID
    sequence_number: int
    stream_start_ms: int
    samples: bytes = field(repr=False)
    sample_rate_hz: int = REQUIRED_SAMPLE_RATE_HZ
    channels: int = REQUIRED_CHANNELS
    capture_start_ts: float | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.session_id, UUID), "session_id must be a UUID")
        _require_non_negative_int(self.sequence_number, "sequence_number")
        _require_non_negative_int(self.stream_start_ms, "stream_start_ms")
        if self.sample_rate_hz != REQUIRED_SAMPLE_RATE_HZ or self.channels != REQUIRED_CHANNELS:
            raise InvalidAudioError(
                ErrorCode.UNSUPPORTED_AUDIO_FORMAT,
                f"audio must be {REQUIRED_SAMPLE_RATE_HZ} Hz, {REQUIRED_CHANNELS} channel",
            )
        if not isinstance(self.samples, bytes):
            raise InvalidAudioError(ErrorCode.MALFORMED_AUDIO, "samples must be bytes")
        if len(self.samples) == 0:
            raise InvalidAudioError(ErrorCode.EMPTY_AUDIO, "audio chunk is empty")
        if len(self.samples) % BYTES_PER_SAMPLE != 0:
            raise InvalidAudioError(
                ErrorCode.MALFORMED_AUDIO, "PCM16 audio must have an even number of bytes"
            )
        if self.capture_start_ts is not None:
            _require_finite(self.capture_start_ts, "capture_start_ts")

    @property
    def num_samples(self) -> int:
        return len(self.samples) // BYTES_PER_SAMPLE

    @property
    def duration_ms(self) -> float:
        return self.num_samples * 1000.0 / self.sample_rate_hz

    @property
    def stream_end_ms(self) -> float:
        return self.stream_start_ms + self.duration_ms


# ---------------------------------------------------------------------------
# Recognition provider and its output
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """What a provider honestly emits. Checked by the conformance suite."""

    unit_type: UnitType
    emits_tokens: bool
    emits_token_timing: bool
    emits_confidence: bool
    emits_frame_posteriors: bool
    unit_inventory_id: str | None = None

    def __post_init__(self) -> None:
        _require_enum(self.unit_type, UnitType, "unit_type")
        _require(
            self.emits_tokens or self.emits_frame_posteriors,
            "a provider must emit tokens, frame posteriors, or both",
        )
        _require(
            self.emits_tokens or not (self.emits_token_timing or self.emits_confidence),
            "token timing and confidence require emits_tokens",
        )
        if self.emits_frame_posteriors:
            _require_text(self.unit_inventory_id, "unit_inventory_id")


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    """Stable identity of a provider, logged with every result."""

    provider_id: str
    version: str
    kind: ProviderKind
    capabilities: ProviderCapabilities
    licence_ref: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.provider_id, "provider_id")
        _require_text(self.version, "version")
        _require_enum(self.kind, ProviderKind, "kind")
        _require(isinstance(self.capabilities, ProviderCapabilities), "capabilities type mismatch")
        if self.kind is not ProviderKind.SCRIPTED:
            # D-029 / D-031: a real model needs a recorded licence entry before use.
            _require_text(self.licence_ref, "licence_ref (required for non-scripted providers)")


@dataclass(frozen=True, slots=True)
class ProviderHealth:
    """Result of ``RecognitionProvider.health()``."""

    ready: bool
    error_code: ErrorCode | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        if self.ready:
            _require(self.error_code is None, "a ready provider has no error_code")
        else:
            _require(
                self.error_code is ErrorCode.PROVIDER_UNAVAILABLE,
                "an unready provider reports PROVIDER_UNAVAILABLE",
            )
        _require_safe_message(self.message)


@dataclass(frozen=True, slots=True)
class Token:
    """One unit of provider output. ``text`` is raw; only the aligner normalises it."""

    text: str
    unit_type: UnitType
    start_ms: int | None = None
    end_ms: int | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.text, str) and self.text != "", "token text must be non-empty")
        _require_enum(self.unit_type, UnitType, "unit_type")
        _require(
            (self.start_ms is None) == (self.end_ms is None),
            "token start_ms and end_ms must be given together",
        )
        if self.start_ms is not None:
            _require_non_negative_int(self.start_ms, "start_ms")
            _require_non_negative_int(self.end_ms, "end_ms")
            _require(self.end_ms >= self.start_ms, "token end_ms must be >= start_ms")
        if self.confidence is not None:
            _require_finite(self.confidence, "confidence")
            _require(0.0 <= self.confidence <= 1.0, "confidence must be in [0, 1]")

    @property
    def has_timing(self) -> bool:
        return self.start_ms is not None


@dataclass(frozen=True, slots=True, eq=False)
class FramePosteriors:
    """Frame-level log-probabilities for CTC-style alignment (Implementation Phase 2).

    ``log_probs`` is a ``T x V`` float32 array; column ``v`` is
    ``unit_inventory[v]``. ``blank_index`` is the CTC blank column, or ``None``
    for a non-CTC model. The stored array is a read-only view.
    """

    unit_inventory_id: str
    unit_inventory: tuple[str, ...]
    blank_index: int | None
    frame_shift_ms: float
    start_ms: int
    log_probs: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        _require_text(self.unit_inventory_id, "unit_inventory_id")
        _require(
            isinstance(self.unit_inventory, tuple) and len(self.unit_inventory) > 0,
            "unit_inventory must be a non-empty tuple",
        )
        _require(
            len(set(self.unit_inventory)) == len(self.unit_inventory),
            "unit_inventory labels must be unique",
        )
        if self.blank_index is not None:
            _require(
                _is_int(self.blank_index) and 0 <= self.blank_index < len(self.unit_inventory),
                "blank_index must index unit_inventory",
            )
        _require_finite(self.frame_shift_ms, "frame_shift_ms")
        _require(self.frame_shift_ms > 0, "frame_shift_ms must be > 0")
        _require_non_negative_int(self.start_ms, "start_ms")
        _require(isinstance(self.log_probs, np.ndarray), "log_probs must be a numpy array")
        _require(self.log_probs.dtype == np.float32, "log_probs must be float32")
        _require(self.log_probs.ndim == 2, "log_probs must be 2-D (frames x units)")
        _require(self.log_probs.shape[0] >= 1, "log_probs must have at least one frame")
        _require(
            self.log_probs.shape[1] == len(self.unit_inventory),
            "log_probs columns must match unit_inventory length",
        )
        view = self.log_probs.view()
        view.flags.writeable = False
        object.__setattr__(self, "log_probs", view)

    @property
    def num_frames(self) -> int:
        return int(self.log_probs.shape[0])

    @property
    def end_ms(self) -> float:
        return self.start_ms + self.num_frames * self.frame_shift_ms


@dataclass(frozen=True, slots=True)
class RecognitionTimings:
    """Provider-side timing; ``inference_ms`` feeds the ``D-026`` breakdown."""

    inference_ms: float

    def __post_init__(self) -> None:
        _require_finite(self.inference_ms, "inference_ms")
        _require(self.inference_ms >= 0, "inference_ms must be >= 0")


@dataclass(frozen=True, slots=True, eq=False)
class RecognitionResult:
    """Output of one ``RecognitionProvider.process`` call.

    Token revision semantics: when ``replaces_from_ms`` is ``None`` the tokens
    are incremental (they extend the stream's previous hypothesis). When it is
    set, they replace every earlier token of this stream at or after that
    stream time (for re-decoding providers). Tokens ending before
    ``stable_until_ms`` will not be revised again. ``frame_posteriors`` carries
    its own ``start_ms``. A provider never receives the passage or reference
    text; constraining output to the passage is the aligner's job.
    """

    provider_id: str
    provider_kind: ProviderKind
    provider_version: str
    sequence_number: int
    status: RecognitionStatus
    timings: RecognitionTimings
    tokens: tuple[Token, ...] = ()
    replaces_from_ms: int | None = None
    stable_until_ms: int | None = None
    frame_posteriors: FramePosteriors | None = None
    preview_frames: FramePosteriors | None = None
    error_code: ErrorCode | None = None
    message: str | None = None
    end_of_segment: bool = False

    def __post_init__(self) -> None:
        _require_text(self.provider_id, "provider_id")
        _require_enum(self.provider_kind, ProviderKind, "provider_kind")
        _require_text(self.provider_version, "provider_version")
        _require_non_negative_int(self.sequence_number, "sequence_number")
        _require_enum(self.status, RecognitionStatus, "status")
        _require(isinstance(self.timings, RecognitionTimings), "timings type mismatch")
        _require(
            isinstance(self.tokens, tuple) and all(isinstance(t, Token) for t in self.tokens),
            "tokens must be a tuple of Token",
        )
        _require_optional_non_negative_int(self.replaces_from_ms, "replaces_from_ms")
        _require_optional_non_negative_int(self.stable_until_ms, "stable_until_ms")
        _require(
            self.frame_posteriors is None or isinstance(self.frame_posteriors, FramePosteriors),
            "frame_posteriors type mismatch",
        )
        _require_safe_message(self.message)

        if self.status is RecognitionStatus.ERROR:
            _require(
                self.error_code in PROCESSING_ERROR_CODES,
                "status ERROR requires a processing error_code",
            )
        elif self.status is RecognitionStatus.INVALID_AUDIO:
            _require(
                self.error_code in INVALID_AUDIO_CODES,
                "status INVALID_AUDIO requires an invalid-audio error_code",
            )
        else:
            _require(self.error_code is None, f"status {self.status} must not carry error_code")

        if self.status in (RecognitionStatus.ERROR, RecognitionStatus.INVALID_AUDIO):
            _require(
                not self.tokens and self.frame_posteriors is None,
                "failed results carry no tokens or posteriors (no fabricated output, BR-20)",
            )
        if self.status is RecognitionStatus.NO_SPEECH:
            _require(not self.tokens, "NO_SPEECH results carry no tokens")


@runtime_checkable
class StreamHandle(Protocol):
    """Opaque per-session provider state handle."""

    @property
    def session_id(self) -> UUID: ...


@runtime_checkable
class RecognitionProvider(Protocol):
    """Replaceable recognition component (scripted, temporary baseline or trained).

    Contract:
    - ``load()`` raises ``ProviderUnavailableError`` on failure; never swallowed.
    - ``process()`` returns a ``RecognitionResult``; on internal failure it
      returns status ``ERROR`` rather than raising. The pipeline enforces the
      configured timeout and maps a timeout to ``PROVIDER_TIMEOUT`` (A6).
    - ``process()`` receives no reference text.
    - ``close_stream()`` releases per-session state and discards all audio held.
    - Audio is never written to disk, logs or a third party.
    """

    @property
    def info(self) -> ProviderInfo: ...

    def load(self) -> None: ...

    def health(self) -> ProviderHealth: ...

    def open_stream(self, session_id: UUID) -> StreamHandle: ...

    def process(self, handle: StreamHandle, chunk: AudioChunk) -> RecognitionResult: ...

    def close_stream(self, handle: StreamHandle) -> None: ...


def check_result_conforms(result: RecognitionResult, info: ProviderInfo) -> list[str]:
    """Return honest-capability violations of ``result`` against ``info`` (empty if none).

    Used by the provider conformance suite (A7, A9): a provider must not emit
    anything its declared capabilities do not include.
    """
    violations: list[str] = []
    caps = info.capabilities
    if result.provider_id != info.provider_id:
        violations.append("provider_id does not match provider info")
    if result.provider_kind is not info.kind:
        violations.append("provider_kind does not match provider info")
    if result.provider_version != info.version:
        violations.append("provider_version does not match provider info")
    if result.tokens and not caps.emits_tokens:
        violations.append("tokens emitted but emits_tokens is false")
    for index, token in enumerate(result.tokens):
        if token.unit_type is not caps.unit_type:
            violations.append(f"token {index} unit_type differs from capabilities")
        if token.has_timing and not caps.emits_token_timing:
            violations.append(f"token {index} has timing but emits_token_timing is false")
        if token.confidence is not None and not caps.emits_confidence:
            violations.append(f"token {index} has confidence but emits_confidence is false")
    if result.frame_posteriors is not None:
        if not caps.emits_frame_posteriors:
            violations.append("frame_posteriors emitted but emits_frame_posteriors is false")
        elif result.frame_posteriors.unit_inventory_id != caps.unit_inventory_id:
            violations.append("frame_posteriors unit_inventory_id differs from capabilities")
    return violations


# ---------------------------------------------------------------------------
# Passage alignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ComponentInfo:
    """Identity of an aligner or tracker implementation."""

    component_id: str
    version: str

    def __post_init__(self) -> None:
        _require_text(self.component_id, "component_id")
        _require_text(self.version, "version")


@dataclass(frozen=True, slots=True)
class AlignmentAnchor:
    """Context the tracker gives the aligner for one update.

    ``last_valid_position`` only centres the search window. Per ``D-027`` it is
    never evidence: both copies of an identical Ayah inside the passage must
    stay candidates whatever the anchor is.

    ``pause_boundary`` is true when a deliberate user pause (API-11/12) occurred
    since the previous update. Captured audio on each side of it may look
    contiguous in stream time, so the aligner must treat it as a pause: no
    continuous path and no ``SAME_BREATH_PRECEDING`` evidence across it.
    """

    last_valid_position: int | None
    recitation_started: bool
    pause_boundary: bool = False

    def __post_init__(self) -> None:
        _require_optional_non_negative_int(self.last_valid_position, "last_valid_position")


@dataclass(frozen=True, slots=True)
class AlignmentCandidate:
    """One hypothesis for where the newest recited audio ends in the passage.

    Positions are zero-based passage positions (``D-005``). ``end_position`` is
    the latest word the path has completed (design §4.4 step 4) and must be in
    ``covered_positions``.
    """

    end_position: int
    score: float
    covered_positions: tuple[int, ...]
    evidence: frozenset[EvidenceKind]
    start_position: int | None = None
    skipped_positions: tuple[int, ...] = ()
    restart_from_position: int | None = None

    def __post_init__(self) -> None:
        _require_non_negative_int(self.end_position, "end_position")
        _require_finite(self.score, "score")
        _require(
            isinstance(self.covered_positions, tuple) and len(self.covered_positions) > 0,
            "covered_positions must be a non-empty tuple",
        )
        for position in self.covered_positions:
            _require_non_negative_int(position, "covered position")
        _require(
            list(self.covered_positions) == sorted(set(self.covered_positions)),
            "covered_positions must be sorted and unique",
        )
        _require(self.end_position in self.covered_positions, "end_position must be covered")
        _require(
            isinstance(self.evidence, frozenset)
            and all(isinstance(e, EvidenceKind) for e in self.evidence),
            "evidence must be a frozenset of EvidenceKind",
        )
        _require_optional_non_negative_int(self.start_position, "start_position")
        for position in self.skipped_positions:
            _require_non_negative_int(position, "skipped position")
        _require(
            not set(self.skipped_positions) & set(self.covered_positions),
            "a skipped position cannot also be covered",
        )
        _require_optional_non_negative_int(self.restart_from_position, "restart_from_position")
        _require(
            (EvidenceKind.SKIP in self.evidence) == bool(self.skipped_positions),
            "SKIP evidence and skipped_positions must go together",
        )
        _require(
            (EvidenceKind.RESTART in self.evidence) == (self.restart_from_position is not None),
            "RESTART evidence and restart_from_position must go together",
        )

    def all_positions(self) -> tuple[int, ...]:
        extra = (self.start_position, self.restart_from_position)
        return (
            *self.covered_positions,
            *self.skipped_positions,
            *(p for p in extra if p is not None),
        )


@dataclass(frozen=True, slots=True)
class AlignmentHypotheses:
    """Ranked candidates for one recognition result, best first.

    ``margin_to_runner_up`` is the score gap between the best candidate and the
    best candidate with a *different* ``end_position`` (``None`` when there is
    no such competitor). For an identical Ayah, the other copy is always a
    competitor (``D-027``). Scores are aligner-native and uncalibrated in
    Implementation Phase 1.
    """

    sequence_number: int
    aligner: ComponentInfo
    audio_activity: AudioActivity
    candidates: tuple[AlignmentCandidate, ...]
    margin_to_runner_up: float | None
    off_passage_score: float | None = None
    alignment_ms: float = 0.0

    def __post_init__(self) -> None:
        _require_non_negative_int(self.sequence_number, "sequence_number")
        _require(isinstance(self.aligner, ComponentInfo), "aligner type mismatch")
        _require_enum(self.audio_activity, AudioActivity, "audio_activity")
        _require(
            isinstance(self.candidates, tuple)
            and all(isinstance(c, AlignmentCandidate) for c in self.candidates),
            "candidates must be a tuple of AlignmentCandidate",
        )
        scores = [c.score for c in self.candidates]
        _require(scores == sorted(scores, reverse=True), "candidates must be sorted best first")
        distinct_ends = {c.end_position for c in self.candidates}
        if self.margin_to_runner_up is not None:
            _require_finite(self.margin_to_runner_up, "margin_to_runner_up")
            _require(self.margin_to_runner_up >= 0, "margin_to_runner_up must be >= 0")
            _require(len(distinct_ends) >= 2, "a margin needs a competitor with a different end")
        if self.off_passage_score is not None:
            _require_finite(self.off_passage_score, "off_passage_score")
        _require_finite(self.alignment_ms, "alignment_ms")
        _require(self.alignment_ms >= 0, "alignment_ms must be >= 0")


def check_hypotheses_within_passage(
    hypotheses: AlignmentHypotheses, passage: AssembledPassage
) -> list[str]:
    """Return violations if any candidate refers to a position outside ``passage``."""
    violations: list[str] = []
    for index, candidate in enumerate(hypotheses.candidates):
        for position in candidate.all_positions():
            if position >= passage.total_words:
                violations.append(
                    f"candidate {index} position {position} is outside passage "
                    f"{passage.passage_id} (0..{passage.total_words - 1})"
                )
    return violations


@runtime_checkable
class AlignmentSession(Protocol):
    """Per-session aligner state for one passage."""

    def update(self, result: RecognitionResult, anchor: AlignmentAnchor) -> AlignmentHypotheses:
        """Align one result against the passage. Raises on internal failure."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class PassageAligner(Protocol):
    """Aligns recognition output against the selected canonical passage.

    Implementations: ``TextTokenAligner`` (A4, uses tokens) and
    ``PosteriorAligner`` (Implementation Phase 2, uses ``frame_posteriors``).
    An aligner reads canonical words only through the frozen
    ``AssembledPassage``; it never modifies display text and normalises only
    for matching (frozen ``normalize_arabic_text``, ``D-011``).
    """

    @property
    def component(self) -> ComponentInfo: ...

    def accepts(self, capabilities: ProviderCapabilities) -> bool: ...

    def start(self, passage: AssembledPassage) -> AlignmentSession: ...


# ---------------------------------------------------------------------------
# Word tracking
# ---------------------------------------------------------------------------


#: Events that can carry word details (F-04). ``AMBIGUITY_RESOLVED`` never does.
DETAILED_EVENTS = frozenset(
    {TrackingEvent.SKIP_DETECTED, TrackingEvent.LOW_MATCH_WORD, TrackingEvent.RESTART}
)


@dataclass(frozen=True, slots=True)
class TrackingEventDetail:
    """Which passage words an event concerns (F-04, approved A1 change 2026-12-25).

    ``positions``/``word_ids`` are the passage words the event is about, in passage
    order; their canonical display text is the correct (expected) reading:
    - ``SKIP_DETECTED``: words the confirmed path passed without hearing them.
    - ``LOW_MATCH_WORD``: words the path passed with a poor match. What was
      actually said is not known to the tracker and is never reported.
    - ``RESTART``: the newly confirmed word after going back; ``from_position``/
      ``from_word_id`` give the last valid position before the restart.

    These are position events, not judgements of pronunciation, Tajweed or
    proficiency (``D-007``). A low match can be a wrong word or a recognition
    error; the tracker cannot tell which.
    """

    event: TrackingEvent
    positions: tuple[int, ...]
    word_ids: tuple[str, ...]
    from_position: int | None = None
    from_word_id: str | None = None

    def __post_init__(self) -> None:
        _require(self.event in DETAILED_EVENTS, f"event {self.event} carries no word details")
        _require(
            isinstance(self.positions, tuple) and len(self.positions) > 0,
            "positions must be a non-empty tuple",
        )
        for position in self.positions:
            _require_non_negative_int(position, "event position")
        _require(
            list(self.positions) == sorted(set(self.positions)),
            "event positions must be sorted and unique",
        )
        _require(
            isinstance(self.word_ids, tuple) and len(self.word_ids) == len(self.positions),
            "word_ids must match positions one to one",
        )
        for word_id in self.word_ids:
            _require_text(word_id, "event word_id")
        _require_optional_non_negative_int(self.from_position, "from_position")
        _require(
            (self.from_position is None) == (self.from_word_id is None),
            "from_position and from_word_id must be set together",
        )
        if self.event is TrackingEvent.RESTART:
            _require(self.from_position is not None, "RESTART details need from_position")
            _require(
                len(self.positions) == 1 and self.positions[0] < self.from_position,
                "a RESTART goes back to one earlier position",
            )
        else:
            _require(self.from_position is None, "only RESTART carries from_position")


@dataclass(frozen=True, slots=True)
class TrackingDecision:
    """The tracker's output for one chunk (wrapped by the API as ``TrackingUpdate``).

    Invariants (checked here):
    - ``position``/``word_id`` are set only for ``POSITION_AVAILABLE``, and then
      equal ``last_valid_position``/``last_valid_word_id``.
    - Any other status leaves ``position`` and ``word_id`` null and carries the
      retained ``last_valid_*`` unchanged (``D-006``).
    - ``uncertainty_reason`` is set exactly when status is ``UNCERTAIN``.
    - ``error_code`` is set exactly for ``INVALID_AUDIO`` and ``PROCESSING_ERROR``.
    Word IDs must equal the frozen passage map (``check_decision_against_passage``).
    """

    sequence_number: int
    status: TrackingStatus
    position: int | None
    word_id: str | None
    last_valid_position: int | None
    last_valid_word_id: str | None
    score: float | None = None
    score_calibrated: bool = False
    uncertainty_reason: UncertaintyReason | None = None
    error_code: ErrorCode | None = None
    events: tuple[TrackingEvent, ...] = ()
    event_details: tuple[TrackingEventDetail, ...] = ()

    def __post_init__(self) -> None:
        _require_non_negative_int(self.sequence_number, "sequence_number")
        _require_enum(self.status, TrackingStatus, "status")
        _require_optional_non_negative_int(self.position, "position")
        _require_optional_non_negative_int(self.last_valid_position, "last_valid_position")
        _require(
            (self.position is None) == (self.word_id is None),
            "position and word_id must be set together",
        )
        _require(
            (self.last_valid_position is None) == (self.last_valid_word_id is None),
            "last_valid_position and last_valid_word_id must be set together",
        )
        if self.status is TrackingStatus.POSITION_AVAILABLE:
            _require(self.position is not None, "POSITION_AVAILABLE requires a position")
            _require(
                self.last_valid_position == self.position
                and self.last_valid_word_id == self.word_id,
                "a confirmed position becomes the last valid position",
            )
        else:
            _require(
                self.position is None,
                f"status {self.status} must not carry a position (retain last valid, D-006)",
            )
        if self.status is TrackingStatus.UNCERTAIN:
            _require_enum(self.uncertainty_reason, UncertaintyReason, "uncertainty_reason")
        else:
            _require(self.uncertainty_reason is None, "uncertainty_reason only with UNCERTAIN")
        if self.status is TrackingStatus.INVALID_AUDIO:
            _require(self.error_code in INVALID_AUDIO_CODES, "INVALID_AUDIO needs its error_code")
        elif self.status is TrackingStatus.PROCESSING_ERROR:
            _require(
                self.error_code in PROCESSING_ERROR_CODES, "PROCESSING_ERROR needs its error_code"
            )
        else:
            _require(self.error_code is None, f"status {self.status} must not carry error_code")
        if self.score is not None:
            _require_finite(self.score, "score")
            if self.score_calibrated:
                _require(0.0 <= self.score <= 1.0, "a calibrated score must be in [0, 1]")
        _require(
            all(isinstance(e, TrackingEvent) for e in self.events),
            "events must be TrackingEvent values",
        )
        _require(
            isinstance(self.event_details, tuple)
            and all(isinstance(d, TrackingEventDetail) for d in self.event_details),
            "event_details must be TrackingEventDetail values",
        )
        detail_events = [d.event for d in self.event_details]
        _require(
            len(detail_events) == len(set(detail_events)),
            "at most one detail per event",
        )
        _require(
            all(e in self.events for e in detail_events),
            "every event detail needs its event in events",
        )
        if self.event_details:
            _require(
                self.status is TrackingStatus.POSITION_AVAILABLE,
                "event details come only with a confirmed position",
            )


def check_decision_against_passage(
    decision: TrackingDecision, passage: AssembledPassage
) -> list[str]:
    """Return violations if positions or word IDs disagree with the frozen passage map."""
    violations: list[str] = []
    pairs: Sequence[tuple[str, int | None, str | None]] = (
        ("position", decision.position, decision.word_id),
        ("last_valid_position", decision.last_valid_position, decision.last_valid_word_id),
    )
    for name, position, word_id in pairs:
        if position is None:
            continue
        expected = passage.position_to_word_id.get(position)
        if expected is None:
            violations.append(f"{name} {position} is outside passage {passage.passage_id}")
        elif expected != word_id:
            violations.append(f"{name} {position} maps to {expected!r}, not {word_id!r}")
    for detail in decision.event_details:
        pairs = list(zip(detail.positions, detail.word_ids, strict=True))
        if detail.from_position is not None:
            pairs.append((detail.from_position, detail.from_word_id or ""))
        for position, word_id in pairs:
            expected = passage.position_to_word_id.get(position)
            if expected is None:
                violations.append(
                    f"{detail.event} position {position} is outside passage {passage.passage_id}"
                )
            elif expected != word_id:
                violations.append(
                    f"{detail.event} position {position} maps to {expected!r}, not {word_id!r}"
                )
    return violations


@runtime_checkable
class TrackingSession(Protocol):
    """Per-session tracker state for one passage."""

    @property
    def last_valid_position(self) -> int | None: ...

    @property
    def current_status(self) -> TrackingStatus:
        """Latest status (``WAITING`` before any chunk, ``PAUSED`` while paused)."""
        ...

    def anchor(self) -> AlignmentAnchor: ...

    def pause(self) -> None:
        """Deliberate user pause: status ``PAUSED``; last valid highlight kept."""
        ...

    def resume(self) -> None:
        """End a deliberate pause: status ``WAITING``; next anchor has ``pause_boundary``."""
        ...

    def update(self, hypotheses: AlignmentHypotheses) -> TrackingDecision:
        """Apply thresholds, margins, ``D-006`` and ``D-027`` to one set of hypotheses."""
        ...

    def record_failure(
        self, sequence_number: int, status: TrackingStatus, error_code: ErrorCode
    ) -> TrackingDecision:
        """Report ``INVALID_AUDIO``/``PROCESSING_ERROR`` for a chunk, keeping last valid."""
        ...


@runtime_checkable
class WordTracker(Protocol):
    """Turns alignment hypotheses into confirmed positions under the uncertainty policy.

    Owns: confidence threshold and margin; ``D-006`` retention; the ``D-027``
    identical-Ayah policy (built from the passage's own canonical text);
    restart/skip handling; ``WAITING``/``OFF_PASSAGE`` decisions; deliberate
    ``PAUSED`` state set only by ``pause()``, never inferred from silence.
    Depends only on ``AlignmentHypotheses`` and the passage, never on a model.
    ``resume_from_position`` restores a saved highlight only; it is not evidence.
    """

    @property
    def component(self) -> ComponentInfo: ...

    def start(
        self, passage: AssembledPassage, *, resume_from_position: int | None = None
    ) -> TrackingSession: ...
