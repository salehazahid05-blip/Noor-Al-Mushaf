"""REST request/response schemas for API v1 (Implementation Phase 1, A1 contract).

Transport models only; no endpoint is implemented here. Endpoint contracts are
in ``backend/app/api/v1/contract.py`` and ``docs/PHASE1_ARCHITECTURE.md`` §5.

Rules carried by these schemas:
- No schema has a field for audio content. Audio arrives only as the raw
  ``audio/L16`` body of API-03 and is never echoed or stored.
- Passage responses carry canonical display text only; normalised matching
  text (``text_norm``) is never sent to the client.
- ``position`` is set only for ``POSITION_AVAILABLE``; every other status keeps
  ``last_valid_*`` (``D-006``).
- HTTP 200 means the chunk was processed (``PROCESSED_CHUNK_STATUSES``).
  ``INVALID_AUDIO`` and ``PROCESSING_ERROR`` outcomes are HTTP errors whose
  ``ErrorBody.recitation`` carries the application status (``D-033``).
- Every model rejects unknown fields (``extra="forbid"``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml.tracking.vocabulary import (
    INVALID_AUDIO_CODES,
    PROCESSED_CHUNK_STATUSES,
    PROCESSING_ERROR_CODES,
    ErrorCode,
    ProviderKind,
    SessionState,
    TrackingEvent,
    TrackingStatus,
    UncertaintyReason,
)

PASSAGE_ID_PATTERN = r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}-[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$"

PROVIDER_DISCLOSURE_LABELS: dict[ProviderKind, str | None] = {
    ProviderKind.SCRIPTED: "TEST MODE: scripted input, not speech recognition",
    ProviderKind.TEMPORARY_BASELINE: (
        "Temporary recognition baseline: not validated; positions may be wrong"
    ),
    ProviderKind.TRAINED_ACOUSTIC: None,
}
"""Fixed user-facing disclosure per provider kind (plan §3.5)."""


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RecitationErrorContext(ContractModel):
    """Application status of a chunk whose processing failed (API-03 errors only).

    Present only when the chunk's sequence number was accepted (it is then
    consumed). The client keeps ``last_valid_*`` highlighted (``D-006``).
    """

    sequence_number: int = Field(ge=0)
    status: Literal[TrackingStatus.INVALID_AUDIO, TrackingStatus.PROCESSING_ERROR]
    last_valid_position: int | None = Field(ge=0)
    last_valid_word_id: str | None


class ErrorBody(ContractModel):
    """The single error shape for every 4xx/5xx response.

    ``message`` is safe for display and never contains audio or personal data.
    """

    error_code: ErrorCode
    message: str = Field(max_length=300)
    details: dict[str, str | int | None] | None = None
    recitation: RecitationErrorContext | None = None

    @model_validator(mode="after")
    def _status_matches_code(self) -> ErrorBody:
        if self.recitation is None:
            return self
        expected = (
            TrackingStatus.INVALID_AUDIO
            if self.error_code in INVALID_AUDIO_CODES
            else (
                TrackingStatus.PROCESSING_ERROR
                if self.error_code in PROCESSING_ERROR_CODES
                else None
            )
        )
        if expected is None or self.recitation.status is not expected:
            raise ValueError("recitation.status must match the error_code's category")
        return self


# ---------------------------------------------------------------------------
# Quran content (API-10, API-01) — implemented in A2
# ---------------------------------------------------------------------------


class TextSource(ContractModel):
    """Provenance of the canonical text (checksum-verified Tanzil source)."""

    name: Literal["Tanzil Quran Text (Uthmani)"]
    version: Literal["1.1"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class SurahSummary(ContractModel):
    """One Surah. Every Surah can be read (D-056); ``in_mvp_scope`` marks the
    Surahs that live recitation supports (D-003). Names come from verified
    chapter metadata and are null if that file is missing or fails a check."""

    surah_number: int = Field(ge=1, le=114)
    ayah_count: int = Field(ge=1)
    in_mvp_scope: bool
    name_arabic: str | None = None
    name_transliterated: str | None = None
    name_english: str | None = None
    revelation_place: Literal["Meccan", "Medinan"] | None = None


class NameSource(ContractModel):
    """Provenance of the Surah names (D-056)."""

    name: Literal["Tanzil Quran Metadata", "Quran JSON"]
    version: Literal["1.0", "3.1.2"]
    licence: Literal["CC BY 3.0", "CC BY-SA 4.0"]


class SurahListResponse(ContractModel):
    surahs: list[SurahSummary]
    source: TextSource
    name_source: NameSource | None = None


class PassageAyahOut(ContractModel):
    """One Ayah of a passage with its verbatim canonical display text."""

    ayah_id: str = Field(pattern=r"^[0-9]+:[0-9]+$")
    surah_number: int = Field(ge=1, le=114)
    ayah_number: int = Field(ge=1)
    display_text: str = Field(min_length=1)
    first_position: int = Field(ge=0)
    last_position: int = Field(ge=0)


class PassageWordOut(ContractModel):
    """One word occurrence. Offsets index into its Ayah's ``display_text``.

    Offsets are Unicode code-point offsets (Python ``str`` indices). For the
    canonical source every character is in the Basic Multilingual Plane, so
    they equal JavaScript UTF-16 string offsets; A2 tests this invariant.
    """

    passage_word_index: int = Field(ge=0)
    word_id: str = Field(pattern=r"^[0-9]+:[0-9]+:[0-9]+$")
    surah_number: int = Field(ge=1, le=114)
    ayah_number: int = Field(ge=1)
    word_index: int = Field(ge=1)
    display_text: str = Field(min_length=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=1)


class PassageResponse(ContractModel):
    passage_id: str = Field(pattern=PASSAGE_ID_PATTERN)
    start_surah: int = Field(ge=1, le=114)
    start_ayah: int = Field(ge=1)
    end_surah: int = Field(ge=1, le=114)
    end_ayah: int = Field(ge=1)
    total_ayahs: int = Field(ge=1)
    total_words: int = Field(ge=1)
    ayahs: list[PassageAyahOut]
    words: list[PassageWordOut]
    source: TextSource


# ---------------------------------------------------------------------------
# Recitation sessions (API-02 to API-05) — implemented in A6
# ---------------------------------------------------------------------------


class AudioFormatSpec(ContractModel):
    """The only accepted audio format for API-03 bodies (sent as ``Content-Type``)."""

    content_type: Literal["audio/L16;rate=16000;channels=1"] = "audio/L16;rate=16000;channels=1"
    sample_rate_hz: Literal[16000] = 16000
    channels: Literal[1] = 1
    bits_per_sample: Literal[16] = 16
    byte_order: Literal["big-endian"] = "big-endian"


class ProviderDescriptor(ContractModel):
    """What the client may know about the active provider: identity and disclosure only."""

    provider_id: str = Field(min_length=1)
    kind: ProviderKind
    version: str = Field(min_length=1)
    disclosure_label: str | None

    @model_validator(mode="after")
    def _disclosure_matches_kind(self) -> ProviderDescriptor:
        if self.disclosure_label != PROVIDER_DISCLOSURE_LABELS[self.kind]:
            raise ValueError("disclosure_label must be the fixed label for this provider kind")
        return self


class CreateSessionRequest(ContractModel):
    passage_id: str = Field(pattern=PASSAGE_ID_PATTERN)
    resume_from_position: int | None = Field(default=None, ge=0)


class SessionResponse(ContractModel):
    """API-02 (201) and API-04 (200)."""

    session_id: UUID
    passage_id: str = Field(pattern=PASSAGE_ID_PATTERN)
    state: SessionState
    provider: ProviderDescriptor
    audio_format: AudioFormatSpec
    latest_status: TrackingStatus
    last_valid_position: int | None = Field(ge=0)
    last_valid_word_id: str | None
    last_sequence_number: int | None = Field(ge=0)
    tail_text: str | None = Field(default=None, exclude_if=lambda v: v is None)


class ServerTimings(ContractModel):
    """Server-clock durations for one chunk (``D-026`` breakdown).

    All measured on the server's monotonic clock from receipt ``t_r``:
    ``inference_ms = t_m - t_r`` (includes queueing and feature extraction),
    ``alignment_ms = t_al - t_m``, ``server_total_ms = t_s - t_r`` (``t_s``
    taken when the response body is finalised). Client-clock values are never
    mixed with these.
    """

    inference_ms: float = Field(ge=0)
    alignment_ms: float = Field(ge=0)
    server_total_ms: float = Field(ge=0)


class TrackingEventDetail(ContractModel):
    """Which passage words an event concerns (F-04; mirrors ``ml.tracking.contracts``).

    ``positions``/``word_ids``: the passage words concerned; their canonical text is
    the correct reading. For ``RESTART``, ``from_*`` is the position before going
    back. Position events only: never a pronunciation or Tajweed judgement (D-007).
    """

    event: Literal[TrackingEvent.SKIP_DETECTED, TrackingEvent.LOW_MATCH_WORD, TrackingEvent.RESTART]
    positions: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)
    word_ids: list[str] = Field(min_length=1)
    from_position: int | None = Field(default=None, ge=0)
    from_word_id: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> TrackingEventDetail:
        if len(self.word_ids) != len(self.positions):
            raise ValueError("word_ids must match positions one to one")
        if (self.from_position is None) != (self.from_word_id is None):
            raise ValueError("from_position and from_word_id must be set together")
        if (self.event is TrackingEvent.RESTART) != (self.from_position is not None):
            raise ValueError("from_position is required for RESTART and only for RESTART")
        return self


class TrackingUpdate(ContractModel):
    """API-03 success body (HTTP 200): one tracking decision for a processed chunk."""

    session_id: UUID
    sequence_number: int = Field(ge=0)
    status: TrackingStatus
    position: int | None = Field(ge=0)
    word_id: str | None
    last_valid_position: int | None = Field(ge=0)
    last_valid_word_id: str | None
    score: float | None
    score_calibrated: bool
    uncertainty_reason: UncertaintyReason | None
    error_code: ErrorCode | None
    message: str | None = Field(default=None, max_length=300)
    events: list[TrackingEvent]
    event_details: list[TrackingEventDetail] = Field(default_factory=list)
    interim_text: str | None = Field(default=None, max_length=200)
    heard_letters: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Raw letters the model heard in this chunk's new frames (greedy CTC; "
            "D-060). Not a confirmed reading and not used for tracking. Null when the "
            "provider gives no frame probabilities or the model did not run."
        ),
    )
    provider_id: str = Field(min_length=1)
    provider_kind: ProviderKind
    stream_start_ms: int = Field(ge=0)
    capture_start_ts: float | None
    timings: ServerTimings

    @model_validator(mode="after")
    def _position_only_when_available(self) -> TrackingUpdate:
        if self.status not in PROCESSED_CHUNK_STATUSES:
            raise ValueError(f"{self.status} is never reported with HTTP 200 (D-033)")
        if self.error_code is not None:
            raise ValueError("a processed chunk carries no error_code")
        if self.status is TrackingStatus.POSITION_AVAILABLE:
            if self.position is None or self.word_id is None:
                raise ValueError("POSITION_AVAILABLE requires position and word_id")
        elif self.position is not None or self.word_id is not None:
            raise ValueError("only POSITION_AVAILABLE may carry a position (D-006)")
        for detail in self.event_details:
            if detail.event not in self.events:
                raise ValueError("every event detail needs its event in events")
        if self.event_details and self.status is not TrackingStatus.POSITION_AVAILABLE:
            raise ValueError("event details come only with a confirmed position")
        return self


class EndSessionResponse(ContractModel):
    """API-05: the session is ended and all audio state is discarded."""

    session_id: UUID
    state: Literal[SessionState.ENDED]
    last_valid_position: int | None = Field(ge=0)
    last_valid_word_id: str | None
    audio_state_discarded: Literal[True]
    tail_text: str | None = Field(default=None, exclude_if=lambda v: v is None)


class TajweedResultOut(ContractModel):
    """One prototype Tajweed result. ``validated`` is always false (no reviewer validation)."""

    word_id: str
    rule: Literal["MADD_MUTTASIL", "MADD_MUNFASIL", "MADD_LAZIM", "GHUNNAH", "QALQALAH"]
    rule_name: str
    outcome: Literal["POSSIBLE_ISSUE", "NO_ISSUE_DETECTED", "UNCERTAIN", "NOT_ASSESSED"]
    measured_counts: float | None
    required_counts: float | None
    evidence: str
    guidance: str
    validated: Literal[False]


class TajweedReport(ContractModel):
    """API-19: Tajweed prototype results for a session, or why there are none."""

    session_id: UUID
    available: bool
    reason: str | None
    results: list[TajweedResultOut]
    rules_assessed: list[str]
    rules_not_assessed: dict[str, str]


# ---------------------------------------------------------------------------
# Reading progress (API-06, API-07) — DRAFT shapes; storage policy decided in A11
# ---------------------------------------------------------------------------


class SaveProgressRequest(ContractModel):
    """API-06 (A11, D-039). ``last_valid_position`` must equal the session's own
    server-confirmed position; the word ID is taken from the server, never the client."""

    passage_id: str = Field(pattern=PASSAGE_ID_PATTERN)
    last_valid_position: int = Field(ge=0)


class ReadingProgressItem(ContractModel):
    """One saved "where you stopped" position (A11, D-038). Not a score or achievement."""

    passage_id: str = Field(pattern=PASSAGE_ID_PATTERN)
    last_valid_position: int = Field(ge=0)
    last_valid_word_id: str
    saved_at: datetime


class ReadingProgressResponse(ContractModel):
    """API-07 (A11). ``progress_enabled`` is the client's on/off switch (D-038 rule 9)."""

    progress_enabled: bool
    items: list[ReadingProgressItem]


# ---------------------------------------------------------------------------
# A11 (D-038, D-039): opt-in client, preferences, deletion
# ---------------------------------------------------------------------------

TextSize = Literal["small", "medium", "large", "x-large"]
Contrast = Literal["standard", "high"]
ANONYMOUS_TOKEN_PATTERN = r"^[A-Za-z0-9_-]{43}$"


class OptInResponse(ContractModel):
    """API-15. The bearer token is returned once and never again (the server keeps a hash)."""

    token: str = Field(pattern=ANONYMOUS_TOKEN_PATTERN)
    progress_enabled: bool
    retention_days: int = Field(gt=0)


class ClientStateResponse(ContractModel):
    """API-16 / API-17."""

    progress_enabled: bool
    retention_days: int = Field(gt=0)
    last_activity_at: datetime


class ProgressSettingRequest(ContractModel):
    """API-17: turn saving on or off; existing data is kept."""

    progress_enabled: bool


class PreferencesBody(ContractModel):
    """API-13 request: display settings only (D-038 rule 4)."""

    text_size: TextSize
    contrast: Contrast


class PreferencesResponse(ContractModel):
    """API-09 / API-13. ``stored`` is False while only the defaults apply."""

    text_size: TextSize
    contrast: Contrast
    stored: bool


class DeleteProgressResponse(ContractModel):
    """API-14: saved positions removed; preferences and the token stay."""

    deleted_count: int = Field(ge=0)


class DeleteClientResponse(ContractModel):
    """API-18: progress, preferences and the token hash deleted in one transaction."""

    deleted: Literal[True]
