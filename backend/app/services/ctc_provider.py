"""Real CTC recognition provider (G10 approved 2026-12-28, D-055).

Wraps an offline CTC acoustic model (``ml.acoustic.e0_runner.CtcAcousticModel``)
behind the A1 ``RecognitionProvider`` contract so the live application could use
it in place of the scripted TEST MODE provider.

Construction still raises ``ProviderActivationRefusedError`` unless a G10
approval reference is supplied; the registry supplies ``G10:D-055``. Nothing in
this module downloads model weights: the caller passes a loader.

Streaming design (sliding window, new frames only):

* Each stream keeps a bounded int16 buffer: ``left_context_s`` of audio already
  heard plus the new chunk. Audio is held in memory only and is discarded when
  the stream closes (D-042). It is never written or logged.
* Every chunk, the model runs over that window. The provider emits only the
  frames for audio not emitted before, so the S3 aligner receives one
  continuous, non-overlapping posterior stream (``start_ms`` increases by the
  frames already emitted).
* Model failures become ``RecognitionStatus.ERROR`` with
  ``RECOGNITION_FAILED``. A model that is not loaded raises
  ``ProviderUnavailableError`` (API 503). There is no fallback to the scripted
  provider, ever.

The settings have no defaults: the window length affects latency and accuracy
and must be chosen and recorded, not assumed.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import numpy as np

from ml.acoustic.ctc_vocab import VocabularyMapping
from ml.acoustic.e0_runner import CtcAcousticModel
from ml.acoustic.sliding_window import SlidingWindowCtc, WindowInferenceError
from ml.tracking.contracts import (
    AudioChunk,
    ProviderCapabilities,
    ProviderHealth,
    ProviderInfo,
    ProviderKind,
    ProviderUnavailableError,
    RecognitionResult,
    RecognitionStatus,
    RecognitionTimings,
    UnitType,
)
from ml.tracking.vocabulary import ErrorCode

CTC_PROVIDER_ID = "ctc-baseline"
ACTIVATION_GATE = "G10"
SAMPLE_RATE_HZ = 16_000


class ProviderActivationRefusedError(RuntimeError):
    """The real provider was built without the required activation approval."""


@dataclass(frozen=True, slots=True)
class StreamingSettings:
    """Sliding-window settings. No defaults: they must be chosen and recorded."""

    left_context_s: float
    """Audio already heard that is re-run with each new chunk, for acoustic context."""
    max_chunk_s: float
    """Largest single chunk accepted (A6 sends 0.5 s chunks)."""
    min_step_s: float = 0.0
    # D-058: adaptive pacing ceiling (0 = off). The step grows toward it only when the
    # computer cannot keep up, so a slow laptop answers later instead of falling behind.
    max_step_s: float = 0.0
    """CPU limit: run the model only after this much new audio (0: on every chunk)."""
    # Catch-up (0 = off): when the audio reaching the server is more than
    # ``catch_up_after_s`` behind live capture, the model is skipped for that stale
    # audio until the lag is back under ``catch_up_until_s``. Skipped audio leaves a
    # gap (read as a pause); no position is ever confirmed from it.
    catch_up_after_s: float = 0.0
    catch_up_until_s: float = 0.0
    lookahead_ms: int = 0

    def __post_init__(self) -> None:
        for name in (
            "left_context_s",
            "max_chunk_s",
            "min_step_s",
            "max_step_s",
            "catch_up_after_s",
            "catch_up_until_s",
        ):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and math.isfinite(value)):
                raise ValueError(f"{name} must be a finite number")
        if self.left_context_s < 0:
            raise ValueError("left_context_s must not be negative")
        if self.max_chunk_s <= 0:
            raise ValueError("max_chunk_s must be positive")
        if self.min_step_s < 0:
            raise ValueError("min_step_s must not be negative")
        if self.catch_up_after_s < 0 or self.catch_up_until_s < 0:
            raise ValueError("catch-up limits must not be negative")
        if self.catch_up_after_s and self.catch_up_until_s >= self.catch_up_after_s:
            raise ValueError("catch_up_until_s must be below catch_up_after_s")


class _CtcStream:
    def __init__(self, session_id: UUID) -> None:
        self._session_id = session_id
        self.window: SlidingWindowCtc | None = None
        self.closed = False
        # Lag bookkeeping: server arrival time vs. client capture time, compared only
        # as differences from a reference chunk (the clocks are never mixed).
        self._ref: tuple[float, float] | None = None
        self.catching_up = False
        self.skipped_s = 0.0

    def lag_s(self, arrival_s: float, capture_ts_ms: float | None) -> float | None:
        """How far this chunk reached the server behind live capture, in seconds."""
        if capture_ts_ms is None:
            return None
        if self._ref is None:
            self._ref = (arrival_s, capture_ts_ms)
            return 0.0
        lag = (arrival_s - self._ref[0]) - (capture_ts_ms - self._ref[1]) / 1000.0
        if lag < 0:  # this chunk is the least delayed so far: make it the reference
            self._ref = (arrival_s, capture_ts_ms)
            return 0.0
        return lag

    @property
    def session_id(self) -> UUID:
        return self._session_id

    @property
    def buffer(self) -> np.ndarray:
        return self.window.buffer if self.window else np.zeros(0, dtype=np.int16)

    def discard(self) -> None:
        if self.window is not None:
            self.window.discard()
        self.closed = True


def check_activation(approval_ref: str | None) -> str:
    """Return the approval reference, or refuse. Only a G10 approval activates."""
    if approval_ref is None or not approval_ref.strip():
        raise ProviderActivationRefusedError(
            f"The real recognition provider is disabled until {ACTIVATION_GATE} is approved "
            "and recorded; no approval reference was supplied"
        )
    ref = approval_ref.strip()
    if not ref.startswith(f"{ACTIVATION_GATE}:"):
        raise ProviderActivationRefusedError(
            f"The approval reference must name {ACTIVATION_GATE} "
            f"(form '{ACTIVATION_GATE}:<decision id>')"
        )
    return ref


class CtcModelProvider:
    """``RecognitionProvider`` around a CTC model. Emits ``LETTERS_V1`` frame posteriors."""

    def __init__(
        self,
        model_loader: Callable[[], CtcAcousticModel],
        mapping: VocabularyMapping,
        settings: StreamingSettings,
        *,
        activation_approval: str | None,
        licence_ref: str,
        version: str,
    ) -> None:
        self.activation_approval = check_activation(activation_approval)
        if not licence_ref.strip():
            raise ValueError("licence_ref is required for a real provider")
        self._loader = model_loader
        self._mapping = mapping
        self.settings = settings
        self._model: CtcAcousticModel | None = None
        self._load_error: str | None = None
        self._info = ProviderInfo(
            provider_id=CTC_PROVIDER_ID,
            version=version,
            kind=ProviderKind.TEMPORARY_BASELINE,
            capabilities=ProviderCapabilities(
                unit_type=UnitType.CHAR,
                emits_tokens=False,
                emits_token_timing=False,
                emits_confidence=False,
                emits_frame_posteriors=True,
                unit_inventory_id=mapping.inventory.inventory_id,
            ),
            licence_ref=licence_ref,
        )
        self._streams: dict[int, _CtcStream] = {}
        self._lock = threading.Lock()

    # -- RecognitionProvider -----------------------------------------------------------

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def load(self) -> None:
        """Load the model through the supplied loader. Failure is ``ProviderUnavailableError``."""
        try:
            model = self._loader()
        except Exception as exc:  # the loader's own error type is unknown here
            self._load_error = type(exc).__name__
            raise ProviderUnavailableError("the recognition model could not be loaded") from exc
        if model.info.frame_shift_ms <= 0:
            self._load_error = "bad frame shift"
            raise ProviderUnavailableError("the recognition model reported no frame shift")
        self._model = model
        self._load_error = None

    def warm_up(self) -> None:
        """Run the model once on one second of silence, so the first chunk is not slow."""
        if self._model is None:
            raise ProviderUnavailableError("the recognition model is not loaded")
        try:
            self._model.log_probs(np.zeros(SAMPLE_RATE_HZ, dtype=np.float32))
        except Exception as exc:
            raise ProviderUnavailableError("the recognition model failed its warm-up") from exc

    def health(self) -> ProviderHealth:
        if self._model is None:
            return ProviderHealth(
                ready=False,
                error_code=ErrorCode.PROVIDER_UNAVAILABLE,
                message="model not loaded",
            )
        return ProviderHealth(ready=True)

    def open_stream(self, session_id: UUID) -> _CtcStream:
        stream = _CtcStream(session_id)
        with self._lock:
            self._streams[id(stream)] = stream
        return stream

    def close_stream(self, handle: _CtcStream) -> None:
        with self._lock:
            handle.discard()
            self._streams.pop(id(handle), None)

    @property
    def open_stream_count(self) -> int:
        with self._lock:
            return len(self._streams)

    def finish(self, handle: _CtcStream, sequence: int) -> RecognitionResult | None:
        if handle.closed or handle.window is None:
            return None
        started = time.perf_counter()
        step = handle.window.finish()
        return RecognitionResult(
            end_of_segment=True,
            provider_id=self._info.provider_id,
            provider_kind=self._info.kind,
            provider_version=self._info.version,
            sequence_number=sequence,
            status=RecognitionStatus.OK,
            timings=RecognitionTimings(inference_ms=(time.perf_counter() - started) * 1000),
            frame_posteriors=step.posteriors,
            preview_frames=step.preview,
        )

    def process(self, handle: _CtcStream, chunk: AudioChunk) -> RecognitionResult:
        started = time.perf_counter()
        model = self._model
        if model is None:
            raise ProviderUnavailableError("the recognition model is not loaded")
        if handle.closed:
            raise ProviderUnavailableError("stream is closed")

        def result(status: RecognitionStatus, **extra: object) -> RecognitionResult:
            return RecognitionResult(
                provider_id=self._info.provider_id,
                provider_kind=self._info.kind,
                provider_version=self._info.version,
                sequence_number=chunk.sequence_number,
                status=status,
                timings=RecognitionTimings(inference_ms=(time.perf_counter() - started) * 1000),
                **extra,  # type: ignore[arg-type]
            )

        new = np.frombuffer(chunk.samples, dtype="<i2")
        if new.size == 0:
            return result(RecognitionStatus.INVALID_AUDIO, error_code=ErrorCode.EMPTY_AUDIO)
        if new.size > self.settings.max_chunk_s * SAMPLE_RATE_HZ:
            return result(RecognitionStatus.INVALID_AUDIO, error_code=ErrorCode.UNUSABLE_AUDIO)

        if handle.window is None:
            handle.window = SlidingWindowCtc(
                model,
                self._mapping,
                left_context_s=self.settings.left_context_s,
                min_step_s=self.settings.min_step_s,
                lookahead_ms=self.settings.lookahead_ms,
                max_step_s=self.settings.max_step_s,
                # Continue the session timeline (a stream reopened after a timeout
                # starts at this chunk, not at 0).
                origin_samples=max(0, chunk.stream_start_ms) * SAMPLE_RATE_HZ // 1000,
            )
        s = self.settings
        if s.catch_up_after_s > 0:
            lag = handle.lag_s(started, chunk.capture_start_ts)
            if lag is not None:
                if handle.catching_up and lag <= s.catch_up_until_s:
                    handle.catching_up = False
                elif not handle.catching_up and lag > s.catch_up_after_s:
                    handle.catching_up = True
            if handle.catching_up:
                handle.window.skip(new)
                handle.skipped_s += new.size / SAMPLE_RATE_HZ
                return result(RecognitionStatus.OK, frame_posteriors=None)
        try:
            step = handle.window.push(new)
        except WindowInferenceError:  # never log or echo the audio
            return result(RecognitionStatus.ERROR, error_code=ErrorCode.RECOGNITION_FAILED)
        return result(
            RecognitionStatus.OK,
            frame_posteriors=step.posteriors,
            preview_frames=step.preview,
        )
