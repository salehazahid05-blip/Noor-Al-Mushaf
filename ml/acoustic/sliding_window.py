"""Incremental (sliding-window) CTC inference over a stream of audio chunks.

This is **incremental chunk inference**, not true streaming inference: wav2vec 2.0
has no recurrent state to carry between calls, so for every new chunk the model is
run again over a bounded window (``left_context_s`` of audio already heard plus the
new chunk), and only the frames for the new audio are kept. Work per chunk is
bounded by the window length, so it does not grow during a session, unlike
re-running the whole recording. ``min_step_s`` (default 0: run on every chunk) lets a
slow CPU run the model less often, on larger steps, trading update rate for throughput.

The frames handed on are continuous and never overlap: the stream position
advances by ``total_samples // samples_per_frame``. When the model returns fewer
frames than due, the missing ones are skipped (a small time gap), never invented.

Used by the live provider candidate (``backend/app/services/ctc_provider.py``,
disabled until G10) and by the offline latency benchmark. Audio is held in memory
only; nothing is logged or written.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ml.acoustic.ctc_vocab import VocabularyMapping, map_log_probs
from ml.acoustic.e0_runner import CtcAcousticModel
from ml.tracking.contracts import FramePosteriors

SAMPLE_RATE_HZ = 16_000


class WindowInferenceError(RuntimeError):
    """The model failed or returned unusable output for a window."""


@dataclass(frozen=True, slots=True)
class WindowStep:
    posteriors: FramePosteriors | None  # None when no new frame is due yet
    window_samples: int  # length of the audio the model was run on (0 if not run)
    preview: FramePosteriors | None = None  # revisable, never appended to tracker history


class SlidingWindowCtc:
    def __init__(
        self,
        model: CtcAcousticModel,
        mapping: VocabularyMapping,
        *,
        left_context_s: float,
        min_step_s: float = 0.0,
        max_step_s: float = 0.0,
        clock: Callable[[], float] = time.perf_counter,
        origin_samples: int = 0,
        lookahead_ms: int = 0,
    ) -> None:
        if not left_context_s >= 0:
            raise ValueError("left_context_s must be >= 0")
        if not min_step_s >= 0:
            raise ValueError("min_step_s must be >= 0")
        if origin_samples < 0:
            raise ValueError("origin_samples must be >= 0")
        self._model = model
        self._mapping = mapping
        self._context = int(round(left_context_s * SAMPLE_RATE_HZ))
        # CPU limit: run the model only once this much new audio has arrived (0: every push).
        self._min_step = int(round(min_step_s * SAMPLE_RATE_HZ))
        # Adaptive pacing (D-058, live use): if one model run takes most of the step's
        # real-time length, the step grows (up to max_step_s) so processing keeps up with
        # the audio instead of building a backlog; it shrinks back when there is headroom.
        # It changes only how often the model runs, never what is confirmed.
        self._max_step = max(self._min_step, int(round(max_step_s * SAMPLE_RATE_HZ)))
        self._step = self._min_step
        self._clock = clock
        if not 0 <= lookahead_ms <= left_context_s * 1000:
            raise ValueError("lookahead must fit inside the acoustic context")
        self._delay = round(lookahead_ms / model.info.frame_shift_ms)
        self._pending = 0
        self.buffer = np.zeros(0, dtype=np.int16)
        # A window opened mid-session (after a provider timeout) continues the session's
        # timeline from ``origin_samples`` instead of restarting at 0, so its frames
        # never overlap frames the aligner has already seen; the gap reads as a pause.
        self.total_samples = int(origin_samples)
        shift_ms = model.info.frame_shift_ms
        self.emitted_frames = int(self.total_samples // (SAMPLE_RATE_HZ * shift_ms / 1000.0))

    def skip(self, new: np.ndarray) -> None:
        """Advance the timeline over ``new`` without running the model (catch-up).

        No frames are ever emitted for skipped audio: the next emitted frames start
        after it, so the aligner sees a gap (a pause), never invented speech. Only the
        left context is kept, so the next run covers context plus fresh audio.
        """
        self.total_samples += int(new.size)
        keep = self._context
        self.buffer = np.concatenate([self.buffer, new])[-keep:] if keep else new[:0]
        self._pending = 0
        shift_ms = self._model.info.frame_shift_ms
        self.emitted_frames = int(self.total_samples // (SAMPLE_RATE_HZ * shift_ms / 1000.0))

    def push(self, new: np.ndarray, *, final: bool = False) -> WindowStep:
        """Add ``new`` int16 samples; run the model if a new frame is due."""
        self._pending += int(new.size)
        keep = self._context + self._pending
        window = np.concatenate([self.buffer, new])[-keep:] if keep else new[:0]
        self.buffer = window
        self.total_samples += int(new.size)
        if not final and self._pending < self._step:
            return WindowStep(None, 0)  # wait for more audio (bounded: one step)
        shift_ms = self._model.info.frame_shift_ms
        expected_total = int(self.total_samples // (SAMPLE_RATE_HZ * shift_ms / 1000.0))
        # Boundary phonemes are unstable. Show a revisable full-window decode now,
        # but only commit each frame once it has some right-hand acoustic context.
        delay = 0 if final else self._delay
        due = expected_total - delay - self.emitted_frames
        if due <= 0 or (final and window.size < 400):
            return WindowStep(None, 0)
        started = self._clock()
        try:
            samples = window.astype(np.float32) / 32768.0
            if final and self._delay:
                # Right context for the final phoneme, even on an immediate stop.
                # Trim before decoding so padding never becomes evidence or time.
                samples = np.pad(samples, (0, round(self._delay * shift_ms * 16)))
            rows = np.asarray(self._model.log_probs(samples))
            if final and self._delay:
                rows = rows[: int(window.size // (shift_ms * 16))]
        except Exception as exc:  # never echo audio in the error
            raise WindowInferenceError(type(exc).__name__) from None
        self._adapt(self._clock() - started, self._pending)
        if rows.ndim != 2 or rows.shape[0] == 0 or not np.all(np.isfinite(rows)):
            raise WindowInferenceError("unusable model output")
        preview = None
        if self._delay:
            preview, _ = map_log_probs(
                self._mapping,
                rows,
                frame_shift_ms=shift_ms,
                start_ms=max(0, round((expected_total - len(rows)) * shift_ms)),
            )
            if delay:
                rows = rows[:-delay]
        take = min(due, rows.shape[0])
        if not take:
            return WindowStep(None, int(window.size), preview)
        start_ms = int(round((expected_total - delay - take) * shift_ms))
        try:
            posteriors, _ = map_log_probs(
                self._mapping, rows[-take:], frame_shift_ms=shift_ms, start_ms=start_ms
            )
        except Exception as exc:
            raise WindowInferenceError(type(exc).__name__) from None
        self.emitted_frames = expected_total - delay
        self._pending = 0
        return WindowStep(posteriors, int(window.size), preview)

    def finish(self) -> WindowStep:
        """Process the remaining real samples once at a pause or an end boundary."""
        return self.push(np.empty(0, dtype=np.int16), final=True)

    @property
    def step_s(self) -> float:
        """The current step in seconds (equals min_step_s unless adaptive pacing raised it)."""
        return self._step / SAMPLE_RATE_HZ

    def _adapt(self, elapsed_s: float, audio_samples: int) -> None:
        if self._max_step <= self._min_step or audio_samples <= 0:
            return
        audio_s = audio_samples / SAMPLE_RATE_HZ
        if elapsed_s > 0.8 * audio_s:  # too little headroom: run less often
            target = int(round(elapsed_s / 0.6 * SAMPLE_RATE_HZ))
            self._step = min(self._max_step, max(self._step, target))
        elif elapsed_s < 0.5 * audio_s:  # plenty of headroom: back toward the minimum
            self._step = max(self._min_step, int(self._step * 0.8))

    def discard(self) -> None:
        self.buffer = np.zeros(0, dtype=np.int16)
        self._pending = 0
