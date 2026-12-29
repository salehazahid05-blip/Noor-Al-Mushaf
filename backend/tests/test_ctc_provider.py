"""Tests for the real CTC provider (G10 approved, D-055).

A fake model stands in for the network: nothing here loads weights or audio.
These tests check software behaviour only, never recognition quality.
"""

from __future__ import annotations

import logging
from uuid import uuid4

import numpy as np
import pytest

from backend.app.api.v1.recitation import build_recitation_service
from backend.app.core.config import get_settings
from backend.app.core.recitation_config import PROVIDER_ENV, load_recitation_config
from backend.app.core.recognition_config import RecognitionSettings
from backend.app.services import provider_registry as registry
from backend.app.services.ctc_provider import (
    CTC_PROVIDER_ID,
    CtcModelProvider,
    ProviderActivationRefusedError,
    StreamingSettings,
    check_activation,
)
from backend.app.services.provider_registry import (
    ProviderConfigurationError,
    ProviderContext,
    build_provider,
    select_aligner,
)
from backend.app.services.quran_content import get_quran_content_service
from ml.acoustic.ctc_vocab import build_vocabulary_mapping, jonatasgrosman_vocabulary
from ml.acoustic.e0_runner import ModelInfo
from ml.acoustic.posterior_aligner import PosteriorAligner
from ml.tests.tracking_script import passage
from ml.tracking.contracts import (
    AlignmentAnchor,
    AudioChunk,
    ProviderUnavailableError,
    check_result_conforms,
)
from ml.tracking.vocabulary import ErrorCode, ProviderKind, RecognitionStatus

TEST_APPROVAL = "G10:TEST-FIXTURE-ONLY"  # a fixture string, not a recorded approval
VOCAB = jonatasgrosman_vocabulary()
MAPPING = build_vocabulary_mapping(VOCAB)
SETTINGS = StreamingSettings(left_context_s=1.0, max_chunk_s=1.0)


class FakeModel:
    """Returns uniform log-probabilities, one frame per 20 ms of input."""

    def __init__(self, *, fail: bool = False, nan: bool = False, short_by: int = 0) -> None:
        self.fail, self.nan, self.short_by = fail, nan, short_by
        self.window_lengths: list[int] = []
        self.info = ModelInfo(
            model_id="fake",
            revision="0",
            licence_ref="TEST",
            provider_kind=ProviderKind.TEMPORARY_BASELINE,
            frame_shift_ms=20.0,
        )

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        self.window_lengths.append(int(samples.size))
        if self.fail:
            raise RuntimeError("model exploded")
        frames = max(1, samples.size // 320 - self.short_by)
        rows = np.full((frames, len(VOCAB.tokens)), -np.log(len(VOCAB.tokens)))
        if self.nan:
            rows[0, 0] = np.nan
        return rows


def make(model: FakeModel | None = None, approval: str | None = TEST_APPROVAL) -> CtcModelProvider:
    fake = model or FakeModel()
    return CtcModelProvider(
        lambda: fake,
        MAPPING,
        SETTINGS,
        activation_approval=approval,
        licence_ref="D-044",
        version="candidate",
    )


def chunk(seq: int, samples: int = 8000, value: int = 1000) -> AudioChunk:
    data = np.full(samples, value, dtype="<i2").tobytes()
    return AudioChunk(
        session_id=uuid4(), sequence_number=seq, stream_start_ms=seq * 500, samples=data
    )


# -- activation gate ---------------------------------------------------------------------


@pytest.mark.parametrize("approval", [None, "", "  ", "approved", "G9:D-048", "G10"])
def test_provider_refuses_without_a_g10_reference(approval: str | None) -> None:
    with pytest.raises(ProviderActivationRefusedError):
        make(approval=approval)


def test_activation_reference_form() -> None:
    assert check_activation(" G10:D-999 ") == "G10:D-999"


@pytest.fixture
def no_weights(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Point the registry at an empty folder: the real checkpoint is never loaded in tests."""
    monkeypatch.setattr(registry, "C1_WEIGHTS_DIR", tmp_path)
    return tmp_path


def _ctc_context() -> ProviderContext:
    return ProviderContext(
        app_environment="development",
        content=get_quran_content_service(),
        scripted_script="fatiha_in_order",
    )


CTC_SETTINGS = RecognitionSettings(
    provider_id=CTC_PROVIDER_ID, provider_kind=ProviderKind.TEMPORARY_BASELINE, timeout_ms=2000
)


def test_registry_stops_startup_when_the_model_cannot_load_and_never_falls_back(no_weights) -> None:
    with pytest.raises(ProviderConfigurationError, match="could not load its model") as caught:
        build_provider(CTC_SETTINGS, context=_ctc_context())
    assert "scripted provider was not substituted" in str(caught.value)


class _StandInLoader:
    """Replaces TransformersCtcLoader: returns the fake model, loads no weights."""

    def __init__(self, vocabulary) -> None:
        assert vocabulary.vocabulary_id == VOCAB.vocabulary_id

    def load(self, source, local_dir):
        assert source.approval_ref == "D-044"  # the approved C1 register entry
        return FakeModel()


def test_registry_builds_the_real_provider_under_g10(no_weights, monkeypatch) -> None:
    monkeypatch.setattr(registry, "TransformersCtcLoader", _StandInLoader)
    provider = build_provider(CTC_SETTINGS, context=_ctc_context())
    assert isinstance(provider, CtcModelProvider)
    assert provider.activation_approval == "G10:D-055"
    assert provider.health().ready
    assert provider.info.kind is ProviderKind.TEMPORARY_BASELINE
    assert provider.info.capabilities.emits_frame_posteriors
    assert provider.settings == StreamingSettings(
        left_context_s=2.0,
        max_chunk_s=1.0,
        min_step_s=0.25,
        lookahead_ms=180,
        max_step_s=3.5,
        catch_up_after_s=4.0,
        catch_up_until_s=1.0,
    )


def test_streaming_settings_can_be_overridden_for_measurement() -> None:
    s = registry.ctc_streaming_settings({"CTC_LEFT_CONTEXT_S": "2", "CTC_MIN_STEP_S": "1"})
    assert (s.left_context_s, s.min_step_s, s.max_chunk_s) == (2.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        registry.ctc_streaming_settings({"CTC_MIN_STEP_S": "-1"})


@pytest.mark.parametrize("environment", ["development", "production"])
def test_service_uses_the_posterior_aligner_and_a_longer_timeout(
    environment, no_weights, monkeypatch
) -> None:
    monkeypatch.setattr(registry, "TransformersCtcLoader", _StandInLoader)
    settings = {**get_settings(), "app": {**get_settings()["app"], "environment": environment}}
    service = build_recitation_service(settings, environ={PROVIDER_ENV: "ctc-baseline"})
    try:
        assert isinstance(service.aligner, PosteriorAligner)
        assert service.timeout_s == 8.0
        assert service.tajweed_settings is None  # G10 is not Tajweed approval (D-007)
    finally:
        service.shutdown()


def test_selecting_the_real_provider_without_its_model_stops_startup(no_weights) -> None:
    with pytest.raises(ProviderConfigurationError, match="was not substituted"):
        build_recitation_service(get_settings(), environ={PROVIDER_ENV: "ctc-baseline"})


def test_default_configuration_still_selects_no_provider() -> None:
    config = load_recitation_config(get_settings(), environ={})
    assert config.recognition.provider_id is None


# -- loading and health -------------------------------------------------------------------


def test_health_is_not_ready_until_loaded() -> None:
    provider = make()
    assert provider.health().ready is False
    assert provider.health().error_code is ErrorCode.PROVIDER_UNAVAILABLE
    provider.load()
    assert provider.health().ready is True


def test_loader_failure_is_provider_unavailable() -> None:
    def broken():
        raise OSError("weights missing")

    provider = CtcModelProvider(
        broken,
        MAPPING,
        SETTINGS,
        activation_approval=TEST_APPROVAL,
        licence_ref="D-044",
        version="x",
    )
    with pytest.raises(ProviderUnavailableError):
        provider.load()
    assert provider.health().ready is False


def test_process_before_load_is_provider_unavailable() -> None:
    provider = make()
    stream = provider.open_stream(uuid4())
    with pytest.raises(ProviderUnavailableError):
        provider.process(stream, chunk(0))


def test_settings_have_no_silent_defaults() -> None:
    with pytest.raises(TypeError):
        StreamingSettings()  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        StreamingSettings(left_context_s=-1, max_chunk_s=1)
    with pytest.raises(ValueError):
        StreamingSettings(left_context_s=1, max_chunk_s=0)


def test_info_is_an_honest_temporary_baseline() -> None:
    info = make().info
    assert info.kind is ProviderKind.TEMPORARY_BASELINE
    assert info.licence_ref == "D-044"
    assert info.capabilities.emits_frame_posteriors is True
    assert info.capabilities.emits_tokens is False


# -- streaming ------------------------------------------------------------------------------


def test_frames_are_new_only_and_continuous() -> None:
    provider = make()
    provider.load()
    stream = provider.open_stream(uuid4())
    starts, counts = [], []
    for seq in range(4):
        res = provider.process(stream, chunk(seq))
        assert res.status is RecognitionStatus.OK
        assert check_result_conforms(res, provider.info) == []
        assert res.frame_posteriors is not None
        starts.append(res.frame_posteriors.start_ms)
        counts.append(res.frame_posteriors.num_frames)
    assert counts == [25, 25, 25, 25]
    assert starts == [0, 500, 1000, 1500]


def test_window_is_bounded_by_left_context() -> None:
    model = FakeModel()
    provider = make(model)
    provider.load()
    stream = provider.open_stream(uuid4())
    for seq in range(6):
        provider.process(stream, chunk(seq))
    assert max(model.window_lengths) <= 16000 + 8000
    assert model.window_lengths[0] == 8000


def test_short_model_output_leaves_a_gap_and_never_overlaps() -> None:
    provider = make(FakeModel(short_by=5))
    provider.load()
    stream = provider.open_stream(uuid4())
    first = provider.process(stream, chunk(0)).frame_posteriors
    second = provider.process(stream, chunk(1)).frame_posteriors
    assert first is not None and second is not None
    assert first.start_ms + first.num_frames * 20 <= second.start_ms


def test_posterior_aligner_accepts_the_stream_across_chunks() -> None:
    provider = make()
    provider.load()
    aligner = select_aligner(provider)
    assert isinstance(aligner, PosteriorAligner)
    session = aligner.start(passage(1, 1, 1, 7))
    stream = provider.open_stream(uuid4())
    anchor = AlignmentAnchor(last_valid_position=None, recitation_started=False)
    for seq in range(4):
        session.update(provider.process(stream, chunk(seq)), anchor)  # no ContractViolation


# -- failures --------------------------------------------------------------------------------


def test_model_exception_is_recognition_failed_not_a_crash() -> None:
    provider = make(FakeModel(fail=True))
    provider.load()
    res = provider.process(provider.open_stream(uuid4()), chunk(0))
    assert res.status is RecognitionStatus.ERROR
    assert res.error_code is ErrorCode.RECOGNITION_FAILED
    assert res.frame_posteriors is None


def test_non_finite_model_output_is_recognition_failed() -> None:
    provider = make(FakeModel(nan=True))
    provider.load()
    res = provider.process(provider.open_stream(uuid4()), chunk(0))
    assert res.status is RecognitionStatus.ERROR
    assert res.error_code is ErrorCode.RECOGNITION_FAILED


def test_oversized_chunk_is_invalid_audio() -> None:
    """Empty chunks never get this far: ``AudioChunk`` itself refuses them."""
    provider = make()
    provider.load()
    stream = provider.open_stream(uuid4())
    big = provider.process(stream, chunk(1, samples=32000))
    assert big.status is RecognitionStatus.INVALID_AUDIO
    assert big.error_code is ErrorCode.UNUSABLE_AUDIO


def test_close_discards_audio_and_refuses_more() -> None:
    provider = make()
    provider.load()
    stream = provider.open_stream(uuid4())
    provider.process(stream, chunk(0))
    assert provider.open_stream_count == 1
    provider.close_stream(stream)
    assert stream.buffer.size == 0
    assert provider.open_stream_count == 0
    with pytest.raises(ProviderUnavailableError):
        provider.process(stream, chunk(1))


def test_nothing_is_logged_while_processing(caplog: pytest.LogCaptureFixture) -> None:
    provider = make(FakeModel(fail=True))
    provider.load()
    with caplog.at_level(logging.DEBUG):
        provider.process(provider.open_stream(uuid4()), chunk(0, value=1234))
    assert caplog.records == []


def test_scripted_provider_keeps_the_text_aligner() -> None:
    assert select_aligner(None) is None


# -- CPU limit: larger inference steps (min_step_s) --------------------------------------------


def _stepped(model: FakeModel, step: float) -> CtcModelProvider:
    return CtcModelProvider(
        lambda: model,
        MAPPING,
        StreamingSettings(left_context_s=1.0, max_chunk_s=1.0, min_step_s=step),
        activation_approval=TEST_APPROVAL,
        licence_ref="D-044",
        version="candidate",
    )


def test_min_step_runs_the_model_every_second_chunk_without_losing_frames() -> None:
    model = FakeModel()
    provider = _stepped(model, 1.0)
    provider.load()
    stream = provider.open_stream(uuid4())
    out = [provider.process(stream, chunk(seq)) for seq in range(4)]
    assert [r.status for r in out] == [RecognitionStatus.OK] * 4
    assert [r.frame_posteriors is None for r in out] == [True, False, True, False]
    assert [r.frame_posteriors.start_ms for r in out if r.frame_posteriors] == [0, 1000]
    assert [r.frame_posteriors.num_frames for r in out if r.frame_posteriors] == [50, 50]
    assert len(model.window_lengths) == 2  # half the model calls
    assert max(model.window_lengths) <= 16000 + 16000  # context + one step


def test_min_step_zero_is_the_original_behaviour() -> None:
    model = FakeModel()
    provider = _stepped(model, 0.0)
    provider.load()
    stream = provider.open_stream(uuid4())
    out = [provider.process(stream, chunk(seq)) for seq in range(3)]
    assert [r.frame_posteriors.num_frames for r in out] == [25, 25, 25]
    assert len(model.window_lengths) == 3


def test_min_step_must_not_be_negative() -> None:
    with pytest.raises(ValueError, match="min_step_s"):
        StreamingSettings(left_context_s=1.0, max_chunk_s=1.0, min_step_s=-0.5)


# -- D-058: adaptive pacing ------------------------------------------------------------


class _Clock:
    """A fake clock: each model run 'takes' `cost` seconds."""

    def __init__(self, cost: float) -> None:
        self.t, self.cost, self.calls = 0.0, cost, 0

    def __call__(self) -> float:
        self.calls += 1
        if self.calls % 2 == 0:  # the second reading of each run
            self.t += self.cost
        return self.t


def _window(cost: float, max_step_s: float) -> tuple[object, FakeModel]:
    from ml.acoustic.sliding_window import SlidingWindowCtc

    model = FakeModel()
    window = SlidingWindowCtc(
        model,
        build_vocabulary_mapping(VOCAB),
        left_context_s=2.0,
        min_step_s=2.5,
        max_step_s=max_step_s,
        clock=_Clock(cost),
    )
    return window, model


def _feed(window: object, seconds: float) -> int:
    chunk = np.zeros(8000, dtype=np.int16)
    frames = 0
    for _ in range(int(seconds / 0.5)):
        step = window.push(chunk)  # type: ignore[attr-defined]
        if step.posteriors is not None:
            frames += step.posteriors.num_frames
    return frames


def test_a_slow_computer_runs_the_model_less_often_d058() -> None:
    window, model = _window(cost=2.4, max_step_s=5.0)  # 2.4 s per run for 2.5 s of audio
    frames = _feed(window, 30.0)
    assert window.step_s > 2.5  # the step grew so processing keeps up
    assert window.step_s <= 5.0
    assert len(model.window_lengths) < 12  # fewer runs than one per 2.5 s
    assert frames > 0


def test_a_fast_computer_keeps_the_minimum_step_d058() -> None:
    window, model = _window(cost=0.5, max_step_s=5.0)
    _feed(window, 30.0)
    assert window.step_s == 2.5
    assert len(model.window_lengths) == 12


def test_pacing_is_off_without_a_ceiling() -> None:
    window, model = _window(cost=10.0, max_step_s=0.0)
    _feed(window, 10.0)
    assert window.step_s == 2.5
    assert len(model.window_lengths) == 4


def test_no_frame_is_lost_or_repeated_when_the_step_changes_d058() -> None:
    slow, _ = _window(cost=2.4, max_step_s=5.0)
    fast, _ = _window(cost=0.1, max_step_s=5.0)
    # Same audio, different pacing: the same total number of frames comes out.
    total_slow = _feed(slow, 30.0) + _feed(slow, 5.0)
    total_fast = _feed(fast, 30.0) + _feed(fast, 5.0)
    assert abs(total_slow - total_fast) <= 250  # only the last unfinished step may differ


# -- stream reopened after a provider timeout ----------------------------------------------


def test_a_stream_reopened_mid_session_continues_the_timeline() -> None:
    """Regression (live run 2026-12-28): after a provider timeout the session opens a
    fresh stream; it restarted at 0 ms and the aligner refused its 'overlapping' frames
    (500 ALIGNMENT_FAILED). The new stream now starts at the chunk's position."""
    provider = make()
    provider.load()
    aligner = select_aligner(provider)
    session = aligner.start(passage(1, 1, 1, 7))
    anchor = AlignmentAnchor(last_valid_position=None, recitation_started=False)
    first = provider.open_stream(uuid4())
    for seq in range(4):
        session.update(provider.process(first, chunk(seq)), anchor)
    provider.close_stream(first)  # abandoned after a timeout on chunk 4
    second = provider.open_stream(uuid4())
    result = provider.process(second, chunk(5))
    assert result.frame_posteriors is not None
    assert result.frame_posteriors.start_ms >= 2500  # chunk 5 starts at 2500 ms, not 0
    session.update(result, anchor)  # no ContractViolation
    session.update(provider.process(second, chunk(6)), anchor)


def test_window_origin_must_not_be_negative() -> None:
    from ml.acoustic.sliding_window import SlidingWindowCtc

    with pytest.raises(ValueError, match="origin_samples"):
        SlidingWindowCtc(FakeModel(), MAPPING, left_context_s=1.0, origin_samples=-1)


# -- catch-up when the computer falls behind live audio ------------------------------------

CATCH_UP = StreamingSettings(
    left_context_s=1.0, max_chunk_s=1.0, catch_up_after_s=4.0, catch_up_until_s=1.0
)


def _catch_up_provider() -> CtcModelProvider:
    provider = CtcModelProvider(
        lambda: FakeModel(),
        MAPPING,
        CATCH_UP,
        activation_approval=TEST_APPROVAL,
        licence_ref="D-044",
        version="candidate",
    )
    provider.load()
    return provider


def _timed_chunk(seq: int, capture_ms: float) -> AudioChunk:
    data = np.full(8000, 1000, dtype="<i2").tobytes()
    return AudioChunk(
        session_id=uuid4(),
        sequence_number=seq,
        stream_start_ms=seq * 500,
        samples=data,
        capture_start_ts=capture_ms,
    )


def test_lag_compares_differences_only_never_the_two_clocks() -> None:
    stream = _catch_up_provider().open_stream(uuid4())
    assert stream.lag_s(1000.0, 5_000_000.0) == 0.0  # reference (clocks differ wildly)
    assert stream.lag_s(1000.5, 5_000_500.0) == pytest.approx(0.0)  # on time
    assert stream.lag_s(1006.0, 5_001_000.0) == pytest.approx(5.0)  # 5 s behind
    assert stream.lag_s(1000.9, 5_001_500.0) == 0.0  # less delayed: new reference
    assert stream.lag_s(1001.0, 5_001_500.0) == pytest.approx(0.1)
    assert stream.lag_s(1.0, None) is None  # no capture time: no catch-up


def test_far_behind_audio_is_skipped_until_the_lag_recovers(monkeypatch) -> None:
    """Hysteresis: skip above 4 s behind, run the model again below 1 s."""
    import backend.app.services.ctc_provider as module

    provider = _catch_up_provider()
    stream = provider.open_stream(uuid4())
    now = {"t": 0.0}
    monkeypatch.setattr(module.time, "perf_counter", lambda: now["t"])
    # Capture every 0.5 s; arrivals on time, then 5+ s behind, then caught up again.
    arrivals = [0.0, 0.5, 6.0, 6.1, 6.2, 6.3, 3.4, 3.9]
    seen = []
    for seq, arrival in enumerate(arrivals):
        now["t"] = arrival
        r = provider.process(stream, _timed_chunk(seq, seq * 500.0))
        seen.append((stream.catching_up, r.frame_posteriors is not None))
    assert seen[:2] == [(False, True), (False, True)]
    assert all(skipping and not frames for skipping, frames in seen[2:6])  # 4 chunks skipped
    assert seen[6][0] is False and seen[7] == (False, True)  # lag 0.4 s: model runs again
    assert stream.skipped_s == pytest.approx(2.0)


def test_skipped_audio_leaves_a_gap_and_confirms_nothing_from_it() -> None:
    from ml.acoustic.sliding_window import SlidingWindowCtc

    window = SlidingWindowCtc(FakeModel(), MAPPING, left_context_s=1.0)
    first = window.push(np.full(8000, 1000, dtype=np.int16)).posteriors
    assert first is not None and first.start_ms == 0
    window.skip(np.full(16000, 1000, dtype=np.int16))  # 1 s skipped
    after = window.push(np.full(8000, 1000, dtype=np.int16)).posteriors
    assert after is not None
    assert after.start_ms >= 1500  # frames resume after the skipped second, no overlap
    assert window.buffer.size <= 16000 + 8000  # context + the new chunk only


def test_aligner_accepts_the_stream_across_a_skip() -> None:
    provider = _catch_up_provider()
    aligner = select_aligner(provider)
    session = aligner.start(passage(1, 1, 1, 7))
    anchor = AlignmentAnchor(last_valid_position=None, recitation_started=False)
    stream = provider.open_stream(uuid4())
    session.update(provider.process(stream, chunk(0)), anchor)
    stream.window.skip(np.full(16000, 1000, dtype=np.int16))
    session.update(provider.process(stream, chunk(3)), anchor)  # no ContractViolation


def test_catch_up_limits_are_validated() -> None:
    with pytest.raises(ValueError, match="below"):
        StreamingSettings(
            left_context_s=1.0, max_chunk_s=1.0, catch_up_after_s=2.0, catch_up_until_s=3.0
        )
    with pytest.raises(ValueError, match="negative"):
        StreamingSettings(left_context_s=1.0, max_chunk_s=1.0, catch_up_after_s=-1.0)
