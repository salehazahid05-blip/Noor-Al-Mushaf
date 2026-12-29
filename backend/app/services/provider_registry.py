"""Recognition provider registry (Implementation Phase 1, A6/A7).

Maps a configured ``provider_id`` to a factory. A7 registers the scripted
provider for development and automated tests only; A9 may register a temporary
baseline once its licence is recorded and approved. Selection is explicit:
with no provider configured the backend runs without one (API-02 answers 503).
A configured ID that is not registered, whose kind does not match, or that its
own factory refuses, is a **startup error**. There is no fallback provider. The
real CTC provider (``ctc-baseline``) is active since G10 was approved (D-055).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from backend.app.core.config import ROOT_DIR
from backend.app.core.recognition_config import RecognitionSettings
from backend.app.services.ctc_provider import (
    CTC_PROVIDER_ID,
    CtcModelProvider,
    StreamingSettings,
)
from backend.app.services.quran_content import QuranContentService
from backend.app.services.scripted_provider import (
    SCRIPTED_PROVIDER_ID,
    ScriptedProvider,
    WordIndex,
    load_script,
)
from ml.acoustic.ctc_vocab import (
    AbsentUnitPolicy,
    VocabularyMapping,
    build_vocabulary_mapping,
    jonatasgrosman_vocabulary,
)
from ml.acoustic.model_loader import JONATASGROSMAN_XLSR53_AR_SAFETENSORS as C1
from ml.acoustic.model_loader import TransformersCtcLoader
from ml.acoustic.posterior_aligner import PosteriorAligner
from ml.acoustic.pronunciation_variants import SMALL_LETTER_SOURCES, word_variant_ids
from ml.analysis.omission_check import OmissionCheckConfig
from ml.tracking.contracts import (
    PassageAligner,
    ProviderUnavailableError,
    RecognitionProvider,
)


@dataclass(frozen=True)
class ProviderContext:
    """What a factory may use to build its provider."""

    app_environment: str
    content: QuranContentService
    scripted_script: str


ProviderFactory = Callable[[ProviderContext], RecognitionProvider]


# -- Issue 2 switches for the real CTC path (D-062) ------------------------------------------
# Defaults follow the D-062 validation measurement; each can be overridden per server run.
DEFAULT_SMALL_LETTERS = "share"  # P1 (on, D-062): ۥ ۦ ۧ ۨ get the evidence of و ي ي ن
DEFAULT_PRONUNCIATION_VARIANTS = True  # P2 (on, D-062)
DEFAULT_OMISSION_CHECK = True  # P3 (on, D-062)
OMISSION_MIN_MARGIN_PER_LETTER = 4.0  # P3 threshold, D-062 calibration

_TRUE = frozenset({"1", "true", "on", "yes"})
_FALSE = frozenset({"0", "false", "off", "no"})


@dataclass(frozen=True)
class RecognitionOptions:
    """Which Issue 2 changes the real CTC path uses (``D-062``)."""

    small_letters: str  # "share" (P1) or "floor"
    pronunciation_variants: bool  # P2
    omission_check: bool  # P3


def recognition_options(env: Mapping[str, str] | None = None) -> RecognitionOptions:
    """Read ``CTC_SMALL_LETTERS``, ``CTC_PRONUNCIATION_VARIANTS`` and ``OMISSION_CHECK``."""
    env = os.environ if env is None else env

    def flag(name: str, default: bool) -> bool:
        value = env.get(name)
        if value is None or value.strip() == "":
            return default
        if value.strip().lower() in _TRUE:
            return True
        if value.strip().lower() in _FALSE:
            return False
        raise ProviderConfigurationError(f"{name} must be 1 or 0")

    small = env.get("CTC_SMALL_LETTERS", "").strip().lower() or DEFAULT_SMALL_LETTERS
    if small not in ("share", "floor"):
        raise ProviderConfigurationError("CTC_SMALL_LETTERS must be 'share' or 'floor'")
    return RecognitionOptions(
        small_letters=small,
        pronunciation_variants=flag("CTC_PRONUNCIATION_VARIANTS", DEFAULT_PRONUNCIATION_VARIANTS),
        omission_check=flag("OMISSION_CHECK", DEFAULT_OMISSION_CHECK),
    )


def live_vocabulary_mapping(options: RecognitionOptions) -> VocabularyMapping:
    """The C1 vocabulary mapping for the live path (P1 decides the small letters)."""
    vocabulary = jonatasgrosman_vocabulary()
    if options.small_letters == "share":
        return build_vocabulary_mapping(
            vocabulary,
            absent_policy=AbsentUnitPolicy.SHARE,
            shared_sources=SMALL_LETTER_SOURCES,
        )
    return build_vocabulary_mapping(vocabulary)


def omission_check_config(options: RecognitionOptions) -> OmissionCheckConfig | None:
    """The P3 check settings, or ``None`` when the check is off."""
    if not options.omission_check:
        return None
    return OmissionCheckConfig(min_margin_per_letter=OMISSION_MIN_MARGIN_PER_LETTER)


def _scripted(context: ProviderContext) -> RecognitionProvider:
    words = WordIndex(context.content.segmentations())
    return ScriptedProvider(
        load_script(context.scripted_script), words, app_environment=context.app_environment
    )


class ProviderConfigurationError(RuntimeError):
    """The configured provider cannot be built."""


G10_APPROVAL_REF = "G10:D-055"
"""G10 (live integration of the real CTC model) was approved by the project owner on
2026-12-28 and recorded as D-055. Research inference only, under D-044."""

C1_WEIGHTS_DIR = ROOT_DIR / "weights" / "jonatasgrosman-xlsr53-ar" / C1.revision
"""The verified local C1 checkpoint (G9). Loaded offline only; never downloaded here."""


def ctc_streaming_settings(environ: Mapping[str, str] | None = None) -> StreamingSettings:
    """Live sliding-window settings (D-055). Overridable for measurement, never silently.

    Start after one 250 ms chunk and adapt to measured inference time. Keep 2 s of context. Measured
    live on the 2-core laptop (validation recitation, 0.5 s chunks, real-time pace):
    1.0/1.5 s kept up but confirmed few words; 3.0/2.0 s confirmed most but fell
    behind; 2.0/2.0 and 2.0/3.0 kept up. 2.0/2.5 leaves CPU headroom for the browser.
    Inference time grows only slowly with window length, so context is cheap.
    Neither value changes the aligner, tracker or their thresholds.
    """
    env = os.environ if environ is None else environ
    context = float(env.get("CTC_LEFT_CONTEXT_S", "2.0"))
    return StreamingSettings(
        left_context_s=context,
        lookahead_ms=min(int(env.get("CTC_LOOKAHEAD_MS", "180")), int(1000 * context)),
        max_chunk_s=1.0,
        min_step_s=float(env.get("CTC_MIN_STEP_S", "0.25")),
        # D-058: the step may grow to 5 s when the computer falls behind (browser and
        # model share two CPU cores), instead of the session building a backlog.
        max_step_s=float(env.get("CTC_MAX_STEP_S", "3.5")),
        # Catch-up: skip the model for audio more than 4 s behind live capture until
        # the lag is under 1 s (well inside the client's 10 s backlog limit).
        catch_up_after_s=float(env.get("CTC_CATCH_UP_AFTER_S", "4.0")),
        catch_up_until_s=float(env.get("CTC_CATCH_UP_UNTIL_S", "1.0")),
    )


def _ctc_baseline(context: ProviderContext) -> RecognitionProvider:
    """Build and load the real CTC provider (G10, D-055). Any failure stops startup.

    Loads the D-044 checkpoint C1 from local disk through every register check
    (safetensors only, SHA-256, vocabulary, output shape). No download, no
    fallback to the scripted provider.
    """
    vocabulary = jonatasgrosman_vocabulary()
    mapping = live_vocabulary_mapping(recognition_options())
    provider = CtcModelProvider(
        lambda: TransformersCtcLoader(vocabulary).load(C1, C1_WEIGHTS_DIR),
        mapping,
        ctc_streaming_settings(),
        activation_approval=G10_APPROVAL_REF,
        licence_ref=C1.licence_ref,
        version=f"{C1.model_id}@{C1.revision[:8]}",
    )
    try:
        provider.load()
        provider.warm_up()
    except ProviderUnavailableError as exc:
        raise ProviderConfigurationError(
            f"The real recognition provider {CTC_PROVIDER_ID!r} could not load its model "
            f"({exc.__cause__.__class__.__name__ if exc.__cause__ else 'unknown'}); "
            "the scripted provider was not substituted"
        ) from exc
    return provider


PROVIDER_FACTORIES: dict[str, ProviderFactory] = {
    SCRIPTED_PROVIDER_ID: _scripted,
    CTC_PROVIDER_ID: _ctc_baseline,
}
"""Registered providers: the scripted provider (development and tests only) and the
real CTC provider (G10 approved, D-055)."""


def build_provider(
    settings: RecognitionSettings,
    factories: dict[str, ProviderFactory] | None = None,
    *,
    context: ProviderContext | None = None,
) -> RecognitionProvider | None:
    """Return the configured provider, or ``None`` when none is configured.

    Never substitutes another provider: any failure raises.
    """
    if settings.provider_id is None:
        return None
    registry = PROVIDER_FACTORIES if factories is None else factories
    factory = registry.get(settings.provider_id)
    if factory is None:
        raise ProviderConfigurationError(
            f"Recognition provider {settings.provider_id!r} is not registered"
        )
    if context is None:
        raise ProviderConfigurationError("A provider context is required to build a provider")
    provider = factory(context)
    if provider.info.kind is not settings.provider_kind:
        raise ProviderConfigurationError("Configured provider kind does not match the provider")
    return provider


def select_aligner(
    provider: RecognitionProvider | None, options: RecognitionOptions | None = None
) -> PassageAligner | None:
    """The aligner for a provider's output (wired under G10, D-055).

    ``build_recitation_service`` calls this. Returns the S3 posterior aligner for
    frame posteriors.

    ``None`` keeps the service default (the A4 text-token aligner), which is what
    the scripted provider uses. The posterior aligner uses its own defaults; any
    tuned setting needs its own approval (L3, D-050).
    """
    if provider is None or not provider.info.capabilities.emits_frame_posteriors:
        return None
    options = options or recognition_options()
    aligner = PosteriorAligner(
        word_variants=word_variant_ids if options.pronunciation_variants else None
    )
    if not aligner.accepts(provider.info.capabilities):
        raise ProviderConfigurationError("No aligner accepts this provider's frame posteriors")
    return aligner
