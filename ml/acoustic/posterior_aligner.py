"""Frame-posterior passage aligner (Implementation Phase 2, task S3).

Implements the existing ``PassageAligner`` / ``AlignmentSession`` contracts
(``ml/tracking/contracts.py``, ``D-033``) for providers that emit CTC frame
log-probabilities (``RecognitionResult.frame_posteriors``) over an S1 letter
inventory. It is the ``PosteriorAligner`` named in those contracts and follows
``docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`` §4.3-§4.4.

**It does not decide anything about the highlight.** It returns ranked
``AlignmentHypotheses``, the same contract the A4 text aligner returns, and the
unchanged A4 ``PassageWordTracker`` applies the confidence (τ), margin (μ),
skip, jump and ``D-027`` rules, ``D-006`` keep-last-valid and the
``UNCERTAIN`` / ``OFF_PASSAGE`` statuses. The A4 text aligner is not modified,
and this aligner is not wired into the live session service.

Search (one incremental Viterbi pass per new frame, over the **whole** passage,
so ``AlignmentAnchor.last_valid_position`` never changes a score and no copy of
a repeated Ayah is pruned, ``D-027``):

- every word ``i`` with letter units ``u_1..u_k`` (S1 tokeniser on its frozen
  display text) gets the CTC states ``b0 u1 b1 .. uk bk |`` (blanks, letters, an
  optional separator); stay, advance and skip-a-blank arcs as in standard CTC;
- word-level arcs from the end of word ``i`` into the start of word ``j``:
  continue (``j = i + 1``), skip ``1..max_skip_words`` words, restart back up to
  ``max_back_words`` words (including the same word) or up to
  ``max_restart_words`` words onto an Ayah start; each has a log penalty;
- a **filler** state for speech not in the passage (and leading silence):
  entered from the start or any word end, left by a fresh entry into any word.

Mapping back to words (design §4.4 step 4): the best path ending in each state
is traced back over the frames kept (``max_window_frames``). Consecutive frames
in one word form a *visit*. A visit is **complete** when the path passed the
word's last letter and then either moved on to later speech or stayed quiet for
at least ``pause_ms``, or a pause boundary followed. L1 (``D-054``, off unless
``provisional_complete_logprob`` is set): it is also complete as soon as its last
letter reaches that log-probability on some frame. Pause and ``D-027`` evidence
rules are unchanged. Its **credit** is
``clip(1 + mean_gap / credit_gap_scale, -1, 1)``, where ``mean_gap`` is the mean,
over the frames aligned to the word's letters (blank frames excluded), of the
path unit's log-probability minus the best unit's (``<= 0``): a perfectly
matched word earns 1.0, the same unit as the A4 scores, so the A4 tracker's thresholds keep their meaning. A complete word with
credit ``>= word_match_credit`` is *matched*. A candidate's ``end_position`` is
the latest complete visit; it must be matched, and no off-passage speech may
follow it. Candidate score = matched and unmatched word credits minus skip,
restart and insertion penalties.

``D-027`` evidence, with the same meaning as in the A4 aligner:

- ``FOLLOWING_AYAH``: after the copy's last word, the path continues word by
  word, all matched, into the words that distinguish the copy (pauses allowed);
- ``SAME_BREATH_PRECEDING``: the distinguishing words before the copy are each
  matched on their own and lead into it along consecutive words with no pause
  (no quiet run of ``pause_ms`` and no pause boundary); a pause alone never
  sets it, and a confirmed position before a pause never counts;
- when the best path covers a copy, the best path through every other copy is
  added as a competitor, credited with the same context-before-the-pause as the
  best path, so only admissible evidence separates the copies.

Pronunciation variants (Issue 2 P2, ``D-062``, off unless ``word_variants`` is passed): a
word may have several letter sequences (its spelling first, then pronounced forms from
``ml.acoustic.pronunciation_variants``). Each is its own CTC chain inside the word; every
word-level arc enters all of a word's chains and leaves from any of them, so a visit is one
chain and its credit is computed exactly as above. Positions, word IDs, ``D-027`` evidence and
every score keep their meaning. With no ``word_variants`` the graph is unchanged.

Every penalty and threshold in ``PosteriorAlignerConfig`` is an **untuned
placeholder** (design §4.4: good values are UNKNOWN until tuned on validation
data). Passing synthetic-posterior tests shows the logic is consistent; it says
nothing about how a real model will perform.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ml.acoustic.letter_units import LETTERS_V1, LetterInventory, word_unit_ids
from ml.data.quran_passages import AssembledPassage
from ml.tracking.contracts import (
    AlignmentAnchor,
    AlignmentCandidate,
    AlignmentHypotheses,
    ComponentInfo,
    ContractViolation,
    FramePosteriors,
    ProviderCapabilities,
    RecognitionResult,
)
from ml.tracking.identical_ayahs import AyahCopy, IdenticalAyahIndex, build_identical_ayah_index
from ml.tracking.vocabulary import AudioActivity, EvidenceKind, RecognitionStatus

POSTERIOR_ALIGNER_COMPONENT = ComponentInfo(component_id="ctc-posterior-aligner", version="s3.1")
# Same aligner with pronunciation variants (D-062); a different version so records say which.
POSTERIOR_ALIGNER_VARIANTS_COMPONENT = ComponentInfo(
    component_id="ctc-posterior-aligner", version="s3.1+pv1"
)

WordVariants = Callable[[str], Sequence[Sequence[int]]]

_STAY = 0
_CONT = 1
_SKIP = 2
_RESTART = 3
_ENTRY = 4
_TO_FILLER = 5
_TRUNCATED = 6
_INSERT = 7
_WORD_MOVES = frozenset({_CONT, _SKIP, _RESTART, _ENTRY, _TRUNCATED})

_KIND_BLANK = 0
_KIND_LETTER = 1
_KIND_SEPARATOR = 2

_NEG = -np.inf


@dataclass(frozen=True, slots=True)
class PosteriorAlignerConfig:
    """Aligner parameters. All values are untuned placeholders (design §4.4)."""

    max_skip_words: int = 3
    max_back_words: int = 8
    max_restart_words: int = 30
    # Search penalties (log domain, nats).
    # A fresh entry (word end -> filler -> any word) costs more than any in-range
    # skip or restart, so nearby jumps use those arcs and keep their evidence; a
    # longer jump starts a new path and needs fresh evidence (as in the A4 aligner).
    skip_log_penalty: float = 3.0
    restart_log_penalty: float = 5.0
    entry_log_penalty: float = 6.0
    filler_enter_log_penalty: float = 3.0
    filler_speech_log_penalty: float = 2.0
    # Scoring (credit units: about one per matched word).
    credit_gap_scale: float = 1.0
    word_match_credit: float = 0.5
    skip_penalty: float = 0.6
    restart_penalty: float = 1.0
    insert_penalty: float = 0.7
    # Time and size limits.
    pause_ms: int = 400
    max_window_frames: int = 400
    max_candidates: int = 5
    rival_reach_words: int = 30
    rival_tries: int = 40
    off_passage_frames: int = 50
    # L1 (D-054), off by default: a word whose last letter has a frame log-probability
    # of at least this value is complete without waiting for later speech or a pause.
    provisional_complete_logprob: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_skip_words", "max_back_words"):
            if getattr(self, name) < 0:
                raise ContractViolation(f"{name} must be >= 0")
        if self.max_restart_words < self.max_back_words:
            raise ContractViolation("max_restart_words must be >= max_back_words")
        for name in (
            "skip_log_penalty",
            "restart_log_penalty",
            "entry_log_penalty",
            "filler_enter_log_penalty",
            "filler_speech_log_penalty",
            "skip_penalty",
            "restart_penalty",
            "insert_penalty",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ContractViolation(f"{name} must be a finite value >= 0")
        if not math.isfinite(self.credit_gap_scale) or self.credit_gap_scale <= 0:
            raise ContractViolation("credit_gap_scale must be > 0")
        if not 0.0 < self.word_match_credit <= 1.0:
            raise ContractViolation("word_match_credit must be in (0, 1]")
        for name in (
            "pause_ms",
            "max_window_frames",
            "max_candidates",
            "rival_reach_words",
            "rival_tries",
            "off_passage_frames",
        ):
            if getattr(self, name) < 1:
                raise ContractViolation(f"{name} must be >= 1")
        value = self.provisional_complete_logprob
        if value is not None and (not math.isfinite(value) or value > 0):
            raise ContractViolation(
                "provisional_complete_logprob must be a finite log-probability <= 0"
            )


@dataclass(slots=True)
class _Step:
    """One word visit (or one stretch of off-passage speech) on a traced path."""

    kind: int  # _KIND_LETTER for a word visit, _INSERT for filler speech
    position: int | None
    move: int
    source: int | None
    complete: bool = False
    matched: bool = False
    credit: float = 0.0
    pause_before: bool = False
    contribution: float = 0.0
    speech_frames: int = 0


@dataclass(slots=True)
class _Visit:
    word: int | None  # None for the filler state
    move: int
    source_state: int | None
    frames: list[tuple[int, int]] = field(default_factory=list)  # (absolute frame, state)


class PosteriorAligner:
    """``PassageAligner`` for providers that emit CTC frame posteriors over an S1 inventory."""

    def __init__(
        self,
        config: PosteriorAlignerConfig | None = None,
        inventory: LetterInventory = LETTERS_V1,
        word_variants: WordVariants | None = None,
    ) -> None:
        self.config = config or PosteriorAlignerConfig()
        self.inventory = inventory
        self.word_variants = word_variants

    @property
    def component(self) -> ComponentInfo:
        if self.word_variants is not None:
            return POSTERIOR_ALIGNER_VARIANTS_COMPONENT
        return POSTERIOR_ALIGNER_COMPONENT

    def accepts(self, capabilities: ProviderCapabilities) -> bool:
        return (
            capabilities.emits_frame_posteriors
            and capabilities.unit_inventory_id == self.inventory.inventory_id
        )

    def start(self, passage: AssembledPassage) -> PosteriorAlignmentSession:
        return PosteriorAlignmentSession(
            passage, self.config, self.inventory, self.word_variants, self.component
        )


class PosteriorAlignmentSession:
    """Per-session state of the posterior aligner for one passage."""

    def __init__(
        self,
        passage: AssembledPassage,
        config: PosteriorAlignerConfig,
        inventory: LetterInventory,
        word_variants: WordVariants | None = None,
        component: ComponentInfo = POSTERIOR_ALIGNER_COMPONENT,
    ) -> None:
        if passage.total_words < 1 or len(passage.words) != passage.total_words:
            raise ContractViolation("passage has no words")
        self.passage = passage
        self.config = config
        self.inventory = inventory
        self._variants_of = word_variants
        self.component = component
        self.repeats: IdenticalAyahIndex = build_identical_ayah_index(passage)
        self._build_graph()
        self._score = np.full(self._num_states + 1, _NEG)
        self._score[self._filler] = 0.0
        self._bp: deque[np.ndarray] = deque()
        self._mv: deque[np.ndarray] = deque()
        self._rows: deque[np.ndarray] = deque()
        self._row_max: deque[float] = deque()
        self._speech: deque[bool] = deque()
        self._t = 0  # frames processed
        self._pause_marks: set[int] = set()  # absolute frame indices a pause precedes
        self._frame_shift_ms: float | None = None
        self._pause_frames = 1
        self._next_start_ms: float | None = None
        self._evaluated: tuple | None = None
        self._last_sequence: int | None = None
        self._closed = False

    # -- graph -------------------------------------------------------------------------

    def _build_graph(self) -> None:
        inv = self.inventory
        unit_col: list[int] = []
        kind: list[int] = []
        word_of: list[int] = []
        pred1: list[int] = []
        pred2: list[int] = []
        entry_b0: list[int] = []
        exit_uk: list[int] = []
        exit_bk: list[int] = []
        exit_sep: list[int] = []
        starts: list[int] = []

        def add(col: int, k: int, word: int, p1: int, p2: int) -> int:
            unit_col.append(col)
            kind.append(k)
            word_of.append(word)
            pred1.append(p1)
            pred2.append(p2)
            return len(unit_col) - 1

        self._word_units: list[tuple[int, ...]] = []
        chains_per_word: list[int] = []
        for i, word in enumerate(self.passage.words):
            units = word_unit_ids(word.display_text, inv)
            self._word_units.append(units)
            chains = self._chains(word.display_text, units)
            chains_per_word.append(len(chains))
            starts.append(len(unit_col))
            entry_b0.append([])
            exit_uk.append([])
            exit_bk.append([])
            exit_sep.append([])
            for chain in chains:
                b0 = add(inv.blank_index, _KIND_BLANK, i, -1, -1)
                entry_b0[i].append(b0)
                last_letter = -1
                for k, u in enumerate(chain):
                    s = len(unit_col)
                    p2 = s - 2 if k > 0 and chain[k - 1] != u else -1
                    last_letter = add(u, _KIND_LETTER, i, s - 1, p2)
                    add(inv.blank_index, _KIND_BLANK, i, last_letter, -1)
                sep_state = len(unit_col)
                add(inv.separator_index, _KIND_SEPARATOR, i, sep_state - 1, last_letter)
                exit_uk[i].append(last_letter)
                exit_bk[i].append(last_letter + 1)
                exit_sep[i].append(sep_state)
        # Pad every word to the same number of chains by repeating its spelling chain, so the
        # arrays stay rectangular; a repeated entry or exit changes no maximum.
        width = max(chains_per_word)

        def padded(rows: list[list[int]]) -> np.ndarray:
            return np.array(
                [[row[min(v, len(row) - 1)] for row in rows] for v in range(width)],
                dtype=np.int64,
            )

        entry_b0_arr = padded(entry_b0)
        exit_uk_arr, exit_bk_arr, exit_sep_arr = padded(exit_uk), padded(exit_bk), padded(exit_sep)
        self._chain_count = np.array(chains_per_word, dtype=np.int64)

        self._num_states = len(unit_col)
        self._filler = self._num_states
        self._unit_col = np.array(unit_col, dtype=np.int64)
        self._kind = np.array(kind, dtype=np.int8)
        self._word_of = np.array(word_of, dtype=np.int64)
        p1 = np.array(pred1, dtype=np.int64)
        p2 = np.array(pred2, dtype=np.int64)
        self._p1, self._p1_ok = np.clip(p1, 0, None), p1 >= 0
        self._p2, self._p2_ok = np.clip(p2, 0, None), p2 >= 0
        self._entry_b0 = entry_b0_arr  # (chains, words)
        self._entry_u1 = self._entry_b0 + 1
        self._exits = np.vstack([exit_uk_arr, exit_bk_arr, exit_sep_arr]).astype(np.int64)
        self._last_letter = exit_uk_arr[0]  # spelling chain's last letter, per word
        self._is_last_letter = np.zeros(self._num_states, dtype=bool)
        self._is_last_letter[exit_uk_arr.ravel()] = True
        self._word_start = np.array(starts, dtype=np.int64)
        ayah_start = np.zeros(self.passage.total_words, dtype=bool)
        previous = None
        for word in self.passage.words:
            if word.ayah_id != previous:
                ayah_start[word.passage_word_index] = True
                previous = word.ayah_id
        self._ayah_start = ayah_start
        self._state_index = np.arange(self._num_states)

    def _chains(self, text: str, spelling: tuple[int, ...]) -> list[tuple[int, ...]]:
        """The word's letter sequences: its spelling, then any pronunciation variants."""
        if self._variants_of is None:
            return [spelling]
        chains: list[tuple[int, ...]] = []
        for variant in self._variants_of(text):
            chain = tuple(int(u) for u in variant)
            if not chain:
                raise ContractViolation("a pronunciation variant has no letter")
            if any(not self.inventory.is_letter(u) for u in chain):
                raise ContractViolation("a pronunciation variant must use letter units only")
            if chain not in chains:
                chains.append(chain)
        if not chains or chains[0] != spelling:
            raise ContractViolation("the first pronunciation variant must be the spelling")
        return chains

    # -- public API ------------------------------------------------------------------------

    def update(self, result: RecognitionResult, anchor: AlignmentAnchor) -> AlignmentHypotheses:
        started = time.perf_counter()
        self._check_update(result, anchor)
        if anchor.pause_boundary:
            self._pause_marks.add(self._t)
        if result.status is RecognitionStatus.NO_SPEECH:
            self._pause_marks.add(self._t)

        posteriors = result.frame_posteriors
        activity = AudioActivity.UNKNOWN
        if result.status is RecognitionStatus.NO_SPEECH:
            activity = AudioActivity.NO_SPEECH
        if posteriors is not None:
            self._check_posteriors(posteriors)
            speech = self._run_frames(posteriors)
            activity = AudioActivity.SPEECH if speech else AudioActivity.NO_SPEECH
        if result.end_of_segment:
            # A real stop or pause closes the word AFTER the last new frame.
            # Only complete letter paths qualify. No missing letters are supplied.
            self._pause_marks.add(self._t)
        if self._t == 0:
            return self._hypotheses(result, activity, (), None, started)

        best_source = self._best_source()
        best_steps = self._steps(self._backtrack(best_source))
        signature = self._signature(best_steps)
        has_evidence = any(
            s.kind == _INSERT or (s.kind == _KIND_LETTER and s.complete) for s in best_steps
        )
        if not has_evidence or signature == self._evaluated:
            return self._hypotheses(result, activity, (), None, started)
        self._evaluated = signature

        candidates = self._candidates()
        off_score = self._off_passage_score(best_source)
        return self._hypotheses(result, activity, candidates, off_score, started)

    def close(self) -> None:
        """Discard every frame and score held for this session."""
        self._bp.clear()
        self._mv.clear()
        self._rows.clear()
        self._row_max.clear()
        self._speech.clear()
        self._pause_marks.clear()
        self._evaluated = None
        self._closed = True

    # -- input checks ----------------------------------------------------------------------

    def _check_update(self, result: RecognitionResult, anchor: AlignmentAnchor) -> None:
        if self._closed:
            raise ContractViolation("alignment session is closed")
        if not isinstance(result, RecognitionResult) or not isinstance(anchor, AlignmentAnchor):
            raise ContractViolation("update() needs a RecognitionResult and an AlignmentAnchor")
        if result.status in (RecognitionStatus.ERROR, RecognitionStatus.INVALID_AUDIO):
            raise ContractViolation(
                "failed recognition results are reported with record_failure(), not aligned"
            )
        if self._last_sequence is not None and result.sequence_number <= self._last_sequence:
            raise ContractViolation("sequence numbers must increase")
        self._last_sequence = result.sequence_number

    def _check_posteriors(self, posteriors: FramePosteriors) -> None:
        inv = self.inventory
        if posteriors.unit_inventory_id != inv.inventory_id:
            raise ContractViolation(
                f"posteriors use inventory {posteriors.unit_inventory_id!r}, "
                f"the aligner expects {inv.inventory_id!r}"
            )
        if posteriors.unit_inventory != inv.units:
            raise ContractViolation("posterior unit labels differ from the inventory")
        if posteriors.blank_index != inv.blank_index:
            raise ContractViolation("posterior blank index differs from the inventory")
        shift = float(posteriors.frame_shift_ms)
        if self._frame_shift_ms is None:
            self._frame_shift_ms = shift
            self._pause_frames = max(1, math.ceil(self.config.pause_ms / shift))
        elif not math.isclose(shift, self._frame_shift_ms):
            raise ContractViolation("frame_shift_ms must not change within a session")
        if self._next_start_ms is not None:
            gap = posteriors.start_ms - self._next_start_ms
            if gap < -shift / 2:
                raise ContractViolation(
                    "overlapping posterior frames are not supported: send only new frames"
                )
            if gap >= self.config.pause_ms:
                self._pause_marks.add(self._t)
        self._next_start_ms = posteriors.start_ms + posteriors.num_frames * shift

    # -- Viterbi -------------------------------------------------------------------------------

    def _run_frames(self, posteriors: FramePosteriors) -> bool:
        any_speech = False
        rows = posteriors.log_probs.astype(np.float64)
        quiet = [self.inventory.blank_index, self.inventory.separator_index]
        for row in rows:
            # A frame is speech when a letter (not the blank or the word
            # separator) is the most likely unit.
            speech = bool(np.delete(row, quiet).max() > row[quiet].max())
            any_speech |= speech
            self._step(row, speech)
        return any_speech

    def _step(self, row: np.ndarray, speech: bool) -> None:
        cfg = self.config
        prev = self._score
        ws = prev[: self._num_states]
        n_words = self.passage.total_words

        c1 = np.where(self._p1_ok, ws[self._p1], _NEG)
        c2 = np.where(self._p2_ok, ws[self._p2], _NEG)
        stacked = np.vstack([ws, c1, c2])
        arg = stacked.argmax(axis=0)
        best = stacked[arg, self._state_index]
        bp = np.where(arg == 0, self._state_index, np.where(arg == 1, self._p1, self._p2))
        mv = np.zeros(self._num_states + 1, dtype=np.int8)

        exit_scores = ws[self._exits]
        exit_arg = exit_scores.argmax(axis=0)
        words = np.arange(n_words)
        x = exit_scores[exit_arg, words]
        x_state = self._exits[exit_arg, words]

        b = np.full(n_words, _NEG)
        b_src = np.full(n_words, -1, dtype=np.int64)
        b_mv = np.zeros(n_words, dtype=np.int8)

        def offer(values: np.ndarray, src: np.ndarray, code: int) -> None:
            better = values > b
            b[better] = values[better]
            b_src[better] = src[better]
            b_mv[better] = code

        def shifted(offset: int, penalty: float) -> tuple[np.ndarray, np.ndarray]:
            src = words + offset
            ok = (src >= 0) & (src < n_words)
            values = np.full(n_words, _NEG)
            values[ok] = x[src[ok]] - penalty
            return values, np.where(ok, src, -1)

        offer(*shifted(-1, 0.0), _CONT)
        for s in range(1, cfg.max_skip_words + 1):
            offer(*shifted(-1 - s, cfg.skip_log_penalty * s), _SKIP)
        for back in range(0, cfg.max_back_words + 1):
            offer(*shifted(back, cfg.restart_log_penalty), _RESTART)
        for back in range(cfg.max_back_words + 1, cfg.max_restart_words + 1):
            values, src = shifted(back, cfg.restart_log_penalty)
            values = np.where(self._ayah_start, values, _NEG)
            offer(values, src, _RESTART)
        filler_prev = prev[self._filler]
        offer(
            np.full(n_words, filler_prev - cfg.entry_log_penalty),
            np.full(n_words, -2, dtype=np.int64),
            _ENTRY,
        )

        entry_bp = np.where(b_src == -2, self._filler, x_state[np.clip(b_src, 0, None)])
        for targets in (*self._entry_b0, *self._entry_u1):
            better = b > best[targets]
            chosen = targets[better]
            best[chosen] = b[better]
            bp[chosen] = entry_bp[better]
            mv[chosen] = b_mv[better]

        new = np.empty(self._num_states + 1)
        new[: self._num_states] = best + row[self._unit_col]

        enter = float(x.max()) - cfg.filler_enter_log_penalty if n_words else _NEG
        quiet = [self.inventory.blank_index, self.inventory.separator_index]
        letter_max = float(np.delete(row, quiet).max())
        filler_emit = max(float(row[quiet].max()), letter_max - cfg.filler_speech_log_penalty)
        bp_full = np.empty(self._num_states + 1, dtype=np.int32)
        bp_full[: self._num_states] = bp
        if enter > filler_prev:
            new[self._filler] = enter + filler_emit
            bp_full[self._filler] = int(x_state[int(x.argmax())])
            mv[self._filler] = _TO_FILLER
        else:
            new[self._filler] = filler_prev + filler_emit
            bp_full[self._filler] = self._filler

        self._score = new
        self._bp.append(bp_full)
        self._mv.append(mv)
        self._rows.append(row.astype(np.float32))
        self._row_max.append(float(row.max()))
        self._speech.append(speech)
        self._t += 1
        if len(self._bp) > cfg.max_window_frames:
            self._bp.popleft()
            self._mv.popleft()
            self._rows.popleft()
            self._row_max.popleft()
            self._speech.popleft()
        first = self._t - len(self._bp)
        self._pause_marks = {m for m in self._pause_marks if m >= first}

    # -- tracing ---------------------------------------------------------------------------------

    @property
    def _window_start(self) -> int:
        return self._t - len(self._bp)

    def _backtrack(self, state: int) -> list[_Visit]:
        """Visits of the best path that ends in ``state`` at the newest frame."""
        frames: list[tuple[int, int, int]] = []
        t0 = self._window_start
        s = state
        for t in range(self._t - 1, t0 - 1, -1):
            k = t - t0
            frames.append((t, s, int(self._mv[k][s])))
            s = int(self._bp[k][s])
        frames.reverse()
        visits: list[_Visit] = []
        for index, (t, s, move) in enumerate(frames):
            word = None if s == self._filler else int(self._word_of[s])
            starts_new = (
                not visits
                or move in (_CONT, _SKIP, _RESTART, _ENTRY, _TO_FILLER)
                or visits[-1].word != word
            )
            if starts_new:
                if not visits and move == _STAY and t == t0 and t0 > 0:
                    move = _TRUNCATED
                elif not visits and move == _STAY:
                    move = _ENTRY if word is not None else _STAY
                source = None
                if index > 0 and move in (_CONT, _SKIP, _RESTART):
                    source = frames[index - 1][1]
                visits.append(_Visit(word, move, source))
            visits[-1].frames.append((t, s))
        return visits

    def _steps(self, visits: list[_Visit]) -> list[_Step]:
        cfg = self.config
        t0 = self._window_start
        steps: list[_Step] = []
        last_letter_t: int | None = None
        quiet_run = 0
        max_quiet = 0
        for vi, visit in enumerate(visits):
            if visit.word is None:
                speech = sum(1 for t, _ in visit.frames if self._speech[t - t0])
                for t, _ in visit.frames:
                    if self._speech[t - t0]:
                        quiet_run = 0
                    else:
                        quiet_run += 1
                        max_quiet = max(max_quiet, quiet_run)
                if speech:
                    steps.append(
                        _Step(
                            kind=_INSERT,
                            position=None,
                            move=_INSERT,
                            source=None,
                            speech_frames=speech,
                            contribution=-cfg.insert_penalty,
                        )
                    )
                continue
            position = visit.word
            letter_frames = [(t, s) for t, s in visit.frames if self._kind[s] == _KIND_LETTER]
            first_letter = letter_frames[0][0] if letter_frames else None
            pause_marked = False
            if first_letter is not None:
                for t, _ in visit.frames:
                    if t >= first_letter:
                        break
                    quiet_run += 1
                    max_quiet = max(max_quiet, quiet_run)
                low = last_letter_t if last_letter_t is not None else t0 - 1
                pause_marked = any(low < m <= first_letter for m in self._pause_marks)
            pause_before = last_letter_t is not None and (
                max_quiet >= self._pause_frames or pause_marked
            )
            reached_last = any(self._is_last_letter[s] for _, s in visit.frames)
            source = None
            if visit.source_state is not None and visit.source_state != self._filler:
                source = int(self._word_of[visit.source_state])
            step = _Step(
                kind=_KIND_LETTER,
                position=position,
                move=visit.move,
                source=source,
                pause_before=bool(pause_before),
            )
            if letter_frames and reached_last and visit.move != _TRUNCATED:
                step.credit = self._credit(visit, letter_frames)
                later_speech = any(
                    self._kind[s] == _KIND_LETTER if s != self._filler else self._speech[t - t0]
                    for v in visits[vi + 1 :]
                    for t, s in v.frames
                )
                last_t = letter_frames[-1][0]
                trailing = self._trailing_quiet(visits, vi, last_t)
                marked_after = any(m > last_t for m in self._pause_marks)
                step.complete = (
                    later_speech
                    or trailing >= self._pause_frames
                    or marked_after
                    or self._last_letter_strong(visit, position)
                )
                step.matched = step.complete and step.credit >= cfg.word_match_credit
            if step.complete:
                step.contribution = step.credit
            if visit.move == _SKIP and source is not None:
                step.contribution -= cfg.skip_penalty * max(0, position - source - 1)
            elif visit.move == _RESTART:
                step.contribution -= cfg.restart_penalty
            steps.append(step)
            if letter_frames:
                last_letter_t = letter_frames[-1][0]
                after = [t for t, s in visit.frames if t > last_letter_t]
                quiet_run = len(after)
                max_quiet = quiet_run
        return steps

    def _credit(self, visit: _Visit, letter_frames: list[tuple[int, int]]) -> float:
        """Credit from the frames aligned to the word's letters (blank frames excluded:
        CTC output is mostly blank, and blanks would dilute weak letter evidence)."""
        t0 = self._window_start
        gaps = [
            float(self._rows[t - t0][self._unit_col[s]]) - self._row_max[t - t0]
            for t, s in letter_frames
        ]
        mean_gap = sum(gaps) / len(gaps)
        return max(-1.0, min(1.0, 1.0 + mean_gap / self.config.credit_gap_scale))

    def _last_letter_strong(self, visit: _Visit, position: int) -> bool:
        """L1 (D-054): provisional completion on a strong last-letter posterior (off if unset)."""
        threshold = self.config.provisional_complete_logprob
        if threshold is None:
            return False
        t0 = self._window_start
        best = max(
            (
                float(self._rows[t - t0][self._unit_col[s]])
                for t, s in visit.frames
                if self._is_last_letter[s] and self._word_of[s] == position
            ),
            default=-math.inf,
        )
        return best >= threshold

    def _trailing_quiet(self, visits: list[_Visit], index: int, last_t: int) -> int:
        t0 = self._window_start
        count = sum(1 for t, _ in visits[index].frames if t > last_t)
        for visit in visits[index + 1 :]:
            for t, _ in visit.frames:
                if self._speech[t - t0]:
                    return count
                count += 1
        return count

    @staticmethod
    def _signature(steps: list[_Step]) -> tuple:
        return tuple(
            (s.kind, s.position, s.move, s.complete, s.matched, s.pause_before, s.speech_frames)
            for s in steps
        )

    # -- candidates --------------------------------------------------------------------------------

    def _best_source(self) -> int:
        return int(np.argmax(self._score))

    def _word_best(self) -> tuple[np.ndarray, np.ndarray]:
        ws = self._score[: self._num_states]
        best_score = np.maximum.reduceat(ws, self._word_start)
        best_state = np.empty(len(self._word_start), dtype=np.int64)
        bounds = list(self._word_start) + [self._num_states]
        for i in range(len(self._word_start)):
            lo, hi = bounds[i], bounds[i + 1]
            best_state[i] = lo + int(np.argmax(ws[lo:hi]))
        return best_score, best_state

    def _candidate(self, state: int) -> tuple[AlignmentCandidate, list[_Step]] | None:
        steps = self._steps(self._backtrack(state))
        word_idx = [i for i, s in enumerate(steps) if s.kind == _KIND_LETTER and s.complete]
        if not word_idx:
            return None
        end_i = word_idx[-1]
        # A fresh entry starts a new path (local alignment, as in the A4 aligner):
        # words before the latest entry up to the end word are not evidence here.
        entries = [
            i
            for i, s in enumerate(steps[: end_i + 1])
            if s.kind == _KIND_LETTER and s.move in (_ENTRY, _TRUNCATED)
        ]
        if entries:
            steps = steps[entries[-1] :]
            end_i -= entries[-1]
        if any(s.kind == _INSERT for s in steps[end_i + 1 :]):
            return None
        end = steps[end_i]
        if not end.matched or end.position is None:
            return None
        covered = sorted(
            {s.position for s in steps if s.kind == _KIND_LETTER and s.matched}  # type: ignore[misc]
        )
        skipped: set[int] = set()
        restart_from: int | None = None
        word_steps = [s for s in steps if s.kind == _KIND_LETTER]
        for s in word_steps:
            if s.move == _SKIP and s.source is not None and s.position is not None:
                skipped.update(range(s.source + 1, s.position))
            elif s.move == _RESTART and s.source is not None:
                restart_from = s.source
        skipped -= set(covered)
        evidence: set[EvidenceKind] = set()
        if skipped:
            evidence.add(EvidenceKind.SKIP)
        if restart_from is not None:
            evidence.add(EvidenceKind.RESTART)
        if len(word_steps) >= 2 and not skipped and restart_from is None:
            evidence.add(EvidenceKind.CONTINUOUS_PATH)
        evidence |= self._repeat_evidence(steps, set(covered))
        first = next((s.position for s in word_steps if s.position is not None), None)
        candidate = AlignmentCandidate(
            end_position=end.position,
            score=float(sum(s.contribution for s in steps)),
            covered_positions=tuple(covered),
            evidence=frozenset(evidence),
            start_position=first,
            skipped_positions=tuple(sorted(skipped)),
            restart_from_position=restart_from,
        )
        return candidate, steps

    def _candidates(self) -> tuple[AlignmentCandidate, ...]:
        cfg = self.config
        word_score, word_state = self._word_best()
        sources = [(float(word_score[i]), int(word_state[i])) for i in range(len(word_score))]
        sources.append((float(self._score[self._filler]), self._filler))
        sources = [s for s in sources if math.isfinite(s[0])]
        sources.sort(key=lambda item: (-item[0], item[1]))

        chosen: dict[int, tuple[AlignmentCandidate, list[_Step]]] = {}
        for _, state in sources[: cfg.max_candidates * 4]:
            built = self._candidate(state)
            if built is None:
                continue
            candidate = built[0]
            existing = chosen.get(candidate.end_position)
            if existing is None or candidate.score > existing[0].score:
                chosen[candidate.end_position] = built
            if len(chosen) >= cfg.max_candidates:
                break
        if not chosen:
            return ()
        best, best_steps = max(chosen.values(), key=lambda item: item[0].score)
        for competitor in self._other_copy_competitors(best, best_steps, word_score, word_state):
            existing = chosen.get(competitor.end_position)
            if existing is None or competitor.score > existing[0].score:
                chosen[competitor.end_position] = (competitor, [])
        return tuple(
            sorted((c for c, _ in chosen.values()), key=lambda c: (-c.score, c.end_position))
        )

    def _other_copy_competitors(
        self,
        best: AlignmentCandidate,
        best_steps: list[_Step],
        word_score: np.ndarray,
        word_state: np.ndarray,
    ) -> list[AlignmentCandidate]:
        covered = set(best.covered_positions)
        groups = {
            self.repeats.copy_at(p)[0]  # type: ignore[index]
            for p in covered
            if self.repeats.copy_at(p) is not None
        }
        competitors: list[AlignmentCandidate] = []
        total = self.passage.total_words
        for group_index in sorted(groups):
            best_copy = self._covered_copy_in_group(best, group_index)
            best_credit = self._inadmissible_credit(best_steps, best_copy)
            for copy in self.repeats.groups[group_index].copies:
                if covered & set(copy.positions):
                    continue
                window = range(
                    copy.first_position,
                    min(total, copy.last_position + self.config.rival_reach_words),
                )
                ordered = sorted(window, key=lambda p: (-word_score[p], p))
                found: tuple[AlignmentCandidate, list[_Step]] | None = None
                for position in ordered[: self.config.rival_tries]:
                    if not math.isfinite(word_score[position]):
                        break
                    built = self._candidate(int(word_state[position]))
                    if built is None:
                        continue
                    candidate = built[0]
                    if candidate.end_position == best.end_position:
                        continue
                    if set(candidate.covered_positions) & set(copy.positions):
                        found = built
                        break
                if found is None:
                    continue
                rival, rival_steps = found
                admissible = rival.score - self._inadmissible_credit(rival_steps, copy)
                competitors.append(replace(rival, score=max(rival.score, admissible + best_credit)))
        return competitors

    def _covered_copy_in_group(self, candidate: AlignmentCandidate, group_index: int) -> AyahCopy:
        for position in reversed(candidate.covered_positions):
            location = self.repeats.copy_at(position)
            if location is not None and location[0] == group_index:
                return self.repeats.copy(*location)
        raise ContractViolation("candidate does not cover the group")

    def _inadmissible_credit(self, steps: list[_Step], copy: AyahCopy) -> float:
        """Path credit gathered before the copy's admissible context (``D-027``).

        Admissible context: the copy's latest entry, extended back over preceding
        words that lead into it in the same breath (consecutive words, continue
        moves, no pause). Everything earlier could equally be supplied by a stored
        position, so it is not evidence between copies.
        """
        inside = [
            i
            for i, s in enumerate(steps)
            if s.kind == _KIND_LETTER and s.position is not None and copy.contains(s.position)
        ]
        if not inside:
            return 0.0
        entry = inside[-1]
        while (
            entry > 0
            and steps[entry - 1].kind == _KIND_LETTER
            and steps[entry - 1].position is not None
            and copy.contains(steps[entry - 1].position)  # type: ignore[arg-type]
        ):
            entry -= 1
        lead = entry
        while (
            lead > 0
            and steps[lead].move == _CONT
            and not steps[lead].pause_before
            and steps[lead - 1].kind == _KIND_LETTER
            and steps[lead - 1].position is not None
            and steps[lead].position is not None
            and steps[lead - 1].position == steps[lead].position - 1  # type: ignore[operator]
        ):
            lead -= 1
        if lead == 0:
            return 0.0
        return max(0.0, float(sum(s.contribution for s in steps[:lead])))

    # -- D-027 evidence ------------------------------------------------------------------------------

    def _repeat_evidence(self, steps: list[_Step], covered: set[int]) -> set[EvidenceKind]:
        copies = sorted({self.repeats.copy_at(p) for p in covered} - {None})  # type: ignore[type-var]
        if not copies:
            return set()
        found: set[EvidenceKind] = set()
        for group_index, copy_index in copies:  # type: ignore[misc]
            copy = self.repeats.copy(group_index, copy_index)
            if self._has_following(steps, copy, group_index, copy_index):
                found.add(EvidenceKind.FOLLOWING_AYAH)
            elif self._has_same_breath(steps, copy, group_index, copy_index):
                found.add(EvidenceKind.SAME_BREATH_PRECEDING)
            else:
                return set()  # every repeated copy on the path must be resolved
        return found

    def _has_following(
        self, steps: list[_Step], copy: AyahCopy, group_index: int, copy_index: int
    ) -> bool:
        needed = self.repeats.following_offset(group_index, copy_index)
        if needed is None:
            return False
        for index, step in enumerate(steps):
            if step.kind != _KIND_LETTER or step.position != copy.last_position:
                continue
            if not step.matched:
                continue
            run = steps[index + 1 : index + 1 + needed]
            if len(run) == needed and all(
                s.kind == _KIND_LETTER
                and s.move == _CONT
                and s.position == copy.last_position + offset
                and s.matched
                for offset, s in enumerate(run, start=1)
            ):
                return True
        return False

    def _has_same_breath(
        self, steps: list[_Step], copy: AyahCopy, group_index: int, copy_index: int
    ) -> bool:
        needed = self.repeats.preceding_offset(group_index, copy_index)
        if needed is None:
            return False
        for index, step in enumerate(steps):
            if (
                step.kind != _KIND_LETTER
                or step.position != copy.first_position
                or step.move != _CONT
                or not step.matched
                or index < needed
            ):
                continue
            run = steps[index - needed : index]
            leads_in = steps[index - needed + 1 : index + 1]
            if (
                all(
                    s.kind == _KIND_LETTER
                    and s.position == copy.first_position - needed + offset
                    and s.matched
                    for offset, s in enumerate(run)
                )
                and all(s.move == _CONT for s in leads_in)
                and not any(s.pause_before for s in leads_in)
            ):
                return True
        return False

    # -- outputs -----------------------------------------------------------------------------------------

    def _off_passage_score(self, state: int) -> float:
        """Share of the newest speech frames that the best path spends in the filler."""
        t0 = self._window_start
        lo = max(t0, self._t - self.config.off_passage_frames)
        speech = 0
        in_filler = 0
        for visit in self._backtrack(state):
            for t, s in visit.frames:
                if t < lo or not self._speech[t - t0]:
                    continue
                speech += 1
                if s == self._filler:
                    in_filler += 1
        return in_filler / speech if speech else 0.0

    def _hypotheses(
        self,
        result: RecognitionResult,
        activity: AudioActivity,
        candidates: tuple[AlignmentCandidate, ...],
        off_score: float | None,
        started: float,
    ) -> AlignmentHypotheses:
        margin = None
        if candidates:
            best = candidates[0]
            others = [c.score for c in candidates[1:] if c.end_position != best.end_position]
            if others:
                margin = max(0.0, best.score - max(others))
        return AlignmentHypotheses(
            sequence_number=result.sequence_number,
            aligner=self.component,
            audio_activity=activity,
            candidates=candidates,
            margin_to_runner_up=margin,
            off_passage_score=off_score,
            alignment_ms=(time.perf_counter() - started) * 1000.0,
        )
