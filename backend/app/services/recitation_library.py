"""Recitation Library: listen to expert recitations kept on this computer (D-057).

Source: the Muaalem dataset shards already stored locally (``data/raw/muaalem``),
registered in the D-042 storage manifest and read through ``MuaalemShardReader``,
which checks each shard's size and SHA-256 before opening it.

Rules:
- Test reciters are never opened: their Mushafs are skipped before any reader is
  built, and the reader's ``ClipAccessGuard`` refuses them anyway (S4).
- Reciter names and recitation styles come from the dataset's own Mushaf
  metadata table; nothing is invented.
- A Surah is offered only if every one of its Ayahs has a single-Ayah clip in a
  local shard. Otherwise it is reported as unavailable.
- Audio is decoded in memory, returned to the local browser only, and never
  written, logged or sent anywhere else. D-043 covers non-commercial academic
  research use only; nothing is redistributed.
"""

from __future__ import annotations

import io
import json
import logging
import threading
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from backend.app.core.config import ROOT_DIR
from backend.app.services.quran_content import ContentError
from ml.tracking.vocabulary import ErrorCode

logger = logging.getLogger(__name__)

PROCESSED = ROOT_DIR / "data" / "processed" / "muaalem"
MANIFEST = PROCESSED / "mualem_split_v1.jsonl"
QUARANTINE = PROCESSED / "quarantine.jsonl"
STORAGE = ROOT_DIR / "data" / "manifests" / "private" / "muaalem-annotated-v3.storage.jsonl"
METADATA = (
    ROOT_DIR
    / "data"
    / "raw"
    / "muaalem"
    / "muaalem-annotated-v3"
    / "moshaf_metadata"
    / "train-00000-of-00001.parquet"
)
SAMPLE_RATE = 16_000
SPEED_LABELS = {
    "murattal": "Murattal",
    "above_murattal": "Murattal (faster)",
    "mujawad": "Mujawwad",
    "hadr": "Hadr",
}


@dataclass(frozen=True, slots=True)
class Recording:
    moshaf_id: str
    reciter_english_name: str
    reciter_arabic_name: str
    mushaf_name: str
    style: str
    madd_munfasil_counts: int | None
    split: str
    ayahs: tuple[tuple[int, str, float], ...]  # (ayah, segment_index, duration_s)

    @property
    def duration_s(self) -> float:
        return sum(d for _, _, d in self.ayahs)


class LibraryUnavailableError(Exception):
    pass


class RecitationLibrary:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._meta: dict[str, dict] = {}
        self._split: dict[str, str] = {}
        self._clips: dict[tuple[str, int], dict[int, tuple[str, float]]] = {}
        self._shards: dict[str, Path] = {}
        self._readers: dict[str, object] = {}
        # One lock for opening shard readers: concurrent requests share the
        # size + SHA-256 check instead of repeating it in parallel.
        self._reader_lock = threading.Lock()
        self._warm_thread: threading.Thread | None = None
        self._warm_error: str | None = None

    # -- loading ----------------------------------------------------------------------

    def _load(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            from ml.data.audio_storage import StorageManifest  # noqa: PLC0415
            from ml.data.muaalem_audio import moshaf_reciters  # noqa: PLC0415
            from ml.data.mualem_split import RECITER_SPLIT  # noqa: PLC0415

            if not MANIFEST.exists() or not STORAGE.exists():
                raise LibraryUnavailableError("the dataset manifests are not on this computer")
            storage = StorageManifest(STORAGE, ROOT_DIR)
            reciters = moshaf_reciters(MANIFEST)
            shards: dict[str, Path] = {}
            for entry in storage.entries():
                parts = entry.path.split("/")
                folder = parts[-2] if len(parts) >= 2 else ""
                if folder.startswith("moshaf_") and folder != "moshaf_metadata":
                    if entry.path.endswith(".parquet") and (ROOT_DIR / entry.path).exists():
                        shards[folder.removeprefix("moshaf_")] = ROOT_DIR / entry.path
            allowed = {
                m: RECITER_SPLIT.get(reciters.get(m, -1))
                for m in shards
                if RECITER_SPLIT.get(reciters.get(m, -1)) in ("train", "validation")
            }
            quarantined: set[str] = set()
            if QUARANTINE.exists():
                for line in QUARANTINE.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        quarantined.add(json.loads(line).get("segment_uid", ""))
            clips: dict[tuple[str, int], dict[int, tuple[str, float]]] = {}
            with MANIFEST.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    m = str(row["moshaf_id"])
                    if m not in allowed or row["segment_uid"] in quarantined:
                        continue
                    first, last = row["start_word_id"], row["end_word_id"]
                    if first.split(":")[:2] != last.split(":")[:2]:
                        continue  # single-Ayah clips only
                    clips.setdefault((m, int(row["surah_number"])), {})[int(row["ayah_number"])] = (
                        str(row["segment_index"]),
                        float(row["duration_s"]),
                    )
            meta: dict[str, dict] = {}
            if METADATA.exists():
                import pyarrow.parquet as pq  # noqa: PLC0415

                for r in pq.read_table(METADATA).to_pylist():
                    if str(r["id"]) in allowed:  # test Mushafs are never read
                        meta[str(r["id"])] = r
            self._meta, self._split, self._clips, self._shards = meta, allowed, clips, shards
            self._loaded = True

    def _reader(self, moshaf: str):  # noqa: ANN202
        reader = self._readers.get(moshaf)
        if reader is not None:
            return reader
        with self._reader_lock:
            reader = self._readers.get(moshaf)
            if reader is None:
                reader = self._open_reader(moshaf)
                _ = reader.segment_indexes  # verify the shard once, while holding the lock
                self._readers[moshaf] = reader
            return reader

    def _open_reader(self, moshaf: str):  # noqa: ANN202
        from ml.acoustic.run_guard import ClipAccessGuard, RunPurpose  # noqa: PLC0415
        from ml.data.audio_storage import StorageManifest  # noqa: PLC0415
        from ml.data.muaalem_audio import MuaalemShardReader, moshaf_reciters  # noqa: PLC0415

        purpose = (
            RunPurpose.VALIDATION_DIAGNOSTIC
            if self._split[moshaf] == "validation"
            else RunPurpose.TRAINING_RECITER_DIAGNOSTIC
        )
        reader = MuaalemShardReader(
            self._shards[moshaf],
            moshaf_id=moshaf,
            reciters=moshaf_reciters(MANIFEST),
            guard=ClipAccessGuard(purpose),
            storage=StorageManifest(STORAGE, ROOT_DIR),
            project_root=ROOT_DIR,
        )
        return reader

    # -- background check ---------------------------------------------------------------

    def progress(self) -> tuple[bool, int, int]:
        """(ready, shards checked, shards in total). Starts the check if needed."""
        self.start_warm_up()
        if self._warm_error is not None:
            raise LibraryUnavailableError(self._warm_error)
        if not self._loaded:
            return False, 0, 0
        total = len(self._split)
        checked = sum(1 for m in self._split if m in self._readers)
        return checked == total, checked, total

    def start_warm_up(self) -> None:
        """Check every local shard once in a background thread (idempotent)."""
        with self._lock:
            if self._warm_thread is not None or self._loaded:
                return
            if not MANIFEST.is_file() and not STORAGE.is_file():
                # An installation with no private dataset has an empty archive.
                # Missing half a dataset or a failed checksum is still an error.
                self._loaded = True
                return
            self._warm_thread = threading.Thread(
                target=self._warm, name="recitation-library-check", daemon=True
            )
            self._warm_thread.start()

    def _warm(self) -> None:
        try:
            self._load()
            for moshaf in sorted(self._split):
                self._reader(moshaf)
        except Exception as exc:  # the library is optional; the app works without it
            self._warm_error = "the local recordings could not be checked"
            logger.warning("Recitation library unavailable: %s", type(exc).__name__)

    # -- queries ----------------------------------------------------------------------

    def recordings(self, surah: int, ayah_count: int) -> tuple[list[Recording], list[dict]]:
        """Complete recordings of one Surah, and the Mushafs that lack it."""
        self._load()
        found: list[Recording] = []
        missing: list[dict] = []
        for moshaf in sorted(self._split, key=lambda m: tuple(float(x) for x in m.split("."))):
            meta = self._meta.get(moshaf, {})
            clips = self._clips.get((moshaf, surah), {})
            have = sorted(a for a in clips if 1 <= a <= ayah_count)
            complete = have == list(range(1, ayah_count + 1))
            if complete:
                reader = self._reader(moshaf)
                complete = all(clips[a][0] in reader.segment_indexes for a in have)
            if not complete:
                missing.append(
                    {
                        "moshaf_id": moshaf,
                        "reciter_english_name": meta.get("reciter_english_name") or "",
                    }
                )
                continue
            found.append(
                Recording(
                    moshaf_id=moshaf,
                    reciter_english_name=meta.get("reciter_english_name") or f"Mushaf {moshaf}",
                    reciter_arabic_name=meta.get("reciter_arabic_name") or "",
                    mushaf_name=meta.get("name") or "",
                    style=SPEED_LABELS.get(meta.get("recitation_speed") or "", "")
                    or (meta.get("recitation_speed") or ""),
                    madd_munfasil_counts=meta.get("madd_monfasel_len"),
                    split=self._split[moshaf],
                    ayahs=tuple((a, clips[a][0], clips[a][1]) for a in have),
                )
            )
        return found, missing

    def available_surahs(self, ayah_counts: dict[int, int]) -> dict[int, int]:
        """Surah number -> number of complete recordings whose audio is in a local shard."""
        self._load()
        out: dict[int, int] = {}
        for (moshaf, surah), clips in self._clips.items():
            count = ayah_counts.get(surah)
            if count is None or sorted(a for a in clips if a >= 1) != list(range(1, count + 1)):
                continue
            indexes = self._reader(moshaf).segment_indexes
            if all(clips[a][0] in indexes for a in range(1, count + 1)):
                out[surah] = out.get(surah, 0) + 1
        return out

    def warm_up(self, ayah_counts: dict[int, int]) -> None:  # noqa: ARG002
        """Start the one-off shard check (size and SHA-256) off the request path."""
        self.start_warm_up()

    def wav(self, moshaf: str, surah: int, ayah_count: int) -> tuple[bytes, list[float]]:
        """The whole Surah as 16 kHz mono WAV (in memory) and each Ayah's start time."""
        recs, _ = self.recordings(surah, ayah_count)
        rec = next((r for r in recs if r.moshaf_id == moshaf), None)
        if rec is None:
            raise ContentError(
                ErrorCode.PASSAGE_NOT_FOUND,
                "This recording is not available on this computer",
            )
        reader = self._reader(moshaf)
        parts, starts, t = [], [], 0
        for _, segment, _ in rec.ayahs:
            s = reader.samples(segment)
            pcm = np.clip(np.round(s * 32767), -32768, 32767).astype("<i2")
            starts.append(round(t / SAMPLE_RATE, 3))
            parts.append(pcm)
            t += pcm.size
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(np.concatenate(parts).tobytes())
        return buf.getvalue(), starts


@lru_cache(maxsize=1)
def get_recitation_library() -> RecitationLibrary:
    return RecitationLibrary()
