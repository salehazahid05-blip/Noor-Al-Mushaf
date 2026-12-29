"""Parser and integrity verifier for the Tanzil Uthmani Quran source file."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

EXPECTED_SHA256 = "aa0bf9278a177a12e6d9bef621ce37a1d24fa35168b5ae9c13ebcbe01e3686cf"
EXPECTED_SURAH_COUNT = 114
EXPECTED_AYAH_COUNT = 6236
EXPECTED_FIRST_AYAH_ID = "1:1"
EXPECTED_LAST_AYAH_ID = "114:6"
EXPECTED_FATIHA_AYAH_COUNT = 7
EXPECTED_BAQARAH_AYAH_COUNT = 286

CANDIDATE_FILENAMES: tuple[str, ...] = (
    "tanzil_uthmani_v1.1.txt",
    "tanzil_uthmani_v1.1.txt.txt",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_QURAN_DIR = PROJECT_ROOT / "data" / "raw" / "quran"


@dataclass(frozen=True, slots=True)
class AyahRecord:
    """Single Quran Ayah parsed from the Tanzil pipe-separated source."""

    surah: int
    ayah: int
    ayah_id: str
    text: str


@dataclass(frozen=True, slots=True)
class QuranVerificationSummary:
    """Summary of source file integrity and structural validation checks."""

    source_path: Path
    sha256: str
    surah_count: int
    ayah_count: int
    first_ayah_id: str
    last_ayah_id: str
    fatiha_ayah_count: int
    baqarah_ayah_count: int


def discover_source_file(raw_dir: Path | None = None) -> Path:
    """Locate the Tanzil Quran source file under ``raw_dir`` without renaming it."""
    search_dir = DEFAULT_RAW_QURAN_DIR if raw_dir is None else Path(raw_dir)
    if raw_dir is None and not any((search_dir / n).is_file() for n in CANDIDATE_FILENAMES):
        # The verified text is tracked at the project root on a fresh checkout.
        search_dir = PROJECT_ROOT
    if not search_dir.exists():
        raise FileNotFoundError(f"Quran raw data directory does not exist: {search_dir}")

    for filename in CANDIDATE_FILENAMES:
        candidate = search_dir / filename
        if candidate.is_file():
            return candidate

    expected = ", ".join(CANDIDATE_FILENAMES)
    raise FileNotFoundError(
        f"No Tanzil Quran source file found in {search_dir} (expected one of: {expected})"
    )


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``file_path``."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source_checksum(
    file_path: Path,
    expected_sha256: str = EXPECTED_SHA256,
) -> str:
    """Verify that ``file_path`` matches ``expected_sha256`` and return the digest."""
    actual = compute_sha256(file_path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {file_path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def parse_quran_lines(lines: Iterable[str]) -> list[AyahRecord]:
    """Parse ``surah|ayah|text`` lines, skipping blanks and comments verbatim."""
    records: list[AyahRecord] = []

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\r\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        parts = line.split("|")
        if len(parts) != 3:
            raise ValueError(
                f"Malformed line {line_number}: expected 3 pipe-separated fields, got {len(parts)}"
            )

        surah_raw, ayah_raw, text = parts
        try:
            surah = int(surah_raw)
            ayah = int(ayah_raw)
        except ValueError as exc:
            raise ValueError(
                f"Invalid surah/ayah integer on line {line_number}: {surah_raw!r}|{ayah_raw!r}"
            ) from exc

        if surah < 1 or ayah < 1:
            raise ValueError(
                f"Surah and ayah numbers must be positive on line {line_number}: {surah}:{ayah}"
            )

        if not text:
            raise ValueError(f"Empty Ayah text on line {line_number} for {surah}:{ayah}")

        records.append(
            AyahRecord(
                surah=surah,
                ayah=ayah,
                ayah_id=f"{surah}:{ayah}",
                text=text,
            )
        )

    return records


def validate_ayah_records(records: Sequence[AyahRecord]) -> dict[int, int]:
    """Validate Surah/Ayah counts, sequential numbering, and boundary Ayahs."""
    if not records:
        raise ValueError("No Ayah records were parsed from the source file")

    surah_ayah_counts: dict[int, int] = {}
    expected_surah = 1
    expected_ayah = 1

    for record in records:
        if record.ayah_id != f"{record.surah}:{record.ayah}":
            raise ValueError(
                f"Inconsistent Ayah ID {record.ayah_id!r} for {record.surah}:{record.ayah}"
            )

        if record.surah == expected_surah:
            if record.ayah != expected_ayah:
                raise ValueError(
                    f"Non-sequential Ayah in Surah {record.surah}: "
                    f"expected {expected_ayah}, got {record.ayah}"
                )
            surah_ayah_counts[record.surah] = record.ayah
            expected_ayah += 1
        elif record.surah == expected_surah + 1:
            if record.ayah != 1:
                raise ValueError(
                    f"Surah {record.surah} must start at Ayah 1, got {record.ayah}"
                )
            expected_surah = record.surah
            surah_ayah_counts[record.surah] = 1
            expected_ayah = 2
        else:
            raise ValueError(
                f"Out-of-order Surah {record.surah} (expected {expected_surah} or {expected_surah + 1})"
            )

    surah_count = len(surah_ayah_counts)
    if surah_count != EXPECTED_SURAH_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SURAH_COUNT} Surahs, found {surah_count}"
        )

    ayah_count = len(records)
    if ayah_count != EXPECTED_AYAH_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_AYAH_COUNT} Ayahs, found {ayah_count}"
        )

    first_ayah_id = records[0].ayah_id
    if first_ayah_id != EXPECTED_FIRST_AYAH_ID:
        raise ValueError(
            f"Expected first Ayah ID {EXPECTED_FIRST_AYAH_ID}, got {first_ayah_id}"
        )

    last_ayah_id = records[-1].ayah_id
    if last_ayah_id != EXPECTED_LAST_AYAH_ID:
        raise ValueError(
            f"Expected last Ayah ID {EXPECTED_LAST_AYAH_ID}, got {last_ayah_id}"
        )

    fatiha_count = surah_ayah_counts.get(1, 0)
    if fatiha_count != EXPECTED_FATIHA_AYAH_COUNT:
        raise ValueError(
            f"Expected Al-Fatiha (Surah 1) to have {EXPECTED_FATIHA_AYAH_COUNT} Ayahs, "
            f"got {fatiha_count}"
        )

    baqarah_count = surah_ayah_counts.get(2, 0)
    if baqarah_count != EXPECTED_BAQARAH_AYAH_COUNT:
        raise ValueError(
            f"Expected Al-Baqarah (Surah 2) to have {EXPECTED_BAQARAH_AYAH_COUNT} Ayahs, "
            f"got {baqarah_count}"
        )

    return surah_ayah_counts


def parse_quran_file(
    source_path: Path | None = None,
    *,
    verify_checksum: bool = True,
    expected_sha256: str = EXPECTED_SHA256,
) -> tuple[list[AyahRecord], QuranVerificationSummary]:
    """Read, verify, and parse the Tanzil Quran source file using UTF-8."""
    resolved_path = discover_source_file() if source_path is None else Path(source_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Quran source file does not exist: {resolved_path}")

    sha256 = (
        verify_source_checksum(resolved_path, expected_sha256=expected_sha256)
        if verify_checksum
        else compute_sha256(resolved_path)
    )

    with resolved_path.open("r", encoding="utf-8") as handle:
        records = parse_quran_lines(handle)

    surah_counts = validate_ayah_records(records)
    summary = QuranVerificationSummary(
        source_path=resolved_path,
        sha256=sha256,
        surah_count=len(surah_counts),
        ayah_count=len(records),
        first_ayah_id=records[0].ayah_id,
        last_ayah_id=records[-1].ayah_id,
        fatiha_ayah_count=surah_counts[1],
        baqarah_ayah_count=surah_counts[2],
    )
    return records, summary


def main() -> int:
    """Run source discovery, SHA-256 verification, parsing, and structural checks."""
    records, summary = parse_quran_file()
    print(f"Source file: {summary.source_path}")
    print(f"SHA-256 verified: {summary.sha256}")
    print(f"Surahs: {summary.surah_count}")
    print(f"Ayahs: {summary.ayah_count}")
    print(f"First Ayah ID: {summary.first_ayah_id}")
    print(f"Last Ayah ID: {summary.last_ayah_id}")
    print(f"Al-Fatiha (1) Ayahs: {summary.fatiha_ayah_count}")
    print(f"Al-Baqarah (2) Ayahs: {summary.baqarah_ayah_count}")
    print(f"First Ayah text ({records[0].ayah_id}): {records[0].text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
