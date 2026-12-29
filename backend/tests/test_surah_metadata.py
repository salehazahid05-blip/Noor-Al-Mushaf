"""D-056: Surah names are served only from checked metadata."""

from pathlib import Path

from backend.app.services.surah_metadata import (
    METADATA_PATH,
    load_surah_names,
    parse_metadata,
)
from ml.data.quran_parser import parse_quran_file, validate_ayah_records


def _counts() -> dict[int, int]:
    records, _ = parse_quran_file()
    return dict(validate_ayah_records(records))


def test_names_load_and_match_the_canonical_ayah_counts() -> None:
    counts = _counts()
    names = load_surah_names(counts)
    assert sorted(names) == list(range(1, 115))
    assert all(names[n].ayah_count == counts[n] for n in counts)


def test_parser_reads_114_rows_in_order() -> None:
    rows = parse_metadata(METADATA_PATH.read_text(encoding="utf-8"))
    assert [r.surah_number for r in rows] == list(range(1, 115))
    assert rows[0].ayah_count == 7 and rows[-1].ayah_count == 6


def test_a_changed_file_serves_no_names(tmp_path: Path) -> None:
    changed = tmp_path / "quran-data.js"
    changed.write_bytes(METADATA_PATH.read_bytes() + b"\n")
    assert load_surah_names(_counts(), changed) == {}


def test_a_missing_file_serves_no_names(tmp_path: Path) -> None:
    assert load_surah_names(_counts(), tmp_path / "missing.js") == {}


def test_counts_that_disagree_serve_no_names() -> None:
    counts = _counts()
    counts[2] = counts[2] + 1
    assert load_surah_names(counts) == {}
