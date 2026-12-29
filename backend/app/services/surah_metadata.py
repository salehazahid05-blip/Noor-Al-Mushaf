"""Verified Surah labels. Prefer Tanzil, with Quran JSON for clean installations.

The canonical Tanzil text contains no Surah names. Names come from Tanzil's own
metadata file ``quran-data.js`` (version 1.0, Creative Commons Attribution 3.0),
kept verbatim at ``data/raw/quran/tanzil-quran-data-1.0.js``. The file is
checked before use:

- its SHA-256 must equal ``EXPECTED_SHA256``;
- it must list exactly 114 Surahs;
- every Surah's Ayah count must equal the count verified from the canonical text.

If any check fails, no names are served (the Surah list still works, without
names). Names are display labels only: they never touch the canonical text,
word IDs or matching.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from backend.app.core.config import ROOT_DIR

logger = logging.getLogger(__name__)

TANZIL_PATH = ROOT_DIR / "data" / "raw" / "quran" / "tanzil-quran-data-1.0.js"
EXPECTED_SHA256 = "9e9930c592aaa34b5c7a79ff4e99ffdc782263a266090bfe2c49e4ed4bac4ca4"
BUNDLED_PATH = ROOT_DIR / "backend/app/resources/chapters.json"
BUNDLED_SHA256 = "e942ba6b3bf3cc65a04b75580b98756f6d2e846ce598cc12d4cea61c18f42726"
METADATA_PATH = TANZIL_PATH if TANZIL_PATH.is_file() else BUNDLED_PATH
if METADATA_PATH == TANZIL_PATH:
    SOURCE_NAME, SOURCE_VERSION, SOURCE_LICENCE = "Tanzil Quran Metadata", "1.0", "CC BY 3.0"
else:
    SOURCE_NAME, SOURCE_VERSION, SOURCE_LICENCE = "Quran JSON", "3.1.2", "CC BY-SA 4.0"

_ROW = re.compile(
    r"\[(\d+), (\d+), (\d+), (\d+), '([^']*)', \"([^\"]*)\", '((?:[^'\\]|\\.)*)', '(\w+)'\]"
)


@dataclass(frozen=True, slots=True)
class SurahName:
    surah_number: int
    ayah_count: int
    name_arabic: str
    name_transliterated: str
    name_english: str
    revelation_place: str  # "Meccan" or "Medinan", as the metadata gives it


def parse_metadata(text: str) -> list[SurahName]:
    """Parse the 114 rows of either supported metadata format, without executing JS."""
    if text.lstrip().startswith("{"):
        return [
            SurahName(number, count, arabic, latin, english, place.capitalize())
            for number, arabic, latin, place, count, english in json.loads(text)["chapters"]
        ]
    start = text.index("QuranData.Sura = [")
    block = text[start : text.index("];", start)]
    names = []
    for number, row in enumerate(_ROW.findall(block), start=1):
        names.append(
            SurahName(
                surah_number=number,
                ayah_count=int(row[1]),
                name_arabic=row[4],
                name_transliterated=row[5],
                name_english=row[6].replace("\\'", "'"),
                revelation_place=row[7],
            )
        )
    return names


def load_surah_names(
    verified_counts: dict[int, int], path: Path = METADATA_PATH
) -> dict[int, SurahName]:
    """Checked names by Surah number, or an empty map if any check fails."""
    try:
        raw = path.read_bytes()
    except OSError:
        logger.warning("Surah metadata file is missing; Surah names are not served")
        return {}
    expected = BUNDLED_SHA256 if path == BUNDLED_PATH else EXPECTED_SHA256
    if hashlib.sha256(raw).hexdigest() != expected:
        logger.warning("Surah metadata checksum mismatch; Surah names are not served")
        return {}
    try:
        names = parse_metadata(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        logger.warning("Surah metadata could not be parsed; Surah names are not served")
        return {}
    by_number = {n.surah_number: n for n in names}
    if len(names) != 114 or any(
        by_number.get(s) is None or by_number[s].ayah_count != c for s, c in verified_counts.items()
    ):
        logger.warning("Surah metadata disagrees with the canonical text; names are not served")
        return {}
    return by_number
