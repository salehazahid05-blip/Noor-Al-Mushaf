"""Single-Surah selection: every Surah the API flags as in scope loads whole.

The frontend builds each choice as ``N:1-N:<ayah_count>`` from API-10. This
checks against the real A2 endpoints (frozen corpus) that each such passage
loads with every Ayah from 1 to the last, and that out-of-scope Surahs are
refused, so the selector never offers something the API cannot serve.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_every_in_scope_surah_loads_completely() -> None:
    surahs = client.get("/api/v1/surahs").json()["surahs"]
    in_scope = [s for s in surahs if s["in_mvp_scope"]]
    assert [s["surah_number"] for s in in_scope] == [1, *range(78, 115)]
    for s in in_scope:
        n, count = s["surah_number"], s["ayah_count"]
        response = client.get(f"/api/v1/passages/{n}:1-{n}:{count}")
        assert response.status_code == 200, (n, response.text)
        body = response.json()
        assert body["passage_id"] == f"{n}:1-{n}:{count}"
        assert [a["ayah_id"] for a in body["ayahs"]] == [f"{n}:{i}" for i in range(1, count + 1)]
        assert body["total_ayahs"] == count
        assert [w["passage_word_index"] for w in body["words"]] == list(range(body["total_words"]))
        assert all(w["surah_number"] == n for w in body["words"])


def test_every_surah_can_be_read_whole_d056() -> None:
    """D-056: all 114 Surahs can be read; text is the verbatim canonical text."""
    surahs = {s["surah_number"]: s for s in client.get("/api/v1/surahs").json()["surahs"]}
    assert sorted(surahs) == list(range(1, 115))
    for n, s in surahs.items():
        count = s["ayah_count"]
        response = client.get(f"/api/v1/passages/{n}:1-{n}:{count}")
        assert response.status_code == 200, (n, response.text)
        body = response.json()
        assert body["total_ayahs"] == count
        assert [a["ayah_id"] for a in body["ayahs"]] == [f"{n}:{i}" for i in range(1, count + 1)]
        for w in body["words"]:
            ayah = body["ayahs"][w["ayah_number"] - 1]
            assert ayah["display_text"][w["start_offset"] : w["end_offset"]] == w["display_text"]


def test_out_of_scope_surahs_are_readable_but_cannot_be_recited_d056() -> None:
    surahs = {s["surah_number"]: s for s in client.get("/api/v1/surahs").json()["surahs"]}
    for n in (2, 36, 77):
        count = surahs[n]["ayah_count"]
        assert client.get(f"/api/v1/passages/{n}:1-{n}:{count}").status_code == 200
        response = client.post(
            "/api/v1/recitation/sessions", json={"passage_id": f"{n}:1-{n}:{count}"}
        )
        assert response.status_code == 422
        assert response.json()["error_code"] == "OUT_OF_MVP_SCOPE"


def test_ranges_across_out_of_scope_surahs_are_refused() -> None:
    for pid in ("2:1-3:5", "1:1-78:1", "77:50-78:1"):
        response = client.get(f"/api/v1/passages/{pid}")
        assert response.status_code == 422
        assert response.json()["error_code"] == "OUT_OF_MVP_SCOPE"


def test_surah_names_come_from_checked_metadata() -> None:
    body = client.get("/api/v1/surahs").json()
    by_n = {s["surah_number"]: s for s in body["surahs"]}
    if body["name_source"]["name"] == "Quran JSON":
        assert body["name_source"] == {
            "name": "Quran JSON",
            "version": "3.1.2",
            "licence": "CC BY-SA 4.0",
        }
        assert by_n[1]["name_transliterated"] == "Al-Fatihah"
        assert by_n[1]["name_english"] == "The Opener"
        assert by_n[112]["name_transliterated"] == "Al-Ikhlas"
    else:
        assert body["name_source"] == {
            "name": "Tanzil Quran Metadata",
            "version": "1.0",
            "licence": "CC BY 3.0",
        }
        assert by_n[1]["name_transliterated"] == "Al-Faatiha"
        assert by_n[1]["name_english"] == "The Opening"
        assert by_n[112]["name_transliterated"] == "Al-Ikhlaas"
    assert by_n[114]["name_english"] == "Mankind"
    assert all(
        s["name_arabic"] and s["revelation_place"] in ("Meccan", "Medinan") for s in by_n.values()
    )
