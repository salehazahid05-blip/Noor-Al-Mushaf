// Recitation Library (D-057): listen to expert recitations stored on this computer.
//
// Everything shown comes from the server: Surah names (D-056), the reciters and
// styles from the dataset's own metadata, and the actual audio. Nothing is
// invented here; a recording the server does not have is shown as unavailable.

import { useEffect, useMemo, useRef, useState } from "react";

import type { SurahListResponse } from "../api/contracts.ts";
import { fetchSurahs } from "../api/client.ts";
import { buildSurahPresets, type PassagePreset } from "../reader/passageModel.ts";
import { matchesSurah } from "../reader/QuranReader.tsx";

export interface LibraryRecording {
  moshaf_id: string;
  reciter_english_name: string;
  reciter_arabic_name: string;
  mushaf_name: string;
  style: string;
  madd_munfasil_counts: number | null;
  duration_s: number;
}

export interface LibrarySurah {
  surah_number: number;
  ayah_count: number;
  recordings: LibraryRecording[];
  unavailable: { moshaf_id: string; reciter_english_name: string }[];
  source_note: string;
}

/** The recording chosen as the practice reference. */
export interface ReferenceChoice {
  surah: number;
  surahLabel: string;
  recording: LibraryRecording;
}

const browserFetch = (input: string, init?: RequestInit) => fetch(input, init);

/** Progress of the server's one-off check of the local recording files. */
export interface LibraryCheck {
  ready: boolean;
  checked: number;
  total: number;
}

export const LIBRARY_POLL_MS = 2000;

/**
 * GET a library endpoint, polling while the server is still checking its recording
 * files (it answers at once with `ready: false` and progress instead of blocking).
 */
export async function pollLibrary<T extends Partial<LibraryCheck>>(
  url: string,
  signal: AbortSignal,
  onProgress: (check: LibraryCheck) => void,
  doFetch: typeof browserFetch = browserFetch,
  wait: (ms: number) => Promise<void> = (ms) => new Promise((r) => setTimeout(r, ms)),
): Promise<T> {
  for (;;) {
    const r = await doFetch(url, { signal });
    if (!r.ok) throw new Error(String(r.status));
    const j = (await r.json()) as T;
    if (j.ready !== false) return j;
    onProgress({ ready: false, checked: j.checked ?? 0, total: j.total ?? 0 });
    await wait(LIBRARY_POLL_MS);
    if (signal.aborted) throw new DOMException("aborted", "AbortError");
  }
}

/** Plain-language text for the check in progress. */
export function checkText(check: LibraryCheck | null): string {
  if (check === null || check.total === 0) return "Checking the recordings stored on this computer…";
  return `Checking the recordings stored on this computer (${check.checked} of ${check.total} files)…`;
}

export function formatClock(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

/** The Ayah playing at `t` seconds, from the server's Ayah start times. */
export function ayahAt(starts: readonly number[], t: number): number | null {
  if (starts.length === 0) return null;
  let ayah = 1;
  for (let i = 0; i < starts.length; i += 1) if (t >= starts[i]) ayah = i + 1;
  return ayah;
}

type AudioState =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "ready"; url: string; starts: number[] }
  | { kind: "error"; message: string };

/** Plays one real recording. Audio is fetched from this app's server and kept in memory. */
export function ReferencePlayer({ choice, compact = false }: { choice: ReferenceChoice; compact?: boolean }) {
  const [audio, setAudio] = useState<AudioState>({ kind: "idle" });
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const el = useRef<HTMLAudioElement | null>(null);
  const key = `${choice.surah}/${choice.recording.moshaf_id}`;

  useEffect(() => {
    setAudio({ kind: "idle" });
    setTime(0);
    setPlaying(false);
  }, [key]);
  useEffect(
    () => () => {
      if (audio.kind === "ready") URL.revokeObjectURL(audio.url);
    },
    [audio],
  );

  const load = async (): Promise<void> => {
    setAudio({ kind: "loading" });
    try {
      const res = await browserFetch(
        `/api/v1/library/surahs/${choice.surah}/recordings/${choice.recording.moshaf_id}/audio`,
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const starts = (res.headers.get("X-Ayah-Starts") ?? "")
        .split(",")
        .filter((x) => x !== "")
        .map(Number);
      const blob = await res.blob();
      setAudio({ kind: "ready", url: URL.createObjectURL(blob), starts });
    } catch {
      setAudio({ kind: "error", message: "This recording could not be loaded from the server." });
    }
  };

  const stop = () => {
    if (!el.current) return;
    el.current.pause();
    el.current.currentTime = 0;
  };
  const ayah = audio.kind === "ready" ? ayahAt(audio.starts, time) : null;

  return (
    <div className={compact ? "ref-player is-compact" : "ref-player"} data-reference={key}>
      <div className="ref-player-head">
        <div>
          <p className="ref-player-reciter">{choice.recording.reciter_english_name}</p>
          <p className="ref-player-meta">
            {choice.surahLabel}
            {choice.recording.style ? ` · ${choice.recording.style}` : ""} · {formatClock(choice.recording.duration_s)}
          </p>
        </div>
        {choice.recording.reciter_arabic_name ? (
          <span className="ref-player-ar" lang="ar" dir="rtl">
            {choice.recording.reciter_arabic_name}
          </span>
        ) : null}
      </div>
      {audio.kind === "idle" ? (
        <button type="button" className="btn btn-primary" onClick={() => void load()}>
          Play recording
        </button>
      ) : null}
      {audio.kind === "loading" ? <p className="ref-player-status">Loading the recording from this computer…</p> : null}
      {audio.kind === "error" ? (
        <p className="ref-player-status is-error" role="alert">
          {audio.message}{" "}
          <button type="button" className="btn btn-small" onClick={() => void load()}>
            Try again
          </button>
        </p>
      ) : null}
      {audio.kind === "ready" ? (
        <>
          <audio
            ref={el}
            src={audio.url}
            controls
            autoPlay
            preload="auto"
            onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
            onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onEnded={() => setPlaying(false)}
          />
          <div className="ref-player-row">
            <button
              type="button"
              className="btn btn-small"
              onClick={() => (playing ? el.current?.pause() : void el.current?.play())}
            >
              {playing ? "Pause" : time > 0 ? "Resume" : "Play"}
            </button>
            <button type="button" className="btn btn-small" onClick={stop}>
              Stop
            </button>
            <span className="ref-player-pos" aria-live="off">
              {formatClock(time)} / {formatClock(duration)}
              {ayah !== null ? ` · Ayah ${ayah} of ${audio.starts.length}` : ""}
            </span>
          </div>
        </>
      ) : null}
    </div>
  );
}

export interface RecitationLibraryProps {
  reference: ReferenceChoice | null;
  onUseReference(choice: ReferenceChoice): void;
  onPractise(passageId: string): void;
}

export default function RecitationLibrary({ reference, onUseReference, onPractise }: RecitationLibraryProps) {
  const [list, setList] = useState<SurahListResponse | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [available, setAvailable] = useState<Map<number, number> | null>(null);
  const [note, setNote] = useState<string>("");
  const [query, setQuery] = useState("");
  const [surah, setSurah] = useState<number | null>(reference?.surah ?? null);
  const [detail, setDetail] = useState<{ kind: "loading" } | { kind: "ok"; data: LibrarySurah } | { kind: "error"; message: string } | null>(null);
  const [playing, setPlaying] = useState<ReferenceChoice | null>(reference);
  const [check, setCheck] = useState<LibraryCheck | null>(null);
  const [listFailed, setListFailed] = useState(false);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const ac = new AbortController();
    fetchSurahs(browserFetch, ac.signal)
      .then(setList)
      .catch(() => setListError("The Surah list could not be loaded. Check that the server is running."));
    return () => ac.abort();
  }, []);

  useEffect(() => {
    const ac = new AbortController();
    setListFailed(false);
    pollLibrary<{ surahs: { surah_number: number; recordings: number }[]; source_note: string } & Partial<LibraryCheck>>(
      "/api/v1/library/surahs",
      ac.signal,
      setCheck,
    )
      .then((j) => {
        setCheck(null);
        setAvailable(new Map(j.surahs.map((s) => [s.surah_number, s.recordings])));
        setNote(j.source_note);
      })
      .catch((e: unknown) => {
        if (!(e instanceof DOMException)) setListFailed(true);
      });
    return () => ac.abort();
  }, [retry]);

  useEffect(() => {
    if (surah === null) return;
    const ac = new AbortController();
    setDetail({ kind: "loading" });
    pollLibrary<LibrarySurah & Partial<LibraryCheck>>(`/api/v1/library/surahs/${surah}`, ac.signal, setCheck)
      .then((data) => setDetail({ kind: "ok", data }))
      .catch((e: unknown) => {
        if (!(e instanceof DOMException)) setDetail({ kind: "error", message: "Recordings could not be loaded from the server." });
      });
    return () => ac.abort();
  }, [surah, retry]);

  const presets = useMemo(() => (list ? buildSurahPresets(list.surahs) : []), [list]);
  const shown = presets.filter((p) => matchesSurah(p, query));
  const current: PassagePreset | undefined = presets.find((p) => p.surahNumbers[0] === surah);

  if (available?.size === 0 && !listFailed) {
    return <p className="muted" role="status">No local Muaalem recordings installed. Use the Qari player above to listen online.</p>;
  }

  return (
    <div className="library">
      <section className="card library-surahs" aria-label="Choose a Surah">
        <div className="card-head">
          <h2>Choose a Surah</h2>
        </div>
        <div className="library-quick" role="group" aria-label="Quick choices">
          <button type="button" className="chip" onClick={() => setQuery("")}>
            All Surahs
          </button>
          <button type="button" className="chip" onClick={() => setQuery("Juz 30")}>
            Juz 30
          </button>
        </div>
        <label className="surah-search">
          <span>Find a Surah</span>
          <input
            type="search"
            placeholder="Name or number, e.g. 81 or Takwir"
            value={query === "Juz 30" ? "" : query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        {listError ? <p className="ref-player-status is-error">{listError}</p> : null}
        {list === null && listError === null ? <p className="muted">Loading Surahs…</p> : null}
        {available === null && !listFailed ? (
          <p className="muted library-check" role="status">
            {checkText(check)} This happens once after the server starts.
          </p>
        ) : null}
        {listFailed ? (
          <p className="ref-player-status is-error">
            The recordings could not be checked. Check that the server is running.{" "}
            <button type="button" className="btn btn-ghost" onClick={() => setRetry((n) => n + 1)}>
              Try again
            </button>
          </p>
        ) : null}
        <ul className="surah-browser-list library-list">
          {(query === "Juz 30" ? presets.filter((p) => p.surahNumbers[0] >= 78) : shown).map((p) => {
            const n = p.surahNumbers[0];
            const count = available?.get(n) ?? 0;
            return (
              <li key={p.key}>
                <button
                  type="button"
                  className={n === surah ? "surah-row is-selected" : "surah-row"}
                  aria-pressed={n === surah}
                  data-library-surah={n}
                  onClick={() => setSurah(n)}
                >
                  <span className="surah-row-num">{n}</span>
                  <span className="surah-row-names">
                    <span className="surah-row-name">{p.label.replace(/^Surah \d+ · /, "")}</span>
                    <span className="surah-row-meta">
                      {available === null
                        ? listFailed
                          ? "Recordings not checked"
                          : "Checking…"
                        : count > 0
                          ? `${count} recording${count === 1 ? "" : "s"}`
                          : "No recording on this computer"}
                    </span>
                  </span>
                  {p.nameArabic ? (
                    <span className="surah-row-ar" lang="ar" dir="rtl">
                      {p.nameArabic}
                    </span>
                  ) : null}
                </button>
              </li>
            );
          })}
        </ul>
      </section>

      <section className="card library-detail" aria-live="polite">
        {surah === null ? (
          <div className="empty-state">
            <h2>Listen to a recitation</h2>
            <p>Choose a Surah to see the reciters whose recordings are stored on this computer.</p>
          </div>
        ) : (
          <>
            <div className="card-head">
              <div>
                <h2>{current?.label ?? `Surah ${surah}`}</h2>
                <p className="muted">
                  {current?.nameEnglish ? `${current.nameEnglish} · ` : ""}
                  {current?.ayahCount ?? ""} Ayahs
                </p>
              </div>
              {current?.nameArabic ? (
                <span className="library-title-ar" lang="ar" dir="rtl">
                  {current.nameArabic}
                </span>
              ) : null}
            </div>
            {detail?.kind === "loading" ? <p className="muted">{checkText(check)}</p> : null}
            {detail?.kind === "error" ? (
              <p className="ref-player-status is-error">
                {detail.message}{" "}
                <button type="button" className="btn btn-ghost" onClick={() => setRetry((n) => n + 1)}>
                  Try again
                </button>
              </p>
            ) : null}
            {detail?.kind === "ok" ? (
              <>
                {detail.data.recordings.length === 0 ? (
                  <div className="notice">
                    No recording of this Surah is stored on this computer. Only part of the dataset is kept
                    locally (mainly Juz 30), so most Surahs outside Juz 30 have no recording here.
                  </div>
                ) : null}
                <ul className="reciter-list">
                  {detail.data.recordings.map((r) => {
                    const choice: ReferenceChoice = { surah, surahLabel: current?.label ?? `Surah ${surah}`, recording: r };
                    const isRef = reference?.surah === surah && reference.recording.moshaf_id === r.moshaf_id;
                    const isPlaying = playing?.surah === surah && playing.recording.moshaf_id === r.moshaf_id;
                    return (
                      <li key={r.moshaf_id} className={isPlaying ? "reciter is-open" : "reciter"}>
                        <div className="reciter-head">
                          <div>
                            <p className="reciter-name">{r.reciter_english_name}</p>
                            <p className="reciter-meta">
                              {[r.style, r.madd_munfasil_counts ? `madd munfasil ${r.madd_munfasil_counts} counts` : null, formatClock(r.duration_s)]
                                .filter(Boolean)
                                .join(" · ")}
                            </p>
                          </div>
                          <span className="reciter-ar" lang="ar" dir="rtl">
                            {r.reciter_arabic_name}
                          </span>
                        </div>
                        <div className="reciter-actions">
                          <button type="button" className="btn btn-small" onClick={() => setPlaying(choice)} aria-pressed={isPlaying}>
                            {isPlaying ? "Player open" : "Listen"}
                          </button>
                          <button
                            type="button"
                            className={isRef ? "btn btn-small is-active" : "btn btn-small"}
                            onClick={() => onUseReference(choice)}
                            aria-pressed={isRef}
                          >
                            {isRef ? "Practice reference ✓" : "Use for practice"}
                          </button>
                        </div>
                        {isPlaying ? <ReferencePlayer choice={choice} /> : null}
                      </li>
                    );
                  })}
                </ul>
                {detail.data.unavailable.length > 0 ? (
                  <p className="muted small">
                    Not on this computer for this Surah:{" "}
                    {detail.data.unavailable.map((u) => u.reciter_english_name || `Mushaf ${u.moshaf_id}`).join(", ")}.
                  </p>
                ) : null}
                {current?.recitable ? (
                  <button type="button" className="btn btn-primary" onClick={() => current && onPractise(current.passageId)}>
                    Practise this Surah in Live Recitation
                  </button>
                ) : (
                  <p className="muted small">Live recitation supports Al-Fatiha and Juz 30 only.</p>
                )}
                <p className="muted small library-source">{note || detail.data.source_note}</p>
              </>
            ) : null}
          </>
        )}
      </section>
    </div>
  );
}
