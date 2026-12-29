import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from "react";

import type { PassageId } from "./api/contracts.ts";
import MicCapturePanel from "./audio/MicCapturePanel.tsx";
import "./audio/audio.css";
import RecitationLibrary, { ReferencePlayer, type ReferenceChoice } from "./library/RecitationLibrary.tsx";
import { InputLevel } from "./live/LiveExtras.tsx";
import { AL_FATIHA_SURAH, JUZ_30_FIRST_SURAH, JUZ_30_LAST_SURAH } from "./reader/passageModel.ts";
import QuranReader, { type OpenRequest, type SavedPosition } from "./reader/QuranReader.tsx";
import "./reader/reader.css";
import { trackingSummary } from "./recitation/liveHighlight.ts";
import RecitationPanel from "./recitation/RecitationPanel.tsx";
import { initialSnapshot, type RecitationSnapshot } from "./recitation/recitationController.ts";
import "./recitation/recitation.css";
import { browserStore, displayAttributes, TEXT_SIZES, TEXT_SIZE_LABELS } from "./settings/displayPreferences.ts";
import SettingsPanel, { type SettingsActions } from "./settings/SettingsPanel.tsx";
import { StorageController, type StorageSnapshot } from "./settings/storageController.ts";
import { savePointFor } from "./settings/savePoint.ts";
import "./settings/settings.css";
import { AppShell, Icon, ThemeSwitcher } from "./shell/AppShell.tsx";
import {
  Card,
  Dashboard,
  LiveStatusCard,
  ProgressPage,
  TajweedPage,
  WordInspector,
  type SelectedWord,
} from "./shell/pages.tsx";
import {
  addSession,
  loadTheme,
  parseRoute,
  recordingState,
  resolveTheme,
  routeHash,
  saveTheme,
  sessionRecord,
  type Route,
  type SessionRecord,
  type ThemeChoice,
} from "./shell/shellModel.ts";
import "./theme/theme.css";
import { Practice, ReferenceAyah } from "./reader/Practice.tsx";
import type { QARIS } from "./reader/studyTools.ts";
import { previewOffset } from "./reader/wordGuide.ts";
import { Lookup } from "./reader/Lookup.tsx";
import "./theme/study.css";
import "./theme/guide.css";
import { Landing } from "./shell/Landing.tsx";
import "./theme/workspace.css";
import "./theme/landing.css";

const browserHttp = (input: string, init?: RequestInit) => fetch(input, init);
const hasWindow = typeof window !== "undefined";

/** Read a rendered word span (the reader's own data attributes; nothing is computed). */
/** Live recitation scope (D-003): every Surah in the passage is Al-Fatiha or in Juz 30. */
export function isRecitablePassage(passageId: string | null): boolean {
  const m = passageId ? /^(\d+):\d+-(\d+):\d+$/.exec(passageId) : null;
  if (!m) return false;
  for (let s = Number(m[1]); s <= Number(m[2]); s += 1) {
    if (s !== AL_FATIHA_SURAH && (s < JUZ_30_FIRST_SURAH || s > JUZ_30_LAST_SURAH)) return false;
  }
  return true;
}

/** Surahs a passage ID covers. */
function passageSurahs(passageId: string | null): number[] {
  const m = passageId ? /^(\d+):\d+-(\d+):\d+$/.exec(passageId) : null;
  if (!m) return [];
  return Array.from({ length: Number(m[2]) - Number(m[1]) + 1 }, (_, i) => Number(m[1]) + i);
}

function wordFromElement(el: Element | null): SelectedWord | null {
  const span = el?.closest?.(".word[data-word-id]");
  const passage = span?.closest(".passage[data-passage-id]");
  if (!span || !passage) return null;
  return {
    passageId: passage.getAttribute("data-passage-id") ?? "",
    wordId: span.getAttribute("data-word-id") ?? "",
    position: Number(span.getAttribute("data-passage-word-index")),
    text: span.textContent ?? "",
  };
}

export default function App() {
  // -- routing (hash) and shell state ---------------------------------------------------
  const atEntrance = () => hasWindow && ["", "#/", "#/welcome"].includes(window.location.hash);
  const [welcome, setWelcome] = useState(atEntrance);
  const [route, setRoute] = useState<Route>(() => (hasWindow ? parseRoute(window.location.hash) : "dashboard"));
  useEffect(() => {
    const onHash = () => {
      if (window.location.hash === "#main-content") return;
      setWelcome(atEntrance());
      setRoute(parseRoute(window.location.hash));
      setDrawerOpen(false);
      window.scrollTo({top:0, behavior:"instant"});
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const navigate = useCallback((r: Route) => {
    setWelcome(false);
    setRoute(r);
    if (hasWindow && window.location.hash !== routeHash(r)) window.location.hash = routeHash(r);
  }, []);
  const [studyRef, setStudyRef] = useState(() => hasWindow ? window.location.hash.split("/")[2] ?? "" : "");
  useEffect(() => {
    const update = () => setStudyRef(window.location.hash.split("/")[2] ?? "");
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  const [collapsed, setCollapsed] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  useEffect(() => {
    if (route !== "reader" && route !== "live") setFocusMode(false);
  }, [route]);
  useEffect(() => {
    if (!focusMode) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setFocusMode(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [focusMode]);

  // -- theme (local to this browser only) ------------------------------------------------
  const [theme, setTheme] = useState<ThemeChoice>(() => loadTheme(browserStore()));
  const [systemDark, setSystemDark] = useState(
    () => hasWindow && typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches,
  );
  useEffect(() => {
    if (!hasWindow || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => setSystemDark(mq.matches);
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);
  const resolved = resolveTheme(theme, systemDark);
  useEffect(() => {
    document.documentElement.dataset.theme = resolved;
  }, [resolved]);
  const chooseTheme = (t: ThemeChoice) => {
    setTheme(t);
    saveTheme(browserStore(), t);
  };

  // -- recitation (unchanged A6-A8 wiring) ------------------------------------------------
  const [passageId, setPassageId] = useState<PassageId | null>(null);
  const [snapshot, setSnapshot] = useState<RecitationSnapshot>(initialSnapshot);
  // A passage change ends the session (RecitationPanel) and retires it here, so its
  // old highlight never reappears, even if the same passage is chosen again.
  const snapshotRef = useRef(snapshot);
  snapshotRef.current = snapshot;
  const [retiredSessionId, setRetiredSessionId] = useState<string | null>(null);
  useEffect(() => {
    setRetiredSessionId(snapshotRef.current.session?.session_id ?? null);
  }, [passageId]);
  // A8: the confirmed word of a session for the passage on screen (null otherwise).
  const tracking = useMemo(
    () => trackingSummary(snapshot, passageId, retiredSessionId),
    [snapshot, passageId, retiredSessionId],
  );
  const recording = useMemo(() => recordingState(snapshot), [snapshot]);
  const testMode = snapshot.session?.provider.kind === "SCRIPTED";
  const realAsr = snapshot.session?.provider.kind === "TEMPORARY_BASELINE";
  // The confirmed word's canonical text, read from the reader's own rendering.
  const confirmedWordId = tracking?.highlight?.wordId ?? null;
  const anchor = tracking?.highlight?.position ?? -1;
  const interim = tracking && snapshot.phase==="recording" && snapshot.latestStatus!=="OFF_PASSAGE"
    ? snapshot.lastUpdate?.interim_text : null;
  useEffect(() => {
    if (route!=="live" || !passageId || !interim) return;
    const passage = document.querySelector('.passage[data-passage-id="'+passageId+'"]');
    if (!passage) return;
    const upcoming: HTMLElement[] = [];
    for(let index=anchor+1; index<=anchor+4; index++) {
      const word = passage.querySelector<HTMLElement>('[data-passage-word-index="'+index+'"]');
      if (!word) break;
      upcoming.push(word);
    }
    const offset = previewOffset(interim,upcoming.map(word=>word.textContent??""));
    if (offset===null) return;
    const candidate = upcoming[offset];
    candidate.dataset.preview="true";
    const cancel=window.setTimeout(()=>{delete candidate.dataset.preview;},1500);
    return ()=>{window.clearTimeout(cancel);delete candidate.dataset.preview;};
  }, [route,passageId,anchor,interim,snapshot.lastUpdate?.sequence_number]);
  const [currentWord, setCurrentWord] = useState<{ wordId: string; text: string } | null>(null);
  useEffect(() => {
    if (confirmedWordId === null) {
      setCurrentWord(null);
      return;
    }
    const el = document.querySelector(`.passage [data-word-id="${confirmedWordId}"]`);
    setCurrentWord(el ? { wordId: confirmedWordId, text: el.textContent ?? "" } : null);
  }, [confirmedWordId]);

  // Sessions ended during this visit (memory only; never stored or sent).
  const [history, setHistory] = useState<SessionRecord[]>([]);
  useEffect(() => {
    const rec = sessionRecord(snapshot, Date.now());
    if (rec === null) return;
    setHistory((h) => {
      const prev = h.find((r) => r.sessionId === rec.sessionId);
      const next = prev ? { ...rec, endedAt: prev.endedAt } : rec;
      if (prev && JSON.stringify(prev) === JSON.stringify(next)) return h;
      return addSession(h, next);
    });
  }, [snapshot]);

  // Short notices for real events only (session ended, session failed).
  const [toast, setToast] = useState<{ id: number; text: string; kind: "info" | "error" } | null>(null);
  const lastKey = useRef(recording.key);
  useEffect(() => {
    if (recording.key === lastKey.current) return;
    lastKey.current = recording.key;
    if (recording.key === "completed") setToast({ id: Date.now(), text: "Session ended. The summary is ready.", kind: "info" });
    if (recording.key === "error") setToast({ id: Date.now(), text: recording.detail, kind: "error" });
  }, [recording]);
  useEffect(() => {
    if (toast === null) return;
    const t = setTimeout(() => setToast(null), 6000);
    return () => clearTimeout(t);
  }, [toast]);

  // -- A11 storage (unchanged) -------------------------------------------------------------
  const [storage, setStorage] = useState<StorageSnapshot | null>(null);
  const controllerRef = useRef<StorageController | null>(null);
  if (controllerRef.current === null) {
    controllerRef.current = new StorageController(browserHttp, browserStore(), setStorage);
  }
  const controller = controllerRef.current;
  useEffect(() => {
    void controller.init();
  }, [controller]);
  const storageSnap = storage ?? controller.snapshot;

  const lastSaved = useRef<string | null>(null);
  useEffect(() => {
    const point = savePointFor(snapshot);
    if (point === null || point.key === lastSaved.current) return;
    lastSaved.current = point.key;
    void controller.saveWhereStopped(point.sessionId, point.passageId, point.position);
  }, [snapshot, controller]);

  const [openRequest, setOpenRequest] = useState<OpenRequest | null>(null);
  const nonce = useRef(0);
  const [pickerOpen, setPickerOpen] = useState(false);
  const visitedLive = useRef(false);
  useEffect(() => {
    if (route !== "live" || visitedLive.current) return;
    visitedLive.current = true;
    if (!passageId && !openRequest) {
      setOpenRequest({ passageId: "1:1-1:7", nonce: ++nonce.current });
    }
  }, [route, passageId, openRequest]);
  useEffect(() => { setPickerOpen(false); }, [route, passageId]);
  const openPassage = useCallback(
    (id: string, target: Route = "reader") => {
      nonce.current += 1;
      setOpenRequest({ passageId: id, nonce: nonce.current });
      navigate(target);
    },
    [navigate],
  );
  // D-057: the expert recording chosen in the Recitation Library as a practice reference.
  const [reference, setReference] = useState<ReferenceChoice | null>(null);
  const [qari, setQari] = useState<keyof typeof QARIS>("Alafasy_128kbps");
  const referenceId = confirmedWordId?.split(":").slice(0,2).join(":") ?? passageId?.split("-")[0];
  const recitable = isRecitablePassage(passageId);
  const referenceHere = reference !== null && passageSurahs(passageId).includes(reference.surah);
  const saved = controller.savedFor(passageId);
  const savedPosition: SavedPosition | null = saved
    ? { passageId: saved.passage_id, position: saved.last_valid_position, wordId: saved.last_valid_word_id, savedAt: saved.saved_at }
    : null;

  const actions: SettingsActions = {
    setPreferences: (prefs) => void controller.setPreferences(prefs),
    optIn: () => void controller.optIn(),
    pauseSaving: () => void controller.pauseSaving(),
    resumeSaving: () => void controller.resumeSaving(),
    deleteSavedPositions: () => void controller.deleteSavedPositions(),
    requestDeleteAll: () => controller.requestDeleteAll(),
    cancelDeleteAll: () => controller.cancelDeleteAll(),
    confirmDeleteAll: () => void controller.confirmDeleteAll(),
    openPassage,
  };

  // -- word inspector -------------------------------------------------------------------
  const [selected, setSelected] = useState<SelectedWord | null>(null);
  useEffect(() => setSelected(null), [passageId]);
  const onReaderClick = (e: MouseEvent<HTMLDivElement>) => {
    const word = wordFromElement(e.target as Element);
    if (word) setSelected(word);
  };
  const stepWord = (delta: number) => {
    if (selected === null) return;
    const el = document.querySelector(
      `.passage[data-passage-id="${selected.passageId}"] [data-passage-word-index="${selected.position + delta}"]`,
    );
    const word = wordFromElement(el);
    if (word) {
      setSelected(word);
      el?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
    }
  };
  const showWord = (wordId: string) => {
    navigate("live");
    setTimeout(() => {
      const el = document.querySelector(`.passage [data-word-id="${wordId}"]`);
      const word = wordFromElement(el);
      if (word) {
        setSelected(word);
        el?.scrollIntoView?.({ block: "center", behavior: "smooth" });
      }
    }, 0);
  };
  const report = snapshot.tajweed.kind === "ok" && snapshot.tajweed.report.available ? snapshot.tajweed.report : null;
  const selectedMarks = selected ? (tracking?.mistakes ?? []).filter((m) => m.wordId === selected.wordId) : [];
  const selectedTajweed = selected && report ? report.results.filter((r) => r.word_id === selected.wordId && r.rule !== "QALQALAH") : [];

  // -- reader tools ------------------------------------------------------------------------
  const [ayahQuery, setAyahQuery] = useState("");
  const [ayahMessage, setAyahMessage] = useState<string | null>(null);
  const jumpToAyah = () => {
    const m = /^\s*(\d{1,3})\s*[:.\s]\s*(\d{1,3})\s*$/.exec(ayahQuery);
    if (!m) return setAyahMessage("Type a Surah and Ayah, for example 89:1.");
    const el = document.querySelector(`.passage [data-ayah-id="${Number(m[1])}:${Number(m[2])}"]`);
    if (!el) return setAyahMessage(`Ayah ${Number(m[1])}:${Number(m[2])} is not in the passage on screen.`);
    setAyahMessage(null);
    el.scrollIntoView?.({ block: "start", behavior: "smooth" });
    el.classList.add("ayah-flash");
    setTimeout(() => el.classList.remove("ayah-flash"), 1600);
  };
  const sizeIndex = TEXT_SIZES.indexOf(storageSnap.preferences.textSize);
  const setSize = (i: number) =>
    actions.setPreferences({ ...storageSnap.preferences, textSize: TEXT_SIZES[Math.max(0, Math.min(TEXT_SIZES.length - 1, i))] });

  const requestedRef = /^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$/.test(studyRef) ? studyRef : (passageId?.split("-")[0] ?? "1:1");
  const readerVisible = route === "reader" || route === "live";
  if (welcome && !recording.micLive && !["starting","paused","resuming","stopping"].includes(snapshot.phase))
    return <div className="app-root" data-theme={resolved}><Landing/></div>;

  return (
    <div
      className={`app-root${focusMode ? " is-focus" : ""}`}
      {...displayAttributes(storageSnap.preferences)}
      data-theme={resolved}
    >
      <AppShell
        route={route}
        collapsed={collapsed}
        drawerOpen={drawerOpen}
        theme={theme}
        recording={recording}
        testMode={testMode}
        realAsr={realAsr}
        onToggleCollapsed={() => setCollapsed((c) => !c)}
        onDrawer={setDrawerOpen}
        onTheme={chooseTheme}
        onNavigate={navigate}
      >
        {route === "dashboard" ? (
          <Dashboard
            saving={storageSnap.saving !== "off"}
            savedItems={storageSnap.items}
            history={history}
            recording={recording}
            currentPassage={passageId}
            onNavigate={navigate}
            onOpenPassage={openPassage}
          />
        ) : null}
        {route === "search" ? <Lookup open={openPassage} /> : null}
        {route === "memorize" || route === "library" || route === "tajweed" ? (
          <Practice qari={qari} setQari={setQari} key={route+requestedRef} mode={route} initial={requestedRef} saving={storageSnap.saving==="on"} live={recording.micLive} open={openPassage}/>
        ) : null}
        {route === "library" ? (
          <details className="archive"><summary>Local Muaalem recordings</summary>
          <RecitationLibrary
            reference={reference}
            onUseReference={setReference}
            onPractise={(id) => openPassage(id, "live")}
          /></details>
        ) : null}
          {route === "tajweed" ? <details className="card rules-guide">
            <summary>Explore Tajweed rules and session feedback</summary>
            <TajweedPage snapshot={snapshot} onShowWord={showWord} />
          </details> : null}
        {route === "progress" ? (
          <ProgressPage
            saving={storageSnap.saving !== "off"}
            savedItems={storageSnap.items}
            history={history}
            onOpenPassage={openPassage}
          />
        ) : null}
        {route === "settings" ? (
          <div className="page-grid settings-page">
            <Card title="Appearance" icon="settings">
              <div className="setting-row">
                <div>
                  <p className="setting-name">Theme</p>
                  <p className="setting-help">Stored in this browser only.</p>
                </div>
                <ThemeSwitcher theme={theme} onChange={chooseTheme} />
              </div>
            </Card>
            <Card title="Reading and saving" icon="reader" className="wide">
              <SettingsPanel snapshot={storageSnap} actions={actions} />
            </Card>
            <details className="card wide sound-check"><summary>Microphone check</summary>
              <p className="card-lead">Local only: nothing is sent to the server.</p>
              <MicCapturePanel />
            </details>
          </div>
        ) : null}

        <div className={`stage stage-${route}`}>
          <section className="live-console" hidden={route !== "live"} aria-label="Recitation controls">
            <LiveStatusCard recording={recitable && recording.key==="ready" ? {...recording, detail:"Press Start recitation and read aloud at your usual pace."} : recording} snapshot={snapshot} currentWord={currentWord} />
            <div className="card live-meter">
              <InputLevel snapshot={snapshot} />

            </div>
            {passageId !== null && !recitable ? (
              <div className="notice" role="note">
                Live recitation supports Al-Fatiha and Juz 30 (Surahs 78–114). This Surah can be read and, where a
                recording exists, listened to in the Recitation Library.
              </div>
            ) : null}
            <RecitationPanel resumePosition={savedPosition?.position} passageId={recitable ? passageId : null} onSnapshot={setSnapshot} />
            <details className="card reference-card">
              <summary><Icon name="library" size={18}/> Listen to the reference</summary>
              <div className="card-head">
                <h2>Reference recitation</h2>
                <button type="button" className="btn btn-small" onClick={() => navigate("library")}>
                  {reference ? "Change" : "Choose a Qari"}
                </button>
              </div>
              {route !== "live" ? null : recording.micLive || snapshot.phase === "starting" || snapshot.phase === "resuming" ? (
                <p>Pause your recitation to listen to the reference.</p>
              ) : reference && referenceHere ? (
                <>
                  <p className="muted small">
                    Listen before or between attempts. Pause the reference while you recite, so the microphone hears only
                    you.
                  </p>
                  <ReferencePlayer choice={reference} compact />
                </>
              ) : referenceId ? (
                <ReferenceAyah key={qari+referenceId} id={referenceId} qari={qari}/>
              ) : reference ? (
                <p className="muted small">
                  Your reference is {reference.recording.reciter_english_name}, {reference.surahLabel}, which is not in
                  the passage on screen. You are practising independently.
                </p>
              ) : (
                <p className="muted small">
                  Practising independently. Choose a reciter in the Recitation Library to listen to a reference for this
                  Surah.
                </p>
              )}
            </details>

          </section>
          <section className={route==="live" && passageId && !pickerOpen ? "reader-slot passage-open" : "reader-slot"} hidden={!readerVisible} aria-label="Quran text">
            <div className="reader-toolbar" role="toolbar" aria-label="Reader tools">
              {route==="live" && passageId && (
                <button className="btn btn-small" type="button" aria-expanded={pickerOpen}
                  onClick={()=>setPickerOpen(current=>!current)}>
                  {pickerOpen ? "Back to passage" : "Change passage"}
                </button>
              )}
              <div className="toolbar-group" role="group" aria-label="Text size">
                <button type="button" className="icon-btn" onClick={() => setSize(sizeIndex - 1)} disabled={sizeIndex <= 0} aria-label="Smaller text">
                  A−
                </button>
                <span className="toolbar-value">{TEXT_SIZE_LABELS[storageSnap.preferences.textSize]}</span>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setSize(sizeIndex + 1)}
                  disabled={sizeIndex >= TEXT_SIZES.length - 1}
                  aria-label="Larger text"
                >
                  A+
                </button>
              </div>
              <form
                className="toolbar-group ayah-jump"
                onSubmit={(e) => {
                  e.preventDefault();
                  jumpToAyah();
                }}
              >
                <label htmlFor="ayah-jump-input">Go to Ayah</label>
                <input
                  id="ayah-jump-input"
                  inputMode="numeric"
                  placeholder="89:1"
                  value={ayahQuery}
                  onChange={(e) => setAyahQuery(e.target.value)}
                />
                <button type="submit" className="btn btn-small">
                  Go
                </button>
              </form>
              <button
                type="button"
                className={focusMode ? "btn btn-small is-active" : "btn btn-small"}
                aria-pressed={focusMode}
                onClick={() => setFocusMode((f) => !f)}
              >
                {focusMode ? "Exit focus" : "Focus mode"}
              </button>
              {ayahMessage ? (
                <p className="toolbar-message" role="status">
                  {ayahMessage}
                </p>
              ) : null}
            </div>
            {passageId && route === "reader" ? <div className="study-row reader-actions">
              <a href={"#/library/"+requestedRef}>Listen</a>
              <a href={"#/memorize/"+requestedRef}>Memorize</a>
              {recitable ? <a href="#/live">Recite aloud</a> : null}
              <span className="muted small">Select a word to practise its ayah.</span>
            </div> : null}
            <div className="reader-click" onClick={onReaderClick}>
              <QuranReader
                onPassageChange={setPassageId}
                tracking={tracking}
                savedPosition={savedPosition}
                openRequest={openRequest}
              />
            </div>
            {selected ? (
              <>
                <style>{`.passage [data-word-id="${selected.wordId}"]{outline:2px solid var(--gold);outline-offset:3px;border-radius:4px}`}</style>
                <div className="study-row reader-actions">
                  <a href={"#/library/"+selected.wordId.split(":").slice(0,2).join(":")}>Listen to this ayah</a>
                  <a href={"#/memorize/"+selected.wordId.split(":").slice(0,2).join(":")}>Memorize this ayah</a>
                </div>
                <WordInspector
                  word={selected}
                  marks={selectedMarks}
                  tajweed={selectedTajweed}
                  isConfirmed={tracking?.highlight?.wordId === selected.wordId}
                  onPrev={() => stepWord(-1)}
                  onNext={() => stepWord(1)}
                  onClose={() => setSelected(null)}
                />
              </>
            ) : null}
          </section>
        </div>
      </AppShell>

      {focusMode ? (
        <button type="button" className="focus-exit btn" onClick={() => setFocusMode(false)}>
          <Icon name="close" size={16} /> Exit focus (Esc)
        </button>
      ) : null}
      <div className="toast-region" aria-live="polite">
        {toast ? (
          <div key={toast.id} className={`toast toast-${toast.kind}`} role={toast.kind === "error" ? "alert" : "status"}>
            {toast.text}
            <button type="button" className="icon-btn" onClick={() => setToast(null)} aria-label="Dismiss">
              <Icon name="close" size={16} />
            </button>
          </div>
        ) : null}
      </div>
    </div>
  );
}
