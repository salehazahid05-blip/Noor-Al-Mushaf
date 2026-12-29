// Pages of the app shell. Every figure shown here comes from real state: the
// recitation snapshot, the server-saved positions (only after opt-in) and the
// sessions ended during this visit (memory only). Empty states say so plainly.

import { useMemo, useState, type ReactNode } from "react";

import type { TajweedOutcome, TajweedResult } from "../api/contracts.ts";
import { EVIDENCE_LABEL, MARK_EVIDENCE, MARK_EXPLANATION, MARK_LABEL, type MistakeMark } from "../recitation/mistakeMarks.ts";
import type { RecitationSnapshot } from "../recitation/recitationController.ts";
import { OUTCOME_LABELS, PROTOTYPE_NOTE, wordLabel } from "../recitation/TajweedPanel.tsx";
import type { ReadingProgressItem } from "../api/storageClient.ts";
import { Icon } from "./AppShell.tsx";
import { Horizon } from "./Landing.tsx";
import {
  passageLabel,
  TAJWEED_SCOPE,
  visitTotals,
  type RecordingState,
  type Route,
  type SessionRecord,
} from "./shellModel.ts";

// -- shared bits -------------------------------------------------------------------------

export function Card({
  title,
  icon,
  action,
  className,
  children,
}: {
  title?: string;
  icon?: Route;
  action?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section className={className ? `card ${className}` : "card"}>
      {title ? (
        <header className="card-head">
          <h2>
            {icon ? <Icon name={icon} size={18} /> : null}
            {title}
          </h2>
          {action}
        </header>
      ) : null}
      {children}
    </section>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty-state">
      <p className="empty-title">{title}</p>
      {children ? <div className="empty-body">{children}</div> : null}
    </div>
  );
}

export function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="stat">
      <span className="stat-value">{value}</span>
      <span className="stat-label">{label}</span>
      {note ? <span className="stat-note">{note}</span> : null}
    </div>
  );
}

export function formatMinutes(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return s === 0 ? `${m} min` : `${m} min ${s} s`;
}

function formatSavedAt(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

// -- dashboard -----------------------------------------------------------------------------

export interface DashboardProps {
  saving: boolean;
  savedItems: readonly ReadingProgressItem[];
  history: readonly SessionRecord[];
  recording: RecordingState;
  currentPassage: string | null;
  onNavigate: (r: Route) => void;
  onOpenPassage: (passageId: string) => void;
}

export function Dashboard({ saving, savedItems, history, recording, currentPassage, onNavigate, onOpenPassage }: DashboardProps) {
  const latest = [...savedItems].sort((a, b) => b.saved_at.localeCompare(a.saved_at))[0] ?? null;
  const totals = visitTotals(history);
  return (
    <div className="page-grid dashboard">
      <section className="hero card">
        <Horizon/>
        <div className="hero-text">
          <p className="hero-greeting">As-salamu alaykum</p>
          <h2>Time for your recitation</h2>
          <p>
            Follow the words as you read aloud, or read at your own pace.
          </p>
          <div className="hero-actions">
            <button type="button" className="btn btn-primary" onClick={() => onNavigate("live")}>
              <Icon name="live" size={18} /> Start recitation
            </button>
            <button type="button" className="btn btn-ghost" onClick={() => onNavigate("reader")}>
              <Icon name="reader" size={18} /> Open the reader
            </button>
          </div>
        </div>
        {recording.micLive && <div className="hero-status" aria-live="polite">
          <span className={`state-badge state-${recording.key}`}>
            <span className={recording.micLive ? "pulse-dot is-live" : "pulse-dot"} aria-hidden="true" />
            {recording.label}
          </span>
          <p>{recording.detail}</p>
          {currentPassage ? <p className="hero-passage">On screen: {passageLabel(currentPassage)}</p> : null}
        </div>}
      </section>

      <Card title="Continue reading" icon="reader">
        {latest ? (
          <div className="continue">
            <p className="continue-passage">{passageLabel(latest.passage_id)}</p>
            <p className="continue-word">
              Stopped at {wordLabel(latest.last_valid_word_id)} · saved {formatSavedAt(latest.saved_at)}
            </p>
            <button type="button" className="btn btn-primary" onClick={() => onOpenPassage(latest.passage_id)}>
              Continue where I stopped
            </button>
          </div>
        ) : (
          <EmptyState title={saving ? "No saved position yet" : "Saving is off"}>
            {saving ? (
              <p>After you pause or stop a session, the last confirmed word is saved here.</p>
            ) : (
              <p>
                <a href="#/settings">Enable saving</a> to return to the last word you recited.
              </p>
            )}
          </EmptyState>
        )}
      </Card>

      <Card title="This visit" icon="progress">
        <div className="stat-row">
          <Stat label="Sessions" value={String(totals.sessions)} />
          <Stat label="Audio recited" value={formatMinutes(totals.audioSeconds)} />
          <Stat label="Words confirmed" value={String(totals.wordsTracked)} />
        </div>
        <p className="card-foot">Includes completed sessions in this tab.</p>
      </Card>

      <Card
        title="Recent sessions"
        icon="live"
        action={
          history.length > 0 ? (
            <a className="card-link" href="#/progress">
              View all
            </a>
          ) : undefined
        }
      >
        {history.length === 0 ? (
          <EmptyState title="No sessions yet">
            <p>Finish a recitation to see it here.</p>
          </EmptyState>
        ) : (
          <SessionList history={history.slice(0, 3)} />
        )}
      </Card>

      <nav className="practice-paths" aria-label="Choose a practice">
        {([
          ["library","Listen by ayah","Choose a reciter"],
          ["memorize","Memorize","Practise from memory"],
          ["tajweed","Tajweed","Practise Madd muttasil"],
          ["search","Quran & Hadith","Find a reference"],
        ] as const).map(([route,label,hint])=><a key={route} href={"#/"+route}>
            <Icon name={route} size={22}/><span><strong>{label}</strong><small>{hint}</small></span>
            <span aria-hidden="true">↗</span>
          </a>)}
      </nav>
    </div>
  );
}

const SCOPE_STATUS = { checked: "Practice", style: "By style", off: "Teacher review" } as const;

export function SessionList({ history }: { history: readonly SessionRecord[] }) {
  return (
    <ol className="session-list">
      {history.map((r) => (
        <li key={r.sessionId} className="session-item">
          <div className="session-main">
            <span className="session-passage">{passageLabel(r.passageId)}</span>
            <span className="session-time">{new Date(r.endedAt).toLocaleTimeString(undefined, { timeStyle: "short" })}</span>
          </div>
          <div className="session-meta">
            <span>{formatMinutes(r.audioSeconds)}</span>
            <span>{r.wordsTracked} words confirmed</span>
            <span>{r.marks} marked</span>
            {r.testMode ? <span className="tag tag-test">TEST MODE</span> : null}
          </div>
        </li>
      ))}
    </ol>
  );
}

// -- progress ----------------------------------------------------------------------------

export function ProgressPage({
  saving,
  savedItems,
  history,
  onOpenPassage,
}: {
  saving: boolean;
  savedItems: readonly ReadingProgressItem[];
  history: readonly SessionRecord[];
  onOpenPassage: (passageId: string) => void;
}) {
  const totals = visitTotals(history);
  const tajweed = history.reduce(
    (t, r) => {
      if (r.tajweed) for (const k of Object.keys(t) as TajweedOutcome[]) t[k] += r.tajweed[k];
      return t;
    },
    { POSSIBLE_ISSUE: 0, NO_ISSUE_DETECTED: 0, UNCERTAIN: 0, NOT_ASSESSED: 0 } as Record<TajweedOutcome, number>,
  );
  const tajweedShown = history.some((r) => r.tajweed !== null);
  return (
    <div className="page-grid progress">
      <p className="page-note wide">
        These figures count activity, not proficiency. Confirmed words show where you read.
      </p>
      <Card title="This visit" icon="progress" className="wide">
        <div className="stat-row">
          <Stat label="Sessions" value={String(totals.sessions)} />
          <Stat label="Audio recited" value={formatMinutes(totals.audioSeconds)} />
          <Stat label="Words confirmed" value={String(totals.wordsTracked)} />
          <Stat label="Passages" value={String(totals.passages)} />
        </div>
      </Card>

      <Card title="Saved reading positions" icon="reader">
        {!saving ? (
          <EmptyState title="Saving is off">
            <p>
              Turn on saving in <a href="#/settings">Settings</a> to keep your last confirmed word for each passage.
            </p>
          </EmptyState>
        ) : savedItems.length === 0 ? (
          <EmptyState title="No saved positions">
            <p>Pause or stop a session to save where you stopped.</p>
          </EmptyState>
        ) : (
          <ul className="saved-list">
            {savedItems.map((item) => (
              <li key={item.passage_id}>
                <div>
                  <p className="saved-passage">{passageLabel(item.passage_id)}</p>
                  <p className="saved-word">
                    {wordLabel(item.last_valid_word_id)} · {formatSavedAt(item.saved_at)}
                  </p>
                </div>
                <button type="button" className="btn btn-small" onClick={() => onOpenPassage(item.passage_id)}>
                  Open
                </button>
              </li>
            ))}
          </ul>
        )}
      </Card>

      <Card title="Sessions this visit" icon="live">
        {history.length === 0 ? (
          <EmptyState title="No sessions yet">
            <p>Start and stop a session on the Live Recitation page.</p>
          </EmptyState>
        ) : (
          <SessionList history={history} />
        )}
      </Card>

      <Card title="Tajweed checks this visit" icon="tajweed" className="wide">
        {tajweedShown ? (
          <div className="stat-row">
            {(Object.keys(tajweed) as TajweedOutcome[]).map((k) => (
              <Stat key={k} label={OUTCOME_LABELS[k]} value={String(tajweed[k])} />
            ))}
          </div>
        ) : (
          <EmptyState title="No Tajweed results">
            <p>
              Automated grading is off. Open Tajweed Feedback to practise with a reference recording.
            </p>
          </EmptyState>
        )}
      </Card>
    </div>
  );
}

// -- Tajweed practice ----------------------------------------------------------------------

export function TajweedPage({
  snapshot,
  onShowWord,
}: {
  snapshot: RecitationSnapshot;
  onShowWord: (wordId: string) => void;
}) {
  const state = snapshot.tajweed;
  const results: readonly TajweedResult[] =
    state.kind === "ok" && state.report.available ? state.report.results.filter((r) => r.rule !== "QALQALAH") : [];
  const [rule, setRule] = useState<string>("all");
  const [outcome, setOutcome] = useState<TajweedOutcome | "all">("all");
  const [index, setIndex] = useState(0);
  const filtered = useMemo(
    () => results.filter((r) => (rule === "all" || r.rule === rule) && (outcome === "all" || r.outcome === outcome)),
    [results, rule, outcome],
  );
  const current = filtered.length > 0 ? filtered[Math.min(index, filtered.length - 1)] : null;
  const rules = [...new Set(results.map((r) => r.rule))];
  const testMode = snapshot.session?.provider.kind === "SCRIPTED";

  return (
    <div className="page-grid tajweed">
      <Card title="Tajweed practice guide" icon="tajweed" className="wide">
        <p className="card-lead">Use these practice notes alongside a qualified teacher. Speech tracking alone does not establish correct Tajweed.</p>
        <ul className="scope-list">
          {TAJWEED_SCOPE.map((s) => (
            <li key={s.rule} className={`scope-${s.status}`}>
              <details>
                <summary>
                  <span className="scope-dot" aria-hidden="true" />
                  <span className="scope-name">{s.name}</span>
                  <span className="scope-status">{SCOPE_STATUS[s.status]}</span>
                </summary>
                <p>{s.note}</p>
              </details>
            </li>
          ))}
        </ul>
      </Card>

      <Card title="Results from the current session" icon="live" className="wide">
        {state.kind === "none" ? (
          <EmptyState title={snapshot.session ? "No report yet" : "No session yet"}>
            <p>
              {testMode
                ? "TEST MODE does not listen to your recitation, so nothing is assessed."
                : "Automatic grading is off. Use the reference recording above to practise."}
            </p>
          </EmptyState>
        ) : state.kind === "loading" ? (
          <p role="status">Loading the Tajweed check…</p>
        ) : state.kind === "error" ? (
          <p className="text-error" role="alert">
            {state.message} No assessment is shown.
          </p>
        ) : !state.report.available ? (
          <EmptyState title="Not assessed">
            <p>{state.report.reason?.includes("TAJWEED_ASSESSMENT_APPROVAL") ? "Automatic grading is off pending a qualified review of the timing measurements." : state.report.reason}</p>
          </EmptyState>
        ) : results.length === 0 ? (
          <EmptyState title="No checked rule reached yet">
            <p>The recited words did not include a word with a checked rule.</p>
          </EmptyState>
        ) : (
          <>
            <div className="filters" role="group" aria-label="Filter results">
              <label>
                Rule
                <select value={rule} onChange={(e) => (setRule(e.target.value), setIndex(0))}>
                  <option value="all">All rules</option>
                  {rules.map((r) => (
                    <option key={r} value={r}>
                      {results.find((x) => x.rule === r)?.rule_name ?? r}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Outcome
                <select
                  value={outcome}
                  onChange={(e) => (setOutcome(e.target.value as TajweedOutcome | "all"), setIndex(0))}
                >
                  <option value="all">All outcomes</option>
                  {(Object.keys(OUTCOME_LABELS) as TajweedOutcome[]).map((o) => (
                    <option key={o} value={o}>
                      {OUTCOME_LABELS[o]}
                    </option>
                  ))}
                </select>
              </label>
              <span className="filter-count">
                {filtered.length} of {results.length}
              </span>
            </div>
            {current === null ? (
              <EmptyState title="Nothing matches these filters" />
            ) : (
              <div className="observation">
                <div className="observation-nav">
                  <button
                    type="button"
                    className="btn btn-small"
                    onClick={() => setIndex(Math.max(0, Math.min(index, filtered.length - 1) - 1))}
                    disabled={Math.min(index, filtered.length - 1) === 0}
                  >
                    Previous
                  </button>
                  <span>
                    {Math.min(index, filtered.length - 1) + 1} / {filtered.length}
                  </span>
                  <button
                    type="button"
                    className="btn btn-small"
                    onClick={() => setIndex(Math.min(filtered.length - 1, index + 1))}
                    disabled={Math.min(index, filtered.length - 1) >= filtered.length - 1}
                  >
                    Next
                  </button>
                </div>
                <article className={`observation-card tajweed-${current.outcome}`} data-outcome={current.outcome}>
                  <p className="observation-rule">{current.rule_name}</p>
                  <p className="observation-outcome">{OUTCOME_LABELS[current.outcome]}</p>
                  <p className="observation-word">{wordLabel(current.word_id)}</p>
                  {current.outcome === "POSSIBLE_ISSUE" &&
                  current.measured_counts !== null &&
                  current.required_counts !== null ? (
                    <p>
                      About {current.measured_counts.toFixed(1)} counts measured; the rule needs {current.required_counts}.
                    </p>
                  ) : null}
                  <p className="observation-evidence">{current.evidence}</p>
                  {current.outcome === "POSSIBLE_ISSUE" ? <p className="observation-guidance">{current.guidance}</p> : null}
                  <button type="button" className="btn btn-ghost btn-small" onClick={() => onShowWord(current.word_id)}>
                    Show this word in the text
                  </button>
                </article>
              </div>
            )}
          </>
        )}
      </Card>
    </div>
  );
}

// -- live status card -----------------------------------------------------------------------

export function LiveStatusCard({
  recording,
  snapshot,
  currentWord = null,
}: {
  recording: RecordingState;
  snapshot: RecitationSnapshot;
  /** The confirmed word's canonical text, read from the rendered reader (never generated). */
  currentWord?: { wordId: string; text: string } | null;
}) {
  const kind = snapshot.session?.provider.kind ?? null;
  return (
    <div className={`live-status live-status-${recording.key}`} aria-live="polite">
      <div className="live-status-head">
        <span className={`state-badge state-${recording.key}`}>
          <span className={recording.micLive ? "pulse-dot is-live" : "pulse-dot"} aria-hidden="true" />
          {recording.label}
        </span>
        {kind === "SCRIPTED" ? <span className="tag tag-test">TEST MODE · scripted</span> : null}
        {kind === "TEMPORARY_BASELINE" ? (
          <span className="tag tag-real" title="Recognition can make mistakes. Follow the highlight only when it matches your reading.">
            Arabic speech recognition
          </span>
        ) : null}
      </div>
      <p className="live-status-detail">{recording.detail}</p>
      {snapshot.session ? (
        <div className="current-word">
          <span className="current-word-label">Last confirmed word</span>
          {currentWord ? (
            <>
              <span className="current-word-arabic" lang="ar" dir="rtl">
                {currentWord.text}
              </span>
              <span className="current-word-ref">{wordLabel(currentWord.wordId)}</span>
            </>
          ) : (
            <span className="current-word-none">None yet. The highlight moves only when a word is confirmed.</span>
          )}
        </div>
      ) : null}
      <ol className="state-steps" aria-label="Session stages">
        {(["ready", "connecting", "listening", "paused", "completed"] as const).map((k) => (
          <li key={k} className={stepClass(k, recording.key)}>
            {STEP_LABEL[k]}
          </li>
        ))}
      </ol>
    </div>
  );
}

const STEP_LABEL = { ready: "Ready", connecting: "Connecting", listening: "Listening", paused: "Paused", completed: "Completed" };

function stepClass(step: keyof typeof STEP_LABEL, key: RecordingState["key"]): string | undefined {
  const mapped = key === "uncertain" || key === "processing" ? "listening" : key === "error" ? null : key;
  return mapped === step ? "is-current" : undefined;
}

// -- word inspector -------------------------------------------------------------------------

export interface SelectedWord {
  passageId: string;
  wordId: string;
  position: number;
  text: string;
}

export function WordInspector({
  word,
  marks,
  tajweed,
  isConfirmed,
  onPrev,
  onNext,
  onClose,
}: {
  word: SelectedWord;
  marks: readonly MistakeMark[];
  tajweed: readonly TajweedResult[];
  isConfirmed: boolean;
  onPrev: () => void;
  onNext: () => void;
  onClose: () => void;
}) {
  const [surah, ayah, n] = word.wordId.split(":");
  return (
    <aside className="inspector" aria-label="Selected word" role="region">
      <header className="inspector-head">
        <span>Selected word</span>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close word details">
          <Icon name="close" size={18} />
        </button>
      </header>
      <p className="inspector-arabic" lang="ar" dir="rtl">
        {word.text}
      </p>
      <dl className="inspector-facts">
        <div>
          <dt>Surah</dt>
          <dd>{surah}</dd>
        </div>
        <div>
          <dt>Ayah</dt>
          <dd>{ayah}</dd>
        </div>
        <div>
          <dt>Word</dt>
          <dd>{n}</dd>
        </div>
        <div>
          <dt>ID</dt>
          <dd className="mono">{word.wordId}</dd>
        </div>
      </dl>
      {isConfirmed ? <p className="inspector-note good">This is the last word the tracker confirmed.</p> : null}
      {marks.length > 0 ? (
        <ul className="inspector-marks">
          {marks.map((m) => (
            <li key={`${m.kind}-${m.sequence}`} className={`inspector-mark mark-${m.kind}`}>
              <p className="inspector-mark-head">
                <strong>{MARK_LABEL[m.kind]}</strong> <span className="tag">{EVIDENCE_LABEL[MARK_EVIDENCE[m.kind]]}</span>
              </p>
              <p>{MARK_EXPLANATION[m.kind]}</p>
              {m.fromWordId ? <p className="muted">Went back from {m.fromWordId}.</p> : null}
            </li>
          ))}
        </ul>
      ) : null}
      {tajweed.length > 0 ? (
        <ul className="inspector-marks">
          {tajweed.map((r, i) => (
            <li key={`${r.rule}-${i}`} className={`inspector-mark tajweed-${r.outcome}`}>
              <p className="inspector-mark-head">
                <strong>{r.rule_name}</strong> <span className="tag">{OUTCOME_LABELS[r.outcome]}</span>
              </p>
              <p>{r.evidence}</p>
            </li>
          ))}
        </ul>
      ) : null}
      {marks.length === 0 && tajweed.length === 0 && !isConfirmed ? (
        <p className="inspector-note">No marks or Tajweed results for this word in the current session.</p>
      ) : null}
      <div className="inspector-nav">
        <button type="button" className="btn btn-small" onClick={onNext}>
          ← Next word
        </button>
        <button type="button" className="btn btn-small" onClick={onPrev}>
          Previous word →
        </button>
      </div>
    </aside>
  );
}
