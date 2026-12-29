// App shell model: routes, theme, the recording state shown to the learner, and the
// in-memory history of sessions ended during this visit.
//
// Everything here is derived from real state (the recitation snapshot, the saved
// positions); nothing is invented. Session history lives only in memory for this
// visit: it is never stored or sent.

import type { PassageId, TajweedOutcome, TrackingStatus } from "../api/contracts.ts";
import type { KeyValueStore } from "../settings/displayPreferences.ts";
import type { RecitationSnapshot } from "../recitation/recitationController.ts";
import { tajweedTally } from "../recitation/TajweedPanel.tsx";

// -- routes ---------------------------------------------------------------------------

export const ROUTES = ["dashboard", "reader", "live", "library", "memorize", "search", "tajweed", "progress", "settings"] as const;
export type Route = (typeof ROUTES)[number];

export const ROUTE_LABELS: Record<Route, string> = {
  dashboard: "Dashboard",
  reader: "Quran Reader",
  library: "Recitation Library",
  memorize: "Memorization",
  search: "Quran & Hadith",
  live: "Live Recitation",
  tajweed: "Tajweed Feedback",
  progress: "Learning Progress",
  settings: "Settings",
};

export const ROUTE_DESCRIPTIONS: Record<Route, string> = {
  dashboard: "Your reading and recitation at a glance",
  reader: "Read the Quran in Uthmani script",
  library: "Listen by ayah and repeat a passage",
  memorize: "Recall an ayah and plan your next review",
  search: "Explore the text and its sources",
  live: "Recite and follow the highlighted word",
  tajweed: "Listen, record and compare your recitation",
  progress: "Sessions and saved reading positions",
  settings: "Appearance, reading and saving",
};

export const DEFAULT_ROUTE: Route = "dashboard";

/** "#/live" -> "live"; anything unknown -> the default route. */
export function parseRoute(hash: string): Route {
  const name = hash.replace(/^#\/?/, "").split(/[/?]/)[0];
  return (ROUTES as readonly string[]).includes(name) ? (name as Route) : DEFAULT_ROUTE;
}

export function routeHash(route: Route): string {
  return `#/${route}`;
}

// -- theme -----------------------------------------------------------------------------

export const THEMES = ["system", "light", "dark"] as const;
export type ThemeChoice = (typeof THEMES)[number];
export type ResolvedTheme = "light" | "dark";
/** Local to this browser only (an interface setting, never sent to the server). */
export const THEME_KEY = "noor.theme.v1";

export function loadTheme(store: KeyValueStore | null): ThemeChoice {
  try {
    const raw = store?.getItem(THEME_KEY);
    return raw && (THEMES as readonly string[]).includes(raw) ? (raw as ThemeChoice) : "system";
  } catch {
    return "system";
  }
}

export function saveTheme(store: KeyValueStore | null, theme: ThemeChoice): void {
  try {
    store?.setItem(THEME_KEY, theme);
  } catch {
    // Storage blocked: the theme still applies for this visit.
  }
}

export function resolveTheme(choice: ThemeChoice, systemPrefersDark: boolean): ResolvedTheme {
  if (choice === "system") return systemPrefersDark ? "dark" : "light";
  return choice;
}

// -- recording state ---------------------------------------------------------------------

export type RecordingStateKey =
  | "ready"
  | "connecting"
  | "listening"
  | "processing"
  | "paused"
  | "uncertain"
  | "error"
  | "completed";

export interface RecordingState {
  key: RecordingStateKey;
  label: string;
  detail: string;
  /** Only "listening" and "processing" have a live microphone. */
  micLive: boolean;
}

/** The learner-facing state of the microphone and session, from the real snapshot only. */
export function recordingState(s: RecitationSnapshot): RecordingState {
  switch (s.phase) {
    case "starting":
    case "resuming":
      return { key: "connecting", label: "Connecting", detail: "Opening the microphone and the session…", micLive: false };
    case "stopping":
      return { key: "processing", label: "Finishing", detail: "Sending the last audio and closing the session…", micLive: false };
    case "paused":
      return { key: "paused", label: "Paused", detail: "Microphone off. The last confirmed word is kept.", micLive: false };
    case "failed":
      return {
        key: "error",
        label: "Error",
        detail: s.failure?.message ?? "The session stopped because of a problem.",
        micLive: false,
      };
    case "recording":
      if (s.latestStatus === "UNCERTAIN") {
        return { key: "uncertain", label: "Uncertain", detail: "Listening, but not sure of the position yet.", micLive: true };
      }
      if (s.counts.pending > 0) {
        return { key: "processing", label: "Listening", detail: "Listening to your recitation.", micLive: true };
      }
      return { key: "listening", label: "Listening", detail: "Microphone on. Recite at your own pace.", micLive: true };
    case "idle":
    default:
      if (s.stats.ended) {
        return { key: "completed", label: "Completed", detail: "Session ended. The summary is on the Live Recitation page.", micLive: false };
      }
      return { key: "ready", label: "Ready", detail: "Choose a passage, then start reciting.", micLive: false };
  }
}

// -- session history (this visit only) ------------------------------------------------

export interface SessionRecord {
  sessionId: string;
  passageId: PassageId | null;
  endedAt: number;
  audioSeconds: number;
  wordsTracked: number;
  statusCounts: Partial<Record<TrackingStatus, number>>;
  marks: number;
  testMode: boolean;
  /** Present only when the server returned an available Tajweed report. */
  tajweed: Record<TajweedOutcome, number> | null;
}

/** A record for a session the user ended with Stop, or null if this snapshot is not one. */
export function sessionRecord(s: RecitationSnapshot, now: number): SessionRecord | null {
  if (!s.stats.ended || s.session === null) return null;
  const report = s.tajweed.kind === "ok" && s.tajweed.report.available ? s.tajweed.report : null;
  return {
    sessionId: s.session.session_id,
    passageId: s.stats.passageId,
    endedAt: now,
    audioSeconds: s.stats.audioSeconds,
    wordsTracked: s.stats.trackedPositions.length,
    statusCounts: s.stats.statusCounts,
    marks: s.mistakes.length,
    testMode: s.session.provider.kind === "SCRIPTED",
    tajweed: report ? tajweedTally(report.results) : null,
  };
}

/** Add or update (by session ID) a record; newest first, at most ``limit``. */
export function addSession(history: readonly SessionRecord[], record: SessionRecord, limit = 20): SessionRecord[] {
  const rest = history.filter((r) => r.sessionId !== record.sessionId);
  return [record, ...rest].slice(0, limit);
}

export interface VisitTotals {
  sessions: number;
  audioSeconds: number;
  wordsTracked: number;
  passages: number;
}

export function visitTotals(history: readonly SessionRecord[]): VisitTotals {
  return {
    sessions: history.length,
    audioSeconds: history.reduce((t, r) => t + r.audioSeconds, 0),
    wordsTracked: history.reduce((t, r) => t + r.wordsTracked, 0),
    passages: new Set(history.map((r) => r.passageId).filter((p) => p !== null)).size,
  };
}

/** "1:1-1:7" -> "Al-Fatiha (1:1–1:7)"; Surah names are not shown (no approved source). */
export function passageLabel(passageId: PassageId | string | null): string {
  if (!passageId) return "No passage";
  if (passageId === "1:1-1:7") return "Al-Fatiha (1:1–1:7)";
  if (passageId === "78:1-114:6") return "Juz 30 (78:1–114:6)";
  const m = /^(\d+):1-(\d+):(\d+)$/.exec(passageId);
  if (m && m[1] === m[2]) return `Surah ${m[1]} (${m[1]}:1–${m[2]}:${m[3]})`;
  return passageId.replace("-", "–");
}

/** Supported Tajweed scope of this build (docs/TAJWEED_ASSESSMENT.md §5.5); shown, never assessed here. */
export const TAJWEED_SCOPE: readonly { rule: string; name: string; status: "checked" | "style" | "off"; note: string }[] = [
  { rule: "MADD_MUTTASIL", name: "Madd muttasil", status: "checked", note: "Listen for the long vowel before a hamza in the same word." },
  { rule: "MADD_LAZIM", name: "Madd lazim", status: "checked", note: "Practise the long vowel followed by a permanent sukun." },
  { rule: "MADD_MUNFASIL", name: "Madd munfasil", status: "style", note: "Listen for a long vowel at the end of a word followed by a hamza in the next word." },
  { rule: "GHUNNAH", name: "Ghunnah", status: "off", note: "Listen for nasal resonance and ask your teacher to review it." },
  { rule: "QALQALAH", name: "Qalqalah", status: "off", note: "Not assessed: no validated way to judge the bounce yet." },
  { rule: "OTHER", name: "Noon sakinah, Makharij, Sifaat", status: "off", note: "Review these rules with a qualified teacher." },
];
