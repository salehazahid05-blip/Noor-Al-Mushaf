// Recitation session controller (Implementation Phase 1, A6).
//
// Connects A5 microphone capture to the A6 session API:
//   Start  -> API-02 create session (no microphone until the server accepts)
//          -> microphone opened (A5) -> each chunk POSTed to API-03 in order
//   Pause  -> partial chunk sent, then API-11; the microphone is released (A5)
//   Resume -> microphone reopened (A5), then API-12 before any new chunk
//   Stop   -> final chunk sent, then API-05
//
// Everything sent to the server goes through ONE ordered queue, so a chunk can
// never overtake the pause, resume or end call it belongs before or after.
// Counting is honest: a chunk is "confirmed" only when the server answered for
// it; "rejected" when the server received it but refused or failed it; and
// "not confirmed" when no server answer will ever come. Audio bytes are held
// only until their request completes.
//
// A7: the controller also keeps the last *confirmed* word position. It changes
// only when the server answers POSITION_AVAILABLE for a chunk; every other
// status, rejection or failure keeps it (D-006). The browser never computes or
// guesses a position. Drawing it in the reader is A8.
//
// A10 (error handling and recovery):
//   * a request with no answer is retried at most twice (250 ms, 1 s); while it
//     waits, `reconnecting` is true so the UI can say "connection problem"
//     rather than "recognition problem";
//   * a rejected chunk gets a short, fixed explanation (describeRejection), never
//     raw server text;
//   * repeated provider failures (3 in a row) or rejections (10 in a row) end the
//     session instead of sending audio forever;
//   * a session that is gone is never replaced silently: the user starts a new
//     one, which begins with no highlight and ignores the old session's answers;
//   * the microphone is never reopened without a user action.

import type {
  ErrorCode,
  UncertaintyReason,
  PassageId,
  SessionResponse,
  TajweedReport,
  TrackingStatus,
  TrackingUpdate,
} from "../api/contracts.ts";
import {
  createSession,
  endSession,
  getTajweed,
  pauseSession,
  resumeSession,
  submitChunk,
  type ApiOutcome,
  type HttpFetch,
} from "../api/recitationClient.ts";
import type { CapturedChunk } from "../audio/chunker.ts";
import { MicCapture, type AudioEnvironment, type MicState } from "../audio/micCapture.ts";
import type { MicError } from "../audio/micErrors.ts";
import { nextHeard, nextMarks, type MistakeMark } from "./mistakeMarks.ts";

export type RecitationPhase = "idle" | "starting" | "recording" | "paused" | "resuming" | "stopping" | "failed";

export interface ChunkCounts {
  /** Produced by the microphone for this session. */
  captured: number;
  /** The server answered 200 for the chunk (or confirmed it already had it). */
  confirmed: number;
  /** The server received the chunk but rejected it or failed to process it. */
  rejected: number;
  /** Queued or in flight: no answer yet. */
  pending: number;
  /** Will never be confirmed: dropped after the transmission stopped. */
  unconfirmed: number;
}

export interface ChunkRejection {
  sequence: number;
  errorCode: ErrorCode;
  message: string;
}

export interface RecitationFailure {
  message: string;
  errorCode: ErrorCode | null;
}

/** The last word position the server confirmed (POSITION_AVAILABLE). */
export interface ConfirmedPosition {
  position: number;
  wordId: string;
  /** The chunk whose answer confirmed it; null when it came with the session (resume_from_position). */
  sequence: number | null;
}

export interface RecitationSnapshot {
  phase: RecitationPhase;
  session: SessionResponse | null;
  lastUpdate: TrackingUpdate | null;
  /** Moves only on POSITION_AVAILABLE; kept for every other status (D-006). */
  confirmed: ConfirmedPosition | null;
  /** The server's latest application status for this session, as reported. */
  latestStatus: TrackingStatus | null;
  /** F-05: words the server flagged (skipped, unclear match, restart) in this session. */
  mistakes: readonly MistakeMark[];
  lastRejection: ChunkRejection | null;
  counts: ChunkCounts;
  failure: RecitationFailure | null;
  /** A microphone problem that did not end the session (e.g. resume failed). */
  micError: MicError | null;
  /** Shown after Stop when the server could not be told (it expires the session itself). */
  notice: string | null;
  /** A10: a request got no answer and is being retried (connection problem, not recognition). */
  reconnecting: boolean;
  /** Session summary figures, counted only from server answers (never from what was sent). */
  stats: SessionStats;
  /** API-19 Tajweed prototype report, fetched after Pause and after Stop. */
  tajweed: TajweedState;
  /** Loudness of the last captured chunk (RMS, dBFS), measured from the real microphone samples. */
  inputLevelDb: number | null;
  /** What the server answered, newest last: status changes, confirmations and rejections only. */
  activity: readonly ActivityEvent[];
  /** D-060: rolling raw letters the model heard (real recognition only); display context. */
  heard: string;
}

/** One entry of the recognition activity log (always a server answer; never computed here). */
export interface ActivityEvent {
  sequence: number;
  /** Seconds into the recording when the chunk started. */
  atS: number;
  kind: TrackingStatus | "REJECTED";
  wordId: string | null;
  position: number | null;
  reason: UncertaintyReason | null;
  errorCode: ErrorCode | null;
}

export const ACTIVITY_LIMIT = 300;

/** RMS level in dBFS of an L16 big-endian chunk (-Infinity for digital silence). */
export function chunkLevelDb(body: ArrayBuffer): number {
  const view = new DataView(body);
  const n = Math.floor(body.byteLength / 2);
  if (n === 0) return -Infinity;
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    const v = view.getInt16(i * 2, false) / 32768;
    sum += v * v;
  }
  const rms = Math.sqrt(sum / n);
  return rms === 0 ? -Infinity : 20 * Math.log10(rms);
}

/** Adds an answer to the log when it says something new (a status change or a confirmation). */
export function nextActivity(log: readonly ActivityEvent[], event: ActivityEvent): readonly ActivityEvent[] {
  const last = log[log.length - 1];
  const changed =
    last === undefined ||
    event.kind === "POSITION_AVAILABLE" ||
    event.kind === "REJECTED" ||
    last.kind !== event.kind ||
    last.reason !== event.reason;
  if (!changed) return log;
  const next = [...log, event];
  return next.length > ACTIVITY_LIMIT ? next.slice(next.length - ACTIVITY_LIMIT) : next;
}

export interface SessionStats {
  passageId: PassageId | null;
  /** How many processed chunks came back with each status. */
  statusCounts: Partial<Record<TrackingStatus, number>>;
  /** Distinct passage positions the server confirmed, in the order first confirmed. */
  trackedPositions: readonly number[];
  /** Seconds of microphone audio captured (16 kHz, 16-bit mono chunks). */
  audioSeconds: number;
  /** The session was ended by Stop (the summary is final). */
  ended: boolean;
}

export type TajweedState =
  | { kind: "none" }
  | { kind: "loading" }
  | { kind: "ok"; report: TajweedReport }
  | { kind: "error"; message: string };

export const emptyStats = (passageId: PassageId | null = null): SessionStats => ({
  passageId,
  statusCounts: {},
  trackedPositions: [],
  audioSeconds: 0,
  ended: false,
});

export const TAJWEED_FETCH_FAILED = "The Tajweed report could not be loaded from the server.";

export interface RecitationOptions {
  requireReal?: boolean;
  /** Delays before each retry of a request that got no answer. Default: 250 ms, 1 s. */
  retryDelaysMs?: readonly number[];
  /** Most chunks allowed to wait for the server before transmission stops. Default 40 for live CTC, 20 otherwise (10 s). */
  maxBacklog?: number;
  /** A10: consecutive PROVIDER_UNAVAILABLE/PROVIDER_TIMEOUT rejections that end the session. Default 3. */
  maxProviderFailures?: number;
  /** A10: consecutive rejected chunks of any kind that end the session. Default 10 (5 s of audio). */
  maxConsecutiveRejections?: number;
  sleep?: (ms: number) => Promise<void>;
}

type Op = { kind: "chunk"; chunk: CapturedChunk } | { kind: "pause" } | { kind: "resume" } | { kind: "end" };

const emptyCounts = (): ChunkCounts => ({ captured: 0, confirmed: 0, rejected: 0, pending: 0, unconfirmed: 0 });

export const initialSnapshot: RecitationSnapshot = {
  phase: "idle",
  session: null,
  lastUpdate: null,
  confirmed: null,
  latestStatus: null,
  mistakes: [],
  lastRejection: null,
  counts: emptyCounts(),
  failure: null,
  micError: null,
  notice: null,
  reconnecting: false,
  stats: emptyStats(),
  tajweed: { kind: "none" },
  inputLevelDb: null,
  activity: [],
  heard: "",
};

const SESSION_GONE: ReadonlySet<ErrorCode> = new Set<ErrorCode>(["SESSION_NOT_FOUND", "SESSION_NOT_ACTIVE"]);

/**
 * API-02 answers 503 PROVIDER_UNAVAILABLE for two different causes (D-035); the
 * server tells them apart in ErrorBody.details.reason. Must match the backend's
 * REASON_SESSION_CAPACITY (checked by a backend parity test).
 */
export const REASON_SESSION_CAPACITY = "SESSION_CAPACITY";

export const SERVER_BUSY_MESSAGE =
  "The server is busy: all recitation sessions are in use. Please try again in a few minutes. The microphone was not opened.";

export const INTERNAL_ERROR_MESSAGE =
  "An unexpected server error ended this session. The last chunk was not confirmed. Start a new session to continue.";

/** A10: shown when the server no longer knows the session (it restarted, or forgot an old session). */
export const SESSION_NOT_FOUND_MESSAGE =
  "The server no longer knows this session (it may have restarted). Your last highlight is kept on screen. Start a new session to continue.";

/** A10: shown when the server ended the session (inactivity, time limit or an earlier failure). */
export const SESSION_NOT_ACTIVE_MESSAGE =
  "This session has ended on the server (it expired or was closed). Your last highlight is kept on screen. Start a new session to continue.";

/** A10: the connection dropped and the bounded retries did not help. */
export const CONNECTION_LOST_MESSAGE =
  "The connection to the server was lost and retrying did not help. Audio that was not confirmed was not received. Check that the server is running, then start a new session.";

/** A10: shown when recognition keeps failing, so the session is ended instead of retried forever. */
export const PROVIDER_GAVE_UP_MESSAGE =
  "Speech recognition is not responding, so the session was ended. Your last highlight is kept on screen. Start a new session later.";

/** A10: shown when many chunks in a row are rejected. */
export const TOO_MANY_REJECTIONS_MESSAGE =
  "Too many audio chunks in a row could not be processed, so the session was ended. Check the microphone, then start a new session.";

const PROVIDER_FAILURE_CODES: ReadonlySet<ErrorCode> = new Set<ErrorCode>(["PROVIDER_UNAVAILABLE", "PROVIDER_TIMEOUT"]);

/**
 * A10: a short, fixed explanation for a chunk the server received but did not
 * process. The highlight is always kept; the session continues.
 */
export function describeRejection(code: ErrorCode): string {
  switch (code) {
    case "EMPTY_AUDIO":
    case "MALFORMED_AUDIO":
    case "UNSUPPORTED_AUDIO_FORMAT":
    case "UNUSABLE_AUDIO":
      return "A piece of audio could not be used (it was empty or unclear). The highlight was kept.";
    case "PROVIDER_TIMEOUT":
      return "Speech recognition took too long for a piece of audio. The highlight was kept; still listening.";
    case "PROVIDER_UNAVAILABLE":
      return "Speech recognition was briefly unavailable. The highlight was kept; still listening.";
    default:
      return "A piece of audio could not be processed. The highlight was kept; still listening.";
  }
}

/**
 * The confirmed position after a chunk answer: only POSITION_AVAILABLE moves it.
 * A8: an answer for a chunk at or before the one that set the current position
 * (late, repeated or out of order) never replaces it.
 */
export function nextConfirmed(current: ConfirmedPosition | null, update: TrackingUpdate): ConfirmedPosition | null {
  if (current !== null && current.sequence !== null && update.sequence_number <= current.sequence) {
    return current;
  }
  if (update.status === "POSITION_AVAILABLE" && update.position !== null && update.word_id !== null) {
    return { position: update.position, wordId: update.word_id, sequence: update.sequence_number };
  }
  return current;
}

/** A starting position the server already holds for a new session (resume_from_position). */
export function confirmedFromSession(session: SessionResponse): ConfirmedPosition | null {
  if (session.last_valid_position === null || session.last_valid_word_id === null) return null;
  return { position: session.last_valid_position, wordId: session.last_valid_word_id, sequence: null };
}

/** User-facing text for an outcome that stops the session. */
export function describeFailure(outcome: ApiOutcome<unknown>, during: "start" | "chunk" | "control"): RecitationFailure {
  if (outcome.kind === "network") {
    return {
      message:
        during === "start"
          ? "The server could not be reached, so no session was started and the microphone was not opened. Check that the server is running, then try again."
          : CONNECTION_LOST_MESSAGE,
      errorCode: null,
    };
  }
  if (outcome.kind === "bad-response") {
    return { message: `The server sent an unexpected response (HTTP ${outcome.status}). Sending was stopped.`, errorCode: null };
  }
  if (outcome.kind === "ok") {
    return { message: "Unexpected state.", errorCode: null };
  }
  const code = outcome.error.error_code;
  if (code === "PROVIDER_UNAVAILABLE" && during === "start" && outcome.error.details?.reason === REASON_SESSION_CAPACITY) {
    // Capacity, not a provider fault: say so, and do not claim recognition is missing.
    return { message: SERVER_BUSY_MESSAGE, errorCode: code };
  }
  if (code === "INTERNAL_ERROR" && during === "chunk") {
    // D-034: an unforeseen failure closes the session; the chunk is never treated as processed.
    return { message: INTERNAL_ERROR_MESSAGE, errorCode: code };
  }
  if (code === "INTERNAL_ERROR") {
    // A10: never show the server's text for an unexpected failure.
    return {
      message:
        during === "start"
          ? "An unexpected server error prevented starting a session. The microphone was not opened. Please try again."
          : "An unexpected server error stopped this session. Start a new session to continue.",
      errorCode: code,
    };
  }
  if (code === "PROVIDER_UNAVAILABLE" && during === "start") {
    return {
      message:
        "No speech recognition is available on the server yet, so recitation cannot be sent. The microphone was not opened.",
      errorCode: code,
    };
  }
  if (code === "SESSION_NOT_FOUND") {
    return { message: SESSION_NOT_FOUND_MESSAGE, errorCode: code };
  }
  if (code === "SESSION_NOT_ACTIVE") {
    return { message: SESSION_NOT_ACTIVE_MESSAGE, errorCode: code };
  }
  if (code === "SEQUENCE_GAP" || code === "DUPLICATE_SEQUENCE") {
    return { message: "Audio chunks went out of order, so sending was stopped. Start a new session.", errorCode: code };
  }
  return { message: outcome.error.message, errorCode: code };
}

export class RecitationController {
  private snap: RecitationSnapshot = { ...initialSnapshot, counts: emptyCounts() };
  private mic: MicCapture | null = null;
  private micState: MicState = "idle";
  private queue: Op[] = [];
  private inFlight = 0;
  private pumping: Promise<void> | null = null;
  private stopped = true; // no session is accepting audio
  private generation = 0;
  private readonly requireReal: boolean;
  private readonly retryDelays: readonly number[];
  private readonly maxBacklog: number;
  private readonly maxProviderFailures: number;
  private readonly maxConsecutiveRejections: number;
  private providerFailures = 0;
  private consecutiveRejections = 0;
  private readonly sleep: (ms: number) => Promise<void>;

  constructor(
    private readonly createEnvironment: () => AudioEnvironment,
    private readonly fetchImpl: HttpFetch,
    private readonly onChange: (snapshot: RecitationSnapshot) => void,
    options: RecitationOptions = {},
  ) {
    this.requireReal = options.requireReal ?? false;
    this.retryDelays = options.retryDelaysMs ?? [250, 1000];
    this.maxBacklog = options.maxBacklog ?? (this.requireReal ? 40 : 20);
    this.maxProviderFailures = options.maxProviderFailures ?? 3;
    this.maxConsecutiveRejections = options.maxConsecutiveRejections ?? 10;
    this.sleep = options.sleep ?? ((ms) => new Promise((resolve) => setTimeout(resolve, ms)));
  }

  get snapshot(): RecitationSnapshot {
    return this.snap;
  }

  /** Resolves when everything queued so far has been answered (or abandoned). */
  idle(): Promise<void> {
    return this.pumping ?? Promise.resolve();
  }

  /** Create a session for `passageId`, then open the microphone. Call from a user action. */
  async start(passageId: PassageId, resumePosition?: number): Promise<void> {
    if (this.snap.phase !== "idle" && this.snap.phase !== "failed") return;
    const generation = ++this.generation;
    await this.idle(); // let a previous session's last chunks and end call finish
    if (generation !== this.generation) return;
    this.queue = [];
    this.providerFailures = 0;
    this.consecutiveRejections = 0;
    // A10: a new session starts clean: no highlight, failure or status from the old one.
    this.update({
      ...initialSnapshot,
      counts: emptyCounts(),
      stats: emptyStats(passageId),
      tajweed: { kind: "none" },
      phase: "starting",
    });
    const created = await createSession(this.fetchImpl, passageId, resumePosition);
    if (generation !== this.generation) {
      // Stopped while the session was being created: release it on the server.
      if (created.kind === "ok") void endSession(this.fetchImpl, created.body.session_id);
      return;
    }
    if (created.kind !== "ok") {
      this.update({ phase: "failed", failure: describeFailure(created, "start") });
      return;
    }
    if (created.body.provider.kind === "SCRIPTED" && this.requireReal) {
      void endSession(this.fetchImpl, created.body.session_id);
      this.update({phase:"failed",failure:{message:"Speech recognition is unavailable. Please restart the local recognizer.",errorCode:null}});
      return;
    }
    this.stopped = false;
    this.update({
      session: created.body,
      confirmed: confirmedFromSession(created.body),
      latestStatus: created.body.latest_status,
    });
    const mic = new MicCapture(this.createEnvironment(), {
      onChunk: (chunk) => this.onChunk(generation, chunk),
      onStateChange: (state, error) => this.onMicState(generation, state, error),
    }, created.body.provider.provider_id === "ctc-baseline" ? 4000 : undefined);
    this.mic = mic;
    await mic.start();
  }

  pause(): void {
    if (this.snap.phase === "recording") this.mic?.pause(); // A5 emits the partial chunk first
  }

  resume(): void {
    if (this.snap.phase !== "paused" || this.stopped) return;
    this.update({ phase: "resuming", micError: null });
    void this.mic?.resume();
  }

  /** Stop recording, send what is left, then end the session. */
  async stop(): Promise<void> {
    const phase = this.snap.phase;
    if (phase === "idle" || phase === "stopping") return this.idle();
    if (phase === "failed") {
      this.releaseMic();
      return this.idle();
    }
    if (phase === "starting" && !this.snap.session) {
      this.generation++; // the pending create is ended when it returns
      this.update({ phase: "idle" });
      return;
    }
    this.update({ phase: "stopping" });
    this.mic?.stop(); // emits the final partial chunk into the queue
    this.releaseMic();
    this.finishSession();
    await this.idle();
    if (this.snap.phase === "stopping") this.update({ phase: "idle" });
  }

  /** Component unmount: release the microphone and end the session (best effort). */
  dispose(): void {
    this.generation++;
    this.releaseMic();
    const session = this.snap.session;
    if (!this.stopped && session) {
      this.stopped = true;
      this.queue = [];
      void endSession(this.fetchImpl, session.session_id);
    }
  }

  // -- microphone events ---------------------------------------------------------------

  private onMicState(generation: number, state: MicState, error: MicError | null): void {
    if (generation !== this.generation) return;
    const previous = this.micState;
    this.micState = state;
    if (this.stopped) return;
    if (state === "recording") {
      if (previous === "resuming") this.enqueue({ kind: "resume" }); // before any new chunk
      this.update({ phase: "recording", micError: null });
    } else if (state === "paused") {
      if (previous === "recording") this.enqueue({ kind: "pause" }); // after the partial chunk
      this.update({ phase: "paused", micError: error });
    } else if (state === "error") {
      // The microphone failed (start refused, or disconnected): send what was
      // captured, then end the session.
      this.releaseMic();
      this.finishSession();
      this.update({
        phase: "failed",
        micError: error,
        failure: { message: error?.userMessage ?? "The microphone stopped.", errorCode: null },
      });
    }
  }

  private onChunk(generation: number, chunk: CapturedChunk): void {
    if (generation !== this.generation) return;
    const counts = { ...this.snap.counts, captured: this.snap.counts.captured + 1 };
    const stats = this.snap.stats;
    this.update({
      stats: { ...stats, audioSeconds: stats.audioSeconds + chunk.body.byteLength / 32000 },
      inputLevelDb: chunkLevelDb(chunk.body),
    });
    if (this.stopped) {
      this.update({ counts: { ...counts, unconfirmed: counts.unconfirmed + 1 } });
      return;
    }
    this.update({ counts });
    if (this.countPending() >= this.maxBacklog) {
      this.abandon({
        message: "The server is not keeping up with the audio, so sending was stopped.",
        errorCode: null,
      });
      this.update({ counts: { ...this.snap.counts, unconfirmed: this.snap.counts.unconfirmed + 1 } });
      return;
    }
    this.enqueue({ kind: "chunk", chunk });
  }

  // -- the ordered queue ---------------------------------------------------------------

  private finishSession(): void {
    if (!this.stopped) {
      this.enqueue({ kind: "end" });
      this.stopped = true;
    }
  }

  private enqueue(op: Op): void {
    this.queue.push(op);
    this.refreshPending();
    if (!this.pumping) {
      this.pumping = this.pump().finally(() => {
        this.pumping = null;
      });
    }
  }

  private async pump(): Promise<void> {
    while (this.queue.length > 0) {
      const op = this.queue.shift()!;
      if (op.kind === "chunk") this.inFlight = 1;
      try {
        await this.run(op);
      } finally {
        this.inFlight = 0;
        this.refreshPending();
      }
    }
  }

  private async withRetry<T>(request: () => Promise<ApiOutcome<T>>): Promise<{ outcome: ApiOutcome<T>; retried: boolean }> {
    let outcome = await request();
    let retried = false;
    for (const delay of this.retryDelays) {
      if (outcome.kind !== "network") break;
      if (!this.snap.reconnecting) this.update({ reconnecting: true });
      await this.sleep(delay);
      retried = true;
      outcome = await request();
    }
    if (this.snap.reconnecting) this.update({ reconnecting: false });
    return { outcome, retried };
  }

  private finishSpeech(result: {tail_text?: string; last_valid_position: number | null; last_valid_word_id: string | null}): void {
    const { tail_text, last_valid_position: position, last_valid_word_id: wordId } = result;
    // The final window revises the partial decode, even when it was nonempty.
    if (tail_text?.trim()) this.update({ heard: tail_text.trim() });
    if (this.snap.session?.provider.provider_id !== "ctc-baseline" || !wordId || position === null ||
        this.snap.confirmed?.wordId === wordId || !this.snap.lastUpdate) return;
    const stats = this.snap.stats;
    this.update({
      confirmed: {position, wordId, sequence: this.snap.lastUpdate.sequence_number},
      stats: stats.trackedPositions.includes(position) ? stats :
        {...stats, trackedPositions: [...stats.trackedPositions, position]},
    });
  }

  private async run(op: Op): Promise<void> {
    const session = this.snap.session;
    if (!session) return;
    const id = session.session_id;
    if (op.kind === "chunk") {
      const { outcome, retried } = await this.withRetry(() => submitChunk(this.fetchImpl, id, op.chunk));
      const counts = this.snap.counts;
      if (outcome.kind === "ok") {
        this.providerFailures = 0;
        this.consecutiveRejections = 0;
        const confirmed = nextConfirmed(this.snap.confirmed, outcome.body);
        const heard = outcome.body.interim_text?.trim() || nextHeard(this.snap.heard, outcome.body);
        const stats = this.snap.stats;
        const status = outcome.body.status;
        const tracked =
          confirmed && confirmed !== this.snap.confirmed && !stats.trackedPositions.includes(confirmed.position)
            ? [...stats.trackedPositions, confirmed.position]
            : stats.trackedPositions;
        this.update({
          stats: {
            ...stats,
            statusCounts: { ...stats.statusCounts, [status]: (stats.statusCounts[status] ?? 0) + 1 },
            trackedPositions: tracked,
          },
          lastUpdate: outcome.body,
          // F-05: marks only from an answer that is also accepted as the new position.
          mistakes: nextMarks(this.snap.mistakes, this.snap.confirmed?.sequence ?? null, outcome.body, heard),
          heard,
          confirmed,
          latestStatus: outcome.body.status,
          counts: { ...counts, confirmed: counts.confirmed + 1 },
          activity: nextActivity(this.snap.activity, {
            sequence: outcome.body.sequence_number,
            atS: op.chunk.streamStartMs / 1000,
            kind: status,
            wordId: status === "POSITION_AVAILABLE" ? outcome.body.word_id : null,
            position: status === "POSITION_AVAILABLE" ? outcome.body.position : null,
            reason: outcome.body.uncertainty_reason ?? null,
            errorCode: null,
          }),
        });
      } else if (outcome.kind === "error" && outcome.error.recitation?.sequence_number === op.chunk.index) {
        // Received and consumed by the server, but not processed successfully.
        const code = outcome.error.error_code;
        this.update({
          counts: { ...counts, rejected: counts.rejected + 1 },
          latestStatus: outcome.error.recitation.status, // the confirmed position is kept
          lastRejection: { sequence: op.chunk.index, errorCode: code, message: describeRejection(code) },
          activity: nextActivity(this.snap.activity, {
            sequence: op.chunk.index,
            atS: op.chunk.streamStartMs / 1000,
            kind: "REJECTED",
            wordId: null,
            position: null,
            reason: null,
            errorCode: code,
          }),
        });
        this.providerFailures = PROVIDER_FAILURE_CODES.has(code) ? this.providerFailures + 1 : 0;
        this.consecutiveRejections += 1;
        // A10: do not keep sending audio to a recogniser that keeps failing.
        if (this.providerFailures >= this.maxProviderFailures) {
          this.abandon({ message: PROVIDER_GAVE_UP_MESSAGE, errorCode: code });
        } else if (this.consecutiveRejections >= this.maxConsecutiveRejections) {
          this.abandon({ message: TOO_MANY_REJECTIONS_MESSAGE, errorCode: code });
        }
      } else if (outcome.kind === "error" && outcome.error.error_code === "DUPLICATE_SEQUENCE" && retried) {
        // An earlier attempt reached the server but its answer was lost.
        this.update({ counts: { ...counts, confirmed: counts.confirmed + 1 } });
      } else {
        this.update({ counts: { ...counts, unconfirmed: counts.unconfirmed + 1 } });
        this.abandon(describeFailure(outcome, "chunk"), outcome);
      }
      return;
    }
    if (op.kind === "end") {
      const { outcome } = await this.withRetry(() => endSession(this.fetchImpl, id));
      if (outcome.kind === "network") {
        this.update({ notice: "The server could not be told that the session ended; it will expire it automatically." });
      }
      if (outcome.kind === "ok") this.finishSpeech(outcome.body);
      this.update({ stats: { ...this.snap.stats, ended: true } });
      await this.loadTajweed(id);
      return;
    }
    const call = op.kind === "pause" ? pauseSession : resumeSession;
    const { outcome } = await this.withRetry(() => call(this.fetchImpl, id));
    if (outcome.kind === "ok") {
      this.update({ session: outcome.body, latestStatus: outcome.body.latest_status });
      if (op.kind === "pause") { this.finishSpeech(outcome.body); await this.loadTajweed(id); }
    } else {
      this.abandon(describeFailure(outcome, "control"), outcome);
    }
  }

  /** API-19. A failure is shown as "could not load", never as an assessment. */
  private async loadTajweed(sessionId: string): Promise<void> {
    if (Object.keys(this.snap.stats.statusCounts).length === 0) return; // no audio was processed
    this.update({ tajweed: { kind: "loading" } });
    const outcome = await getTajweed(this.fetchImpl, sessionId);
    if (this.snap.session?.session_id !== sessionId) return; // a newer session started
    this.update({
      tajweed: outcome.kind === "ok" ? { kind: "ok", report: outcome.body } : { kind: "error", message: TAJWEED_FETCH_FAILED },
    });
  }

  /** Stop transmission for good: release the microphone and drop what is queued. */
  private abandon(failure: RecitationFailure, outcome?: ApiOutcome<unknown>): void {
    if (this.snap.phase === "failed" && this.stopped && this.queue.length === 0) {
      return;
    }
    const wasStopped = this.stopped;
    this.stopped = true;
    const dropped = this.queue.filter((op) => op.kind === "chunk").length;
    this.queue = [];
    this.releaseMic(); // A5 may emit a last chunk: counted as unconfirmed
    const counts = this.snap.counts;
    this.update({
      phase: "failed",
      failure,
      // Only a request already in flight can still be answered.
      counts: { ...counts, unconfirmed: counts.unconfirmed + dropped, pending: this.inFlight },
    });
    const session = this.snap.session;
    const gone = outcome?.kind === "error" && SESSION_GONE.has(outcome.error.error_code);
    if (session && !gone && !wasStopped) {
      void endSession(this.fetchImpl, session.session_id); // best effort; the server also expires it
    }
  }

  private releaseMic(): void {
    const mic = this.mic;
    this.mic = null;
    mic?.dispose();
  }

  private countPending(): number {
    return this.queue.filter((op) => op.kind === "chunk").length + this.inFlight;
  }

  private refreshPending(): void {
    const pending = this.countPending();
    if (pending !== this.snap.counts.pending) {
      this.update({ counts: { ...this.snap.counts, pending } });
    }
  }

  private update(patch: Partial<RecitationSnapshot>): void {
    this.snap = { ...this.snap, ...patch };
    this.onChange(this.snap);
  }
}
