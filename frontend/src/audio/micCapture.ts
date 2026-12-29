// Microphone capture controller (Implementation Phase 1, A5).
//
// Browser audio → mono → 16 kHz → signed 16-bit → big-endian L16 chunks of
// about 0.5 s. Separate from recognition, alignment and the API: chunks go to
// the `onChunk` handler, and A6/A7 decide what to do with them.
//
// Privacy:
// - The microphone is requested only by start(), which the UI calls on an
//   explicit user action; constructing a MicCapture touches no browser API.
// - Audio is kept in memory only, in the current chunk being filled; it is
//   never stored, logged or uploaded here.
// - pause(), stop(), dispose(), errors and disconnection release the stream's
//   tracks (the browser's recording indicator turns off), the AudioContext,
//   the worklet or ScriptProcessor and all buffers.
//
// Lifecycle:
//   idle → requesting → recording → (pause) paused → (resume) resuming → recording
//   recording/paused/resuming → (stop) idle;  failures → error.
// A recording is one session of chunks. Pause emits the partial chunk and
// releases the microphone completely; nothing is captured while paused. Resume
// (an explicit user action) asks for the microphone again and builds a fresh
// graph; chunk numbering and the stream position continue. If the microphone
// cannot be reopened, the session stays paused with the error, so the user can
// retry Resume or Stop. Stream offsets count captured samples only, so paused
// time is excluded.

import { ChunkAssembler, type CapturedChunk, type ChunkEnd } from "./chunker.ts";
import { asMicError, MicError } from "./micErrors.ts";
import { downmixToMono, floatsToInt16, InvalidAudioError, StreamingResampler } from "./pcm.ts";

export type MicState = "idle" | "requesting" | "recording" | "paused" | "resuming" | "error";

/** An open microphone stream. */
export interface MicStream {
  /** Stop every track (releases the device and the browser's recording indicator). */
  stop(): void;
  /** Called once if the device ends unexpectedly (unplugged, revoked). */
  onEnded(callback: () => void): void;
}

/** Receives audio frames from the graph: one Float32Array per channel. */
export interface FrameSink {
  frames(channels: Float32Array[]): void;
  failed(error: unknown): void;
}

/** The running audio graph for one stream. */
export interface AudioGraph {
  readonly sampleRate: number;
  /** Disconnect every node and close the AudioContext. */
  close(): void;
}

/** What MicCapture needs from the browser; injectable for tests. */
export interface AudioEnvironment {
  /** Throws MicError("UNSUPPORTED") if capture cannot work here. */
  assertSupported(): void;
  /** getUserMedia; rejects with a MicError. */
  requestMicrophone(): Promise<MicStream>;
  /** Build the graph that feeds `sink`; rejects with a MicError. */
  openGraph(stream: MicStream, sink: FrameSink): Promise<AudioGraph>;
  /** Monotonic client clock in ms (performance.now). */
  now(): number;
}

export interface MicCaptureHandlers {
  onChunk(chunk: CapturedChunk): void;
  onStateChange?(state: MicState, error: MicError | null): void;
}

export interface MicCaptureStats {
  readonly chunks: number;
  readonly samples: number;
  readonly nativeSampleRate: number | null;
  /** Input samples outside [-1, 1] that were clamped (a count, not audio). */
  readonly clampedSamples: number;
}

interface Active {
  readonly generation: number;
  stream: MicStream | null;
  graph: AudioGraph | null;
  resampler: StreamingResampler | null;
}

export class MicCapture {
  private stateValue: MicState = "idle";
  private errorValue: MicError | null = null;
  private generation = 0;
  private active: Active | null = null;
  private assembler = new ChunkAssembler();
  private pending: Promise<void> | null = null;
  private nativeRate: number | null = null;
  private clamped = 0;
  private handlers: MicCaptureHandlers | null;

  constructor(
    private readonly env: AudioEnvironment,
    handlers: MicCaptureHandlers,
    private readonly chunkSamples?: number,
  ) {
    this.handlers = handlers;
  }

  get state(): MicState {
    return this.stateValue;
  }

  get error(): MicError | null {
    return this.errorValue;
  }

  /** True while the microphone stream is held (recording, or being opened). */
  get holdsMicrophone(): boolean {
    return this.active?.stream != null;
  }

  get stats(): MicCaptureStats {
    return {
      chunks: this.assembler.chunkCount,
      samples: this.assembler.totalSamples,
      nativeSampleRate: this.nativeRate,
      clampedSamples: this.clamped,
    };
  }

  /**
   * Ask for the microphone and start a new recording. Call only from an explicit
   * user action. While a start or resume is in progress the same promise is
   * returned, and while recording or paused it does nothing, so a double click
   * never opens a second stream. Never rejects: failures end in state "error".
   */
  start(): Promise<void> {
    if (this.pending) {
      return this.pending;
    }
    if (this.stateValue !== "idle" && this.stateValue !== "error") {
      return Promise.resolve();
    }
    this.assembler = new ChunkAssembler(this.chunkSamples);
    this.nativeRate = null;
    this.clamped = 0;
    return this.acquire("requesting");
  }

  /**
   * Emit the partial chunk and release the microphone completely (tracks
   * stopped, graph closed). The session's chunk numbering and position are kept.
   */
  pause(): void {
    if (this.stateValue !== "recording" || !this.active) {
      return;
    }
    this.endSegment("pause");
    this.generation++; // late frames from the closed graph are ignored
    this.release();
    this.setState("paused", null);
  }

  /**
   * Reopen the microphone (an explicit user action) with a fresh graph and
   * continue the same session. Never rejects: if the microphone cannot be
   * reopened, the session stays paused with the error.
   */
  resume(): Promise<void> {
    if (this.pending) {
      return this.pending;
    }
    if (this.stateValue !== "paused") {
      return Promise.resolve();
    }
    return this.acquire("resuming");
  }

  /** Stop recording, emit any partial chunk and release everything. Idempotent. */
  stop(): void {
    if (this.stateValue === "recording") {
      this.endSegment("stop");
    }
    this.generation++; // invalidates a pending start/resume and late frames
    this.release();
    if (this.stateValue !== "idle") {
      this.setState("idle", null);
    }
  }

  /** stop() and detach the handlers (component unmount). Safe to repeat. */
  dispose(): void {
    this.stop();
    this.handlers = null;
  }

  // -- internals ---------------------------------------------------------------------

  private acquire(phase: "requesting" | "resuming"): Promise<void> {
    this.pending = this.doAcquire(phase).finally(() => {
      this.pending = null;
    });
    return this.pending;
  }

  private async doAcquire(phase: "requesting" | "resuming"): Promise<void> {
    const generation = ++this.generation;
    const active: Active = { generation, stream: null, graph: null, resampler: null };
    this.active = active;
    this.setState(phase, null);
    try {
      this.env.assertSupported();
      const stream = await this.env.requestMicrophone();
      if (!this.isCurrent(generation)) {
        stream.stop(); // stopped while the permission prompt was open
        return;
      }
      active.stream = stream;
      stream.onEnded(() => this.handleEnded(generation));
      const graph = await this.env.openGraph(stream, {
        frames: (channels) => this.handleFrames(generation, channels),
        failed: (error) => this.handleFailure(generation, asMicError(error)),
      });
      if (!this.isCurrent(generation)) {
        graph.close();
        return;
      }
      active.graph = graph;
      if (!Number.isInteger(graph.sampleRate) || graph.sampleRate < 3000 || graph.sampleRate > 768000) {
        throw new MicError("UNSUPPORTED", `sample rate ${graph.sampleRate}`);
      }
      // A fresh resampler per graph: the device (and its rate) may differ after a resume.
      this.nativeRate = graph.sampleRate;
      active.resampler = new StreamingResampler(graph.sampleRate);
      this.setState("recording", null);
    } catch (error) {
      if (!this.isCurrent(generation)) {
        return;
      }
      this.generation++;
      this.release();
      // A failed resume keeps the session (paused, with the error); a failed start ends it.
      this.setState(phase === "resuming" ? "paused" : "error", asMicError(error));
    }
  }

  private isCurrent(generation: number): boolean {
    return this.active !== null && this.active.generation === generation && this.generation === generation;
  }

  private handleFrames(generation: number, channels: Float32Array[]): void {
    if (!this.isCurrent(generation) || this.stateValue !== "recording") {
      return; // late frames from an old graph: not recorded
    }
    const resampler = this.active?.resampler;
    if (!resampler) {
      return;
    }
    try {
      const mono = downmixToMono(channels);
      if (mono.length === 0) {
        return;
      }
      for (let i = 0; i < mono.length; i++) {
        if (mono[i] > 1 || mono[i] < -1) {
          this.clamped++;
        }
      }
      if (!this.assembler.inSegment) {
        // Capture time of this frame's first sample, on the client clock (D-026).
        this.assembler.beginSegment(this.env.now() - (mono.length * 1000) / resampler.inRate);
      }
      this.deliver(this.assembler.push(floatsToInt16(resampler.push(mono))));
    } catch (error) {
      const code = error instanceof InvalidAudioError ? "INVALID_AUDIO" : "PROCESSING_FAILED";
      this.handleFailure(generation, asMicError(error, code));
    }
  }

  private handleEnded(generation: number): void {
    if (!this.isCurrent(generation)) {
      return;
    }
    if (this.stateValue === "recording") {
      this.fail(new MicError("DEVICE_DISCONNECTED"), "disconnect");
    } else if (this.stateValue === "requesting" || this.stateValue === "resuming") {
      // The device went away while the graph was being built.
      const resuming = this.stateValue === "resuming";
      this.generation++;
      this.release();
      this.setState(resuming ? "paused" : "error", new MicError("DEVICE_DISCONNECTED"));
    }
  }

  private handleFailure(generation: number, error: MicError): void {
    if (this.isCurrent(generation) && this.stateValue === "recording") {
      this.fail(error, "error");
    }
  }

  /** Emit what was validly captured, release everything and report the error. */
  private fail(error: MicError, end: Exclude<ChunkEnd, "full">): void {
    try {
      this.endSegment(end);
    } catch {
      // The audio pipeline is already broken; nothing more can be recovered.
    }
    this.generation++;
    this.release();
    this.setState("error", error);
  }

  private endSegment(end: Exclude<ChunkEnd, "full">): void {
    const resampler = this.active?.resampler;
    if (resampler && this.assembler.inSegment) {
      this.deliver(this.assembler.push(floatsToInt16(resampler.flush())));
    } else {
      resampler?.flush();
    }
    const last = this.assembler.flush(end);
    if (last) {
      this.deliver([last]);
    }
  }

  private deliver(chunks: CapturedChunk[]): void {
    for (const chunk of chunks) {
      this.handlers?.onChunk(chunk);
    }
  }

  /** Release the stream, graph and resampler. Safe to call repeatedly. */
  private release(): void {
    const active = this.active;
    this.active = null;
    if (!active) {
      return;
    }
    try {
      active.graph?.close();
    } catch {
      // Closing an already-closed graph is harmless.
    }
    try {
      active.stream?.stop();
    } catch {
      // Same for tracks that already ended.
    }
    active.graph = null;
    active.stream = null;
    active.resampler = null;
  }

  private setState(state: MicState, error: MicError | null): void {
    this.stateValue = state;
    this.errorValue = error;
    this.handlers?.onStateChange?.(state, error);
  }
}
