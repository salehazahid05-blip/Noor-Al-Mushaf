// Browser audio environment for MicCapture (Implementation Phase 1, A5).
//
// getUserMedia → MediaStreamAudioSourceNode → AudioWorklet tap (or the older
// ScriptProcessorNode where AudioWorklet is missing) → zero-gain node →
// destination. The zero gain keeps the graph running without playing the
// microphone back through the speakers. The AudioContext runs at the device's
// native rate; resampling to 16 kHz is done in pcm.ts, so every browser gets the
// same conversion.
//
// Nothing here runs until MicCapture.start() calls it. No audio is logged,
// stored or sent anywhere; frames go only to the FrameSink.

import type { AudioEnvironment, AudioGraph, FrameSink, MicStream } from "./micCapture.ts";
import { MicError, micErrorFromGetUserMedia } from "./micErrors.ts";

const WORKLET_NAME = "noor-mic-tap";
/** Frames per message from the worklet: 512 (about 11 ms at 48 kHz). */
const WORKLET_BATCH = 512;
const SCRIPT_PROCESSOR_FRAMES = 4096;

// Runs in the AudioWorkletGlobalScope. It copies input frames, batches them and
// posts them to the main thread; it never outputs the microphone.
export const WORKLET_SOURCE = `
class NoorMicTap extends AudioWorkletProcessor {
  constructor() {
    super();
    this.batch = null;
    this.filled = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || input[0].length === 0) {
      return true;
    }
    const frames = input[0].length;
    if (this.batch === null || this.batch.length !== input.length) {
      this.batch = input.map(() => new Float32Array(${WORKLET_BATCH}));
      this.filled = 0;
    }
    let offset = 0;
    while (offset < frames) {
      const take = Math.min(${WORKLET_BATCH} - this.filled, frames - offset);
      for (let c = 0; c < input.length; c++) {
        this.batch[c].set(input[c].subarray(offset, offset + take), this.filled);
      }
      this.filled += take;
      offset += take;
      if (this.filled === ${WORKLET_BATCH}) {
        this.port.postMessage(this.batch, this.batch.map((b) => b.buffer));
        this.batch = input.map(() => new Float32Array(${WORKLET_BATCH}));
        this.filled = 0;
      }
    }
    return true;
  }
}
registerProcessor("${WORKLET_NAME}", NoorMicTap);
`;

/** Microphone constraints: raw voice, without the browser's call-oriented processing. */
/** Called only by an explicit practice recording action. */
export function requestComparisonMic(): Promise<MediaStream> {
  return navigator.mediaDevices.getUserMedia({audio:true});
}

export const MIC_CONSTRAINTS: MediaStreamConstraints = {
  audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  video: false,
};

// The subset of browser globals used, so tests can supply fakes.
type AudioContextCtor = new () => AudioContext;
export interface BrowserGlobals {
  navigator?: { mediaDevices?: Pick<MediaDevices, "getUserMedia"> };
  AudioContext?: AudioContextCtor;
  webkitAudioContext?: AudioContextCtor;
  AudioWorkletNode?: typeof AudioWorkletNode;
  Blob?: typeof Blob;
  URL?: Pick<typeof URL, "createObjectURL" | "revokeObjectURL">;
  isSecureContext?: boolean;
  performance?: { now(): number };
}

function wrapStream(stream: MediaStream): MicStream {
  const tracks = stream.getAudioTracks();
  return {
    stop() {
      for (const track of stream.getTracks()) {
        track.stop();
      }
    },
    onEnded(callback) {
      let fired = false;
      const once = () => {
        if (!fired) {
          fired = true;
          callback();
        }
      };
      for (const track of tracks) {
        track.addEventListener("ended", once);
      }
    },
  };
}

export function createBrowserAudioEnvironment(
  globals: BrowserGlobals = globalThis as unknown as BrowserGlobals,
): AudioEnvironment {
  const streams = new WeakMap<MicStream, MediaStream>();
  const contextCtor = () => globals.AudioContext ?? globals.webkitAudioContext;

  return {
    assertSupported() {
      if (globals.isSecureContext === false) {
        throw new MicError("UNSUPPORTED", "not a secure context");
      }
      if (typeof globals.navigator?.mediaDevices?.getUserMedia !== "function") {
        throw new MicError("UNSUPPORTED", "getUserMedia is not available");
      }
      if (typeof contextCtor() !== "function") {
        throw new MicError("UNSUPPORTED", "Web Audio is not available");
      }
    },

    async requestMicrophone() {
      const mediaDevices = globals.navigator?.mediaDevices;
      if (!mediaDevices) {
        throw new MicError("UNSUPPORTED");
      }
      let stream: MediaStream;
      try {
        stream = await mediaDevices.getUserMedia(MIC_CONSTRAINTS);
      } catch (error) {
        throw micErrorFromGetUserMedia(error);
      }
      if (stream.getAudioTracks().length === 0) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        throw new MicError("NO_MICROPHONE");
      }
      const wrapped = wrapStream(stream);
      streams.set(wrapped, stream);
      return wrapped;
    },

    async openGraph(micStream: MicStream, sink: FrameSink): Promise<AudioGraph> {
      const stream = streams.get(micStream);
      const Ctor = contextCtor();
      if (!stream || !Ctor) {
        throw new MicError("UNSUPPORTED");
      }
      let context: AudioContext;
      try {
        context = new Ctor();
      } catch {
        throw new MicError("PROCESSING_FAILED", "could not create an AudioContext");
      }
      const cleanups: Array<() => void> = [];
      const closeAll = () => {
        while (cleanups.length > 0) {
          try {
            cleanups.pop()?.();
          } catch {
            // Already disconnected or closed.
          }
        }
        if (context.state !== "closed") {
          void context.close().catch(() => undefined);
        }
      };
      try {
        const source = context.createMediaStreamSource(stream);
        const mute = context.createGain();
        mute.gain.value = 0;
        mute.connect(context.destination);
        cleanups.push(() => mute.disconnect(), () => source.disconnect());

        const canWorklet =
          typeof globals.AudioWorkletNode === "function" &&
          context.audioWorklet !== undefined &&
          typeof globals.Blob === "function" &&
          typeof globals.URL?.createObjectURL === "function";
        if (canWorklet) {
          const url = globals.URL!.createObjectURL(
            new globals.Blob!([WORKLET_SOURCE], { type: "application/javascript" }),
          );
          try {
            await context.audioWorklet.addModule(url);
          } finally {
            globals.URL!.revokeObjectURL(url);
          }
          const node = new globals.AudioWorkletNode!(context, WORKLET_NAME, {
            numberOfInputs: 1,
            numberOfOutputs: 1,
          });
          node.port.onmessage = (event: MessageEvent<Float32Array[]>) => sink.frames(event.data);
          node.onprocessorerror = () => sink.failed(new MicError("PROCESSING_FAILED", "audio worklet error"));
          source.connect(node);
          node.connect(mute);
          cleanups.push(() => {
            node.port.onmessage = null;
            node.onprocessorerror = null;
            node.disconnect();
          });
        } else if (typeof context.createScriptProcessor === "function") {
          const channels = Math.max(1, source.channelCount || 1);
          const node = context.createScriptProcessor(SCRIPT_PROCESSOR_FRAMES, channels, 1);
          node.onaudioprocess = (event: AudioProcessingEvent) => {
            const input = event.inputBuffer;
            const frames: Float32Array[] = [];
            for (let c = 0; c < input.numberOfChannels; c++) {
              frames.push(input.getChannelData(c).slice());
            }
            sink.frames(frames);
          };
          source.connect(node);
          node.connect(mute);
          cleanups.push(() => {
            node.onaudioprocess = null;
            node.disconnect();
          });
        } else {
          throw new MicError("UNSUPPORTED", "no audio processing node is available");
        }

        if (context.state === "suspended") {
          await context.resume();
        }
      } catch (error) {
        closeAll();
        throw error instanceof MicError ? error : new MicError("PROCESSING_FAILED");
      }

      return { sampleRate: context.sampleRate, close: closeAll };
    },

    now() {
      return globals.performance?.now() ?? Date.now();
    },
  };
}
