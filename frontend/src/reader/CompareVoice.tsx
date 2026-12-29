import { useEffect, useRef, useState } from "react";

import { requestComparisonMic } from "../audio/browserAudio.ts";

type Props = {
  disabled: boolean;
  onCapture: (active: boolean) => void;
  pauseReference: () => void;
};

/** A single, in-memory practice take. Nothing is sent to a speech service. */
export function CompareVoice({ disabled, onCapture, pauseReference }: Props) {
  const [status, setStatus] = useState<"idle" | "opening" | "recording">("idle");
  const [error, setError] = useState("");
  const [clip, setClip] = useState("");
  const [review, setReview] = useState("");
  const active = useRef<MediaRecorder | null>(null);
  const playback = useRef<HTMLAudioElement>(null);
  const generation = useRef(0);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    const audio = playback.current;
    return () => {
      audio?.pause();
      if (clip) URL.revokeObjectURL(clip);
    };
  }, [clip]);

  useEffect(() => () => {
    generation.current++;
    window.clearTimeout(timer.current);
    const recorder = active.current;
    active.current = null;
    if (recorder?.state === "recording") recorder.stop();
    recorder?.stream.getTracks().forEach(track => track.stop());
    onCapture(false);
  }, [onCapture]);

  function stop() {
    const recorder = active.current;
    if (recorder?.state === "recording") recorder.stop();
    recorder?.stream.getTracks().forEach(track => track.stop());
    window.clearTimeout(timer.current);
  }

  async function start() {
    const attempt = ++generation.current;
    setError("");
    setReview("");
    setClip("");
    setStatus("opening");
    pauseReference();
    onCapture(true);
    let stream: MediaStream | undefined;
    try {
      stream = await requestComparisonMic();
      if (attempt !== generation.current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      const recorder = new MediaRecorder(stream);
      active.current = recorder;
      const parts: Blob[] = [];
      recorder.ondataavailable = event => {
        if (event.data.size && attempt === generation.current) parts.push(event.data);
      };
      recorder.onstop = () => {
        recorder.stream.getTracks().forEach(track => track.stop());
        if (attempt !== generation.current) return;
        window.clearTimeout(timer.current);
        active.current = null;
        if (parts.length) setClip(URL.createObjectURL(new Blob(parts, { type: recorder.mimeType })));
        else setError("No audio captured. Try again.");
        setStatus("idle");
        onCapture(false);
      };
      recorder.start();
      setStatus("recording");
      timer.current = window.setTimeout(stop, 60000);
    } catch {
      stream?.getTracks().forEach(track => track.stop());
      if (attempt !== generation.current) return;
      setError("Cannot record here. Check microphone access and browser support.");
      onCapture(false);
      setStatus("idle");
    }
  }

  return (
    <section className="compare-voice">
      <h3>Compare your recitation</h3>
      <p>Record up to one minute in this tab. Your take stays in memory and clears when you leave or change ayah.</p>
      <button type="button" className="btn btn-primary" disabled={disabled || status === "opening"}
        onClick={status === "recording" ? stop : start}>
        {status === "opening" ? "Opening microphone…" : status === "recording" ? "Stop recording" : clip ? "Record again" : "Record my voice"}
      </button>
      {error && <p role="alert">{error}</p>}
      {clip && <>
        <audio controls ref={playback} src={clip} onPlay={pauseReference} aria-label="Your practice take" />
        <button className="btn btn-ghost" onClick={() => { setClip(""); setReview(""); }}>Discard take</button>
        <p>How did your vowel lengths compare?</p>
        <div className="study-row">
          {["Similar", "Shorter", "Longer", "Unsure"].map(answer =>
            <button className="btn btn-ghost" key={answer} aria-pressed={review === answer}
              onClick={() => setReview(answer)}>{answer}</button>)}
        </div>
        {review && <p role="status">{review === "Similar" ? "Try the next ayah at the same pace." :
          "Listen to the reference at 0.75×. Then return to 1× and try again with your teacher."}</p>}
      </>}
    </section>
  );
}
