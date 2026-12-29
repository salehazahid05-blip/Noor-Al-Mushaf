import { useEffect, useRef, useState } from "react";
import { CompareVoice } from "./CompareVoice.tsx";
import { chaptersForPractice, verseForPractice } from "./studyText.ts";
import type { SurahSummary } from "../api/contracts.ts";
import { TOKEN_KEY } from "../settings/storageController.ts";
import { Card } from "../shell/pages.tsx";
import { recordingUrl, QARIS, urduAction, withNames } from "./studyTools.ts";

type Speech = {
  lang: string; continuous: boolean; interimResults: boolean;
  start(): void; abort(): void; onend(): void; onerror(): void;
  onresult(event: { results: ArrayLike<{ isFinal:boolean; 0: { transcript:string; confidence:number } }> }): void;
};
function Urdu({ run, disabled }: {run:(action:string, resume?:boolean)=>boolean; disabled:boolean}) {
  const [message, setMessage] = useState("");
  const [text,setText] = useState("");
  const [listening,setListening] = useState(false);
  const active = useRef<Speech|null>(null);
  const resume = useRef(false);
  const current = useRef(run); current.current=run;
  useEffect(() => { if(disabled)setListening(false); }, [disabled]);
  useEffect(() => () => { const mic=active.current; active.current=null; mic?.abort(); }, [disabled]);
  function execute(s:string, continuePlaying?:boolean) {
    if (disabled) return;
    const action=urduAction(s);
    setText(s);
    if (!action) {
      if(continuePlaying) current.current("play");
      return setMessage("Command unclear. Please use one of the examples.");
    }
    setMessage(current.current(action,continuePlaying) ? "Recognized · "+s : "Already at the boundary of this Surah.");
  }
  function listen() {
    const w=window as Window & {SpeechRecognition?:new()=>Speech; webkitSpeechRecognition?:new()=>Speech};
    const Engine=w.SpeechRecognition ?? w.webkitSpeechRecognition;
    if (!Engine) return setMessage("Voice input is unavailable here. You can type the command instead.");
    resume.current=current.current("listen");
    let mic: Speech;
    try { mic=new Engine(); }
    catch { setMessage("Speech recognition could not start. Type a command below.");return; }
    mic.lang="ur-PK"; mic.continuous=false; mic.interimResults=false;
    mic.onresult=e=>{
      if (active.current!==mic || !e.results[0]?.isFinal) return;
      const best=e.results[0][0];
      active.current=null;
      setListening(false);
      execute(best.transcript,resume.current);
      mic.abort();
    };
    mic.onerror=()=>{
      if(active.current!==mic)return;
      active.current=null;
      setListening(false);
      setMessage("Could not hear a command. Check microphone access or type below.");
    };
    mic.onend=()=>{if(active.current===mic){active.current=null;setListening(false);}};
    try {active.current=mic;mic.start();setListening(true);setMessage("Listening for one Urdu command…");}
    catch {active.current=null;setMessage("Voice input could not start.");}
  }
  return <details className="voice"><summary>Urdu voice controls · اردو</summary>
    <p>One command per tap. Your browser may process audio online. Say “next ayat” to move forward.</p>
    <p dir="rtl" lang="ur">سورہ ۱۱۲ · تلاوت چلائیں · روکیں · اگلی آیت · پچھلی آیت · دہرائیں</p>
    <form className="study-row" onSubmit={e=>{e.preventDefault();if(!listening && text.trim())execute(text);}}>
      <button type="button" className="btn btn-ghost" disabled={disabled} onClick={()=>{if(!listening)return listen();const mic=active.current;active.current=null;mic?.abort();setListening(false);setMessage("");}}>{listening?"Cancel":"Speak Urdu"}</button>
      <input disabled={disabled||listening} dir="auto" aria-label="Urdu command" value={text} placeholder="اگلی آیت" onChange={e=>setText(e.target.value)}/>
      <span className="muted small">Or type a command and press Enter.</span>
    </form><p role="status">{message}</p>
  </details>;
}

type Revision={ayah:string; attempts:number; streak:number; next_review:string};
type Props = {qari:keyof typeof QARIS; setQari:(q:keyof typeof QARIS)=>void; mode:"library"|"memorize"|"tajweed"; initial:string; saving:boolean; live:boolean; open:(id:string)=>void};
export function Practice({mode,initial,saving,live,open,qari,setQari}:Props){
  const memo=mode==="memorize";
  const [capturing,setCapturing]=useState(false);
  const blocked=live||capturing;
  const [chapters,setChapters]=useState<SurahSummary[]>([]);
  const [s,setS]=useState(Number(initial.split(":")[0])||1);
  const [a,setA]=useState(Number(initial.split(":")[1])||1);
  const [end,setEnd]=useState(a);
  const [speed,setSpeed]=useState(1);
  const [loops,setLoops]=useState(1);
  const [hidden,setHidden]=useState(false);
  const [verse,setVerse]=useState<{id:string;text:string}|null>(null);
  const [error,setError]=useState("");
  const [chapterError,setChapterError]=useState(false);
  const [verseError,setVerseError]=useState(false);
  const [queue,setQueue]=useState<Revision[]>([]);
  const [message,setMessage]=useState("");
  const [busy,setBusy]=useState(false);
  const [retry,setRetry]=useState(0);
  const [playing,setPlaying]=useState(false);
  const [elapsed,setElapsed]=useState(0);
  const [duration,setDuration]=useState(0);
  const clock=(seconds:number)=>Math.floor(seconds/60)+":"+String(Math.floor(seconds%60)).padStart(2,"0");
  const player=useRef<HTMLAudioElement>(null);
  const advance=useRef(false);
  const played=useRef(0);
  const id=s+":"+a;
  const ready=verse?.id===id && chapters.length>0 && !chapterError && !verseError;
  const url=recordingUrl(qari,s,a);
  const count=chapters.find(c=>c.surah_number===s)?.ayah_count ?? a;
  const card=queue.find(r=>r.ayah===id);
  const activeId=useRef(id); activeId.current=id;
  useEffect(()=>{
    const ctrl=new AbortController();
    setChapterError(false);
    chaptersForPractice(ctrl.signal).then(surahs=>{
      if(ctrl.signal.aborted)return;
      setChapters(surahs);
      const initialChapter = surahs.find((c:SurahSummary)=>c.surah_number===s);
      if (!initialChapter || a > initialChapter.ayah_count) {
        setS(1); setA(1); setEnd(1);
      }
      withNames(surahs).then(rows=>{if(!ctrl.signal.aborted)setChapters(rows);});
    }).catch(()=>{if(!ctrl.signal.aborted)setChapterError(true);});
    return ()=>ctrl.abort();
  },[retry]);
  useEffect(()=>{
    const ctrl=new AbortController();
    setError("");setVerse(null);setVerseError(false);setMessage("");
    verseForPractice(id,ctrl.signal).then(text=>{
      if (!ctrl.signal.aborted)setVerse({id,text});
    }).catch(()=>{if(!ctrl.signal.aborted)setVerseError(true);});
    return ()=>ctrl.abort();
  },[id,retry]);
  useEffect(()=>{
    setDuration(0);
    setElapsed(0);
    const current = player.current;
    return () => current?.pause();
  }, [url]);
  useEffect(()=>{
    const audio=player.current;
    if(!audio)return;
    audio.playbackRate=speed;
    if(blocked){audio.pause();advance.current=false;}
    else if(ready && advance.current){advance.current=false;play();}
  },[url,speed,blocked,ready]);
  function play(){
    const audio=player.current;
    if(!audio||blocked||!ready)return;
    setError("");audio.playbackRate=speed;
    audio.play().catch(e=>{if(e.name!=="AbortError")setError("Recording unavailable. Check your connection or choose another reciter.");});
  }
  function choose(surah:number,ayah:number,through=ayah,autoplay=false){
    if(!chapters.some(c=>c.surah_number===surah && ayah>=1 && ayah<=c.ayah_count))return;
    player.current?.pause(); setPlaying(false);played.current=0;advance.current=autoplay;
    setS(surah);setA(ayah);setEnd(through);setHidden(false);
    if (surah===s && ayah===a && autoplay) {
      advance.current=false;
      if (player.current) player.current.currentTime=0;
      play();
    }
  }
  function command(action:string, resume=playing): boolean {
    if (action.startsWith("surah:")) choose(+action.slice(6),1,1,resume);
    else if (action==="listen") {player.current?.pause();return playing;}
    else if (action==="pause") player.current?.pause();
    else if (action==="play") play();
    else if (action==="repeat" && player.current) {player.current.currentTime=0;play();}
    else if (action==="next" && a<count) choose(s,a+1,Math.max(a+1,end),resume);
    else if (action==="previous" && a>1) choose(s,a-1,end,resume);
    else return false;
    return true;
  }
  const serial=useRef(0);
  async function review(action?:string){
    const generation=++serial.current;
    try{
      const token=localStorage.getItem(TOKEN_KEY);
      if(!token)return;
      setBusy(true);
      const response=await fetch("/api/v1/revision",{method:action?"POST":"GET",headers:{"Content-Type":"application/json",Authorization:"Bearer "+token},body:action?JSON.stringify({ayah:id,action}):undefined});
      if(!response.ok)throw Error();
      const cards=await response.json();
      if(generation!==serial.current)return;
      setQueue(cards);
      if(action&&id===activeId.current)setMessage(action==="remove"?"Removed from revision.":"Revision saved.");
    }catch{if(generation===serial.current)setMessage("Could not update revision. Check saving in Settings.");}
    finally{if(generation===serial.current)setBusy(false);}
  }
  useEffect(()=>{if(memo&&saving)void review();return()=>{serial.current++;};},[memo,saving]);
  const numbers=Array.from({length:count},(_,i)=>i+1);
  return <div className="study-grid">
    <Card title={memo?"Recall practice":mode==="tajweed"?"Listen and compare":"Listen by ayah"} icon={mode}>
      <div className="study-row fields">
        <label>Surah<select disabled={!chapters.length} value={s} onChange={e=>choose(+e.target.value,1)}>{!chapters.length && <option>{chapterError?"Unavailable":"Loading Surahs…"}</option>}{chapters.map(c=><option key={c.surah_number} value={c.surah_number}>{c.surah_number} · {c.name_transliterated || "Surah "+c.surah_number} {c.name_arabic}</option>)}</select></label>
        <label>Ayah<select value={a} onChange={e=>choose(s,+e.target.value)}>{numbers.map(n=><option key={n}>{n}</option>)}</select></label>
        <label>Play through<select value={end} onChange={e=>setEnd(+e.target.value)}>{numbers.slice(a-1).map(n=><option key={n}>{n}</option>)}</select></label>
      </div>
      {(chapterError||verseError) && <p role="alert">Could not load {chapterError?"the Surahs":"this ayah"}. Check that Noor is running.
        <button className="btn btn-ghost" onClick={()=>setRetry(n=>n+1)}>Retry text</button></p>}
      <div aria-live="polite" className={"study-verse"+(playing?" speaking":"")}>
        <span className="eyebrow">{id} · {hidden?"From memory":"Tanzil Uthmani"}</span>
        {hidden?<p>Recite from memory, then reveal the ayah to compare.</p>:verse?.id===id?<p key={id} dir="rtl" lang="ar">{verse.text}</p>:<p>{verseError?"Text unavailable":"Loading ayah…"}</p>}
        <div className="study-row">
          <button className="btn btn-ghost" onClick={()=>command("previous")} disabled={!ready||a===1}>Previous</button>
          <button className="btn btn-primary" onClick={()=>setHidden(h=>!h)}>{hidden?"Reveal ayah":"Hide text"}</button>
          <button className="btn btn-ghost" onClick={()=>command("next")} disabled={!ready||a===count}>Next</button>
        </div>
      </div>
      <details className="player-options">
        <summary>{QARIS[qari]} · {speed}× <span>Playback settings</span></summary>
        <div className="study-row fields">
        <label>Reciter<select value={qari} onChange={e=>{player.current?.pause();played.current=0;setError("");setPlaying(false);setQari(e.target.value as keyof typeof QARIS);}}>{Object.entries(QARIS).map(([key,name])=><option key={key} value={key}>{name}</option>)}</select></label>
        <label>Speed<select value={speed} onChange={e=>setSpeed(+e.target.value)}>{[.5,.75,1,1.25,1.5].map(n=><option key={n} value={n}>{n}×</option>)}</select></label>
        <label>Plays per ayah<select value={loops} onChange={e=>{played.current=0;setLoops(+e.target.value);}}>{[1,2,3,5,10].map(n=><option key={n}>{n}</option>)}</select></label>
      </div>
      </details>
      <audio key={url}
        onDurationChange={e=>setDuration(Number.isFinite(e.currentTarget.duration)?e.currentTarget.duration:0)}
        onTimeUpdate={e=>setElapsed(e.currentTarget.currentTime)}
        onLoadedMetadata={e=>{e.currentTarget.playbackRate=speed;}} ref={player} src={ready?url:undefined} preload="none" aria-label="Ayah recitation" onPlay={()=>{if(blocked)player.current?.pause();else{setPlaying(true);setError("");}}} onPause={()=>setPlaying(false)}
        onError={()=>ready&&setError("Cannot load this recording. Choose another reciter or retry.")}
        onEnded={()=>{setPlaying(false);if(++played.current<loops)command("repeat");else{played.current=0;if(a<end)choose(s,a+1,end,true);}}}/>
      <div className="play-timeline">
        <span>{clock(elapsed)}</span>
        <input aria-label="Playback position" type="range" min={0} max={duration||1} step={.1}
          disabled={!duration || blocked} value={Math.min(duration,elapsed)}
          onChange={e=>{if(player.current)player.current.currentTime=Number(e.target.value);}} />
        <span>{duration?clock(duration):"–:––"}</span>
      </div>
      <div className="study-row transport">
        <button className="btn btn-primary" disabled={blocked||!ready} onClick={()=>command(playing?"pause":"play")}><svg width="17" height="17" viewBox="0 0 20 20" aria-hidden="true"><path fill="currentColor" d={playing?"M4 3H8V17H4ZM12 3H16V17H12Z":"M5 2L18 10L5 18Z"}/></svg>{playing?"Pause":"Play"}</button>
        <button className="btn btn-ghost" disabled={blocked||!ready} onClick={()=>command("repeat")}>Replay</button>
        <button className="btn btn-ghost" onClick={()=>{command("pause");if(player.current)player.current.currentTime=0;played.current=0;}}>Stop</button>
        <button className="btn btn-ghost" onClick={()=>open(id+"-"+id)}>Read ayah</button>
      </div>
      {live?<p>Pause live recitation before playing a reference.</p>:null}
      {error?<p role="alert">{error} <button className="btn" onClick={()=>{player.current?.load();setRetry(n=>n+1);}}>Retry</button></p>:null}
      <p className="muted small">Audio by <a href="https://everyayah.com/" target="_blank" rel="noreferrer">EveryAyah</a> · Surah names via Quran JSON</p>
      <Urdu run={command} disabled={blocked||!ready}/>
    </Card>
    {memo?<Card title="My revision" icon="memorize">
      {saving?<><p>Rate your recall after comparing with the text. A correct recall schedules the next review in 1, 3, 7, 14 or 30 days.</p>
      <div className="study-row">
        {!card?<button className="btn btn-primary" disabled={busy||!verse} onClick={()=>review("save")}>Save {id} for revision</button>:<>
          <button className="btn btn-primary" disabled={busy||hidden} onClick={()=>review("recalled")}>I recalled it</button>
          <button className="btn btn-ghost" disabled={busy||hidden} onClick={()=>review("again")}>Practise again</button>
          <button className="btn btn-ghost" disabled={busy} onClick={()=>review("remove")}>Remove</button></>}
      </div>
      <p role="status">{message}</p>
      <div className="revision-list">{queue.map(r=><button key={r.ayah} aria-pressed={r.ayah===id} onClick={()=>{const [surah,ayah]=r.ayah.split(":").map(Number);choose(surah,ayah);setHidden(true);}}>
        <strong>{r.ayah}</strong><span>{r.attempts} reviews</span><span>{new Date(r.next_review)<=new Date()?"Due now":new Date(r.next_review).toLocaleDateString()}</span>
      </button>)}</div></>:<p><a href="#/settings">Turn on saving in Settings</a> to keep a private review schedule on this device. You can still hide the text and practise now.</p>}
    </Card>:<Card title={mode==="tajweed"?"Listen for length":"Practise this passage"} icon="memorize">
      <p>{mode==="tajweed"?"Listen once at normal speed. Replay slowly and compare the duration of the long vowels with your own recitation. Ask a qualified teacher to check your pronunciation.":"Select the last ayah to hear a passage in order. Set the number of plays to repeat each ayah before moving on."}</p>
      {mode==="tajweed" && !live && <CompareVoice key={id} disabled={!verse} onCapture={setCapturing} pauseReference={()=>player.current?.pause()}/>}
      <a className="btn btn-ghost" href={"#/memorize/"+id}>Practise from memory</a>
    </Card>}
  </div>;
}


export function ReferenceAyah({ id, qari }: { id: string; qari: keyof typeof QARIS }) {
  const player = useRef<HTMLAudioElement>(null);
  const [error, setError] = useState(false);
  const [surah, ayah] = id.split(":").map(Number);
  useEffect(() => {
    const audio = player.current;
    return () => audio?.pause();
  }, []);
  return (
    <>
      <p>{QARIS[qari]} - {id}</p>
      <audio ref={player} controls preload="none" style={{ width: "100%" }}
        src={recordingUrl(qari, surah, ayah)} aria-label="Reference ayah"
        onError={() => setError(true)} onPlay={() => setError(false)} />
      {error && <p role="alert">Recording unavailable. Check your connection or choose another reciter.</p>}
      <p className="muted small">Via EveryAyah. Change the reciter in the Recitation Library.</p>
    </>
  );
}
