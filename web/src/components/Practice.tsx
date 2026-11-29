import { RefObject, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";

interface Note { string: number; fret: number; time: number; duration: number }
export interface Result {
  status: string; text: string;
  score: { notes: Note[]; beats: number; bpm: number; duration: number; capo: number; title: string };
}

export default function Practice({ result, audio, id, update }: {
  result: Result; audio: RefObject<HTMLAudioElement>; id: string; update: (r: Result) => void
}) {
  const {score, text} = result;
  const length = 60 * score.beats / score.bpm;
  const bars = Math.ceil(score.duration / length);
  const [bar, setBar] = useState(1);
  const [loop, setLoop] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [selected, setSelected] = useState(-1);
  const [string, setString] = useState(0);
  const [fret, setFret] = useState(0);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const start = (bar - 1) * length;
  const end = Math.min(bar * length, score.duration);
  const [url, setUrl] = useState("");
  useEffect(() => {
    const link = URL.createObjectURL(new Blob([text], {type:"text/plain;charset=utf-8"}));
    setUrl(link); return () => URL.revokeObjectURL(link);
  }, [text]);
  useEffect(() => {
    const player = audio.current;
    if (!player) return;
    player.playbackRate = speed;
    if (!loop) return;
    const rewind = () => {
      if (player.currentTime < start || player.currentTime >= end) player.currentTime = start;
    };
    const restart = () => { player.currentTime = start; player.play().catch(() => setLoop(false)); };
    rewind();
    const timer = window.setInterval(() => { if (!player.paused) rewind(); }, 25);
    player.addEventListener("ended", restart);
    return () => {clearInterval(timer); player.removeEventListener("ended",restart);};
  }, [audio, speed, loop, start, end]);
  async function save() {
    setSaving(true); setError("");
    try {
      const response = await fetch("/api/songs/"+id, {method:"PATCH", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({index:selected, string, fret})});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error);
      update(data);
    } catch (e) {setError(e instanceof Error ? e.message : "Could not save correction.");}
    finally {setSaving(false);}
  }
  return <section className="space-y-4">
    <h2 className="text-xl font-semibold">Practice and edit</h2>
    <div className="flex flex-wrap gap-3 items-center">
      <label>Measure <input type="number" className="bg-background w-16" min="1" max={bars} value={bar}
        onChange={e=>{setBar(Math.min(bars,Math.max(1,Number(e.target.value)))); setSelected(-1);}} /></label>
      <span>of {bars}</span>
      <label>Speed <select className="bg-background" value={speed} onChange={e=>setSpeed(Number(e.target.value))}>
        {[.5,.75,1,1.25].map(n=><option key={n} value={n}>{n}×</option>)}</select></label>
      <Button onClick={async()=>{if (!audio.current) return; audio.current.currentTime=start;
        try {await audio.current.play();} catch {setError("This browser could not play the original file.");}}}>Play measure</Button>
      <label><input type="checkbox" checked={loop} onChange={e=>setLoop(e.target.checked)} /> Loop measure</label>
    </div>
    <div className="flex flex-wrap gap-3 items-center">
      <label>Note <select aria-label="Note" className="bg-background" value={selected} onChange={e=>{
        const i=Number(e.target.value);setSelected(i);if(i>=0){setString(score.notes[i].string);setFret(score.notes[i].fret);}
      }}><option value={-1}>Select in this measure</option>
        {score.notes.map((n,i)=>n.time>=start && n.time<end && <option key={i} value={i}>{n.time.toFixed(2)}s · string {n.string+1}, fret {n.fret}</option>)}
      </select></label>
      {selected>=0 && <><label>String <select className="bg-background" value={string} onChange={e=>setString(Number(e.target.value))}>
        {[0,1,2,3,4,5].map(n=><option key={n} value={n}>{n+1}</option>)}</select></label>
        <label>Fret <input className="bg-background w-16" type="number" min="0" max={24-score.capo} value={fret} onChange={e=>setFret(Number(e.target.value))}/></label>
        <Button disabled={saving} onClick={save}>Save correction</Button></>}
    </div>
    {error && <p role="alert">{error}</p>}
    <a className="underline" href={url} download={score.title+".txt"}>Download .txt</a>
    <pre className="overflow-auto max-h-[65vh] bg-background p-4">{text}</pre>
  </section>;
}
