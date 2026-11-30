import { FormEvent, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

import Practice, { type Result } from "./Practice";

export default function AudioUpload() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [song, setSong] = useState<Result | null>(null);
  const [id, setId] = useState("");
  const [stage, setStage] = useState("");
  const player = useRef<HTMLAudioElement>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const url = file ? URL.createObjectURL(file) : "";
    setPreview(url);
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [file]);

  function selectFile(next: File | null) {
    setFile(next);
    setSong(null);
    setError("");
  }

  async function loadExample() {
    setBusy(true);
    try {
      const response = await fetch("/examples/practice-riff.wav");
      if (!response.ok) throw new Error("Could not load the example riff.");
      selectFile(new File([await response.blob()], "practice-riff.wav", { type: "audio/wav" }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load the example riff.");
    } finally {
      setBusy(false);
    }
  }

  async function transcribe(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || busy) return;
    const data = new FormData(event.currentTarget);
    data.set("audio", file);
    setBusy(true);
    setStage("");
    setSong(null);
    setError("");
    try {
      const response = await fetch("/api/songs", { method: "POST", body: data });
      if (!response.ok) {
        const result = await response.json().catch(() => ({}));
        throw new Error(result.error || `Upload failed (HTTP ${response.status}).`);
      }
      const job = await response.json();
      setId(job.id);
      for (;;) {
        const poll = await fetch("/api/songs/" + job.id);
        const data = await poll.json();
        if (!poll.ok || data.status === "failed") throw new Error(data.error || "Transcription failed.");
        if (data.status === "ready") { setSong(data); break; }
        setStage(data.status);
        await new Promise(resolve => setTimeout(resolve, 700));
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not reach the transcription service.");
    } finally {
      setBusy(false);
    }
  }

  return <Card className="p-6 space-y-5">
    <h2 className="text-2xl font-semibold">Transcribe a recording</h2>
    <p>Choose a WAV, MP3 or FLAC up to 20 minutes and 256 MiB. Set the tempo and meter for the practice grid.</p>
    <form onSubmit={transcribe} onChange={() => setSong(null)}>
      <fieldset disabled={busy} className="space-y-4">
        <label className="block rounded border border-dashed p-4" onDragOver={e => e.preventDefault()}
          onDrop={e => { e.preventDefault(); if (!busy) selectFile(e.dataTransfer.files[0] || null); }}>
          Guitar recording <input type="file" accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac" onChange={e => selectFile(e.target.files?.[0] || null)} />
        </label>
        <Button variant="outline" type="button" onClick={loadExample}>Load example riff</Button>
        {file && <p>{file.name}</p>}
        {preview && <audio ref={player} controls src={preview} />}
        <div className="flex flex-wrap gap-5">
          <label>Transcription engine <select className="bg-background" name="engine">
            <option value="released">OliTunes</option>
            <option value="basic-pitch">Basic Pitch (preview)</option>
          </select></label>
          <label>Source <select className="bg-background" name="mode"><option value="isolated">Isolated guitar</option><option value="mix">Full mix · combined arrangement</option><option value="separate">Full mix · isolate guitar (Demucs)</option></select></label>
          <label>Meter <select className="bg-background" name="beats" defaultValue="4">{[2,3,4,5,7].map(n=><option value={n} key={n}>{n}/4</option>)}</select></label>
          <label>Tuning <select name="tuning" className="bg-background"><option value="standard">Standard</option><option value="drop-d">Drop D</option></select></label>
          <label>Capo <input name="capo" type="number" min="0" max="24" defaultValue="0" required className="bg-background w-14" /></label>
          <label>Tempo (BPM) <input name="bpm" type="number" min="30" max="300" defaultValue="120" required className="bg-background w-16" /></label>
        </div>
        <Button disabled={!file || busy}>{busy ? (stage || "Processing…") : "Generate tab"}</Button>
      </fieldset>
    </form>
    {error && <p role="alert">{error}</p>}
    {song && <Practice key={id} result={song} audio={player} id={id} update={setSong}/>}
  </Card>;
}
