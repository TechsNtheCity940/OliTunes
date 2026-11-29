import { FormEvent, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

export default function AudioUpload() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [tab, setTab] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const url = file ? URL.createObjectURL(file) : "";
    setPreview(url);
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [file]);

  function selectFile(next: File | null) {
    setFile(next);
    setTab("");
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
    setTab("");
    setError("");
    try {
      const response = await fetch("/api/transcribe", { method: "POST", body: data });
      if (!response.ok) {
        const result = await response.json().catch(() => ({}));
        throw new Error(result.error || `Upload failed (HTTP ${response.status}).`);
      }
      setTab(await response.text());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not reach the transcription service.");
    } finally {
      setBusy(false);
    }
  }

  function download() {
    const url = URL.createObjectURL(new Blob([tab], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = (file?.name.replace(/\.[^.]+$/, "") || "recording") + ".txt";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <Card className="p-6 space-y-5">
    <h2 className="text-2xl font-semibold">Transcribe a recording</h2>
    <p>Choose or drop a 16-bit PCM WAV of isolated guitar, up to 60 seconds and 32 MiB. The tempo sets the 4/4 tab grid.</p>
    <form onSubmit={transcribe} onChange={() => setTab("")}>
      <fieldset disabled={busy} className="space-y-4">
        <label className="block rounded border border-dashed p-4" onDragOver={e => e.preventDefault()}
          onDrop={e => { e.preventDefault(); if (!busy) selectFile(e.dataTransfer.files[0] || null); }}>
          Guitar recording <input type="file" accept=".wav,audio/wav" onChange={e => selectFile(e.target.files?.[0] || null)} />
        </label>
        <Button variant="outline" type="button" onClick={loadExample}>Load example riff</Button>
        {file && <p>{file.name}</p>}
        {preview && <audio controls src={preview} />}
        <div className="flex flex-wrap gap-5">
          <label>Tuning <select name="tuning" className="bg-background"><option value="standard">Standard</option><option value="drop-d">Drop D</option></select></label>
          <label>Capo <input name="capo" type="number" min="0" max="24" defaultValue="0" required className="bg-background w-14" /></label>
          <label>Tempo (BPM) <input name="bpm" type="number" min="30" max="300" defaultValue="120" required className="bg-background w-16" /></label>
        </div>
        <Button disabled={!file || busy}>{busy ? "Transcribing…" : "Generate tab"}</Button>
      </fieldset>
    </form>
    {error && <p role="alert">{error}</p>}
    {tab && <section className="space-y-4"><pre className="overflow-x-auto p-4 bg-background">{tab}</pre>
      <Button onClick={download}>Download .txt</Button></section>}
  </Card>;
}
