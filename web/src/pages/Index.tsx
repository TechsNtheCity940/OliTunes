import AudioUpload from "@/components/AudioUpload";
import background from "@/assets/hero-background.jpg";

export default function Index() {
  return <main className="min-h-screen bg-background">
    <header className="bg-cover bg-center" style={{backgroundImage: `linear-gradient(90deg,rgba(10,10,16,.95),rgba(10,10,16,.55)),url(${background})`}}>
      <div className="max-w-3xl mx-auto px-6 py-14"><h1 className="text-5xl font-bold">OliTunes</h1>
        <p className="mt-3 text-xl">Guitar audio to text tablature</p></div>
    </header>
    <div className="max-w-3xl mx-auto p-6"><AudioUpload /></div>
  </main>;
}
