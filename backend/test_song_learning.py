import time
import unittest
from pathlib import Path

from song_score import render
from web_app import app

class SongTests(unittest.TestCase):
    def test_grid_preserves_adjacent_double_digits_and_chords(self):
        def note(t,s,f):
            return dict(time=t, string=s, fret=f, duration=.125)
        score = dict(title="Test",beats=4,bpm=120,duration=2,tuning="standard",capo=0,
                     warnings=[],part="Isolated",notes=[note(0,0,12),note(.125,0,10),note(0,1,9)])
        rows = [s for s in render(score).splitlines() if len(s)>1 and s[1]=='|']
        self.assertEqual(len(set(map(len,rows))),1)
        self.assertTrue(rows[1].startswith("e|12-10-"))
        self.assertTrue(rows[2].startswith("B|9--"))
        self.assertEqual(len(rows),7)

    def test_edit_then_export(self):
        path = Path(__file__).resolve().parents[1]/"examples/practice-riff.wav"
        with app.test_client() as client, path.open("rb") as wav:
            response=client.post("/api/songs",data={"audio":(wav,path.name)})
            self.assertEqual(response.status_code,202)
            url="/api/songs/"+response.json["id"]
            deadline=time.monotonic()+15
            while time.monotonic()<deadline:
                result=client.get(url).json
                if result["status"] in ("ready","failed"):
                    break
                time.sleep(.03)
            self.assertEqual(result["status"],"ready")
            self.assertEqual(len(result["score"]["notes"]),5)
            response=client.patch(url,json={"index":0,"string":5,"fret":12})
            self.assertIn("E|12",response.json["text"])
            self.assertEqual(client.get(url).json["text"],response.json["text"])
            self.assertEqual(client.patch(url,json={"index":0,"string":5,"fret":25}).status_code,400)
