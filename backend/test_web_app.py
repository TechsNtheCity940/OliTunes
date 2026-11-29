from io import BytesIO
from pathlib import Path
from uuid import UUID
import unittest
import wave

import numpy as np

from web_app import app


def recording(frequency):
    rate = 22050
    samples = 10000 * np.sin(np.arange(rate) * 2 * np.pi * frequency / rate)
    data = BytesIO()
    with wave.open(data, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", ""))
        output.writeframes(samples.astype("<i2").tobytes())
    data.seek(0)
    return data


class UploadTests(unittest.TestCase):
    def test_same_filename_uses_each_upload(self):
        with app.test_client() as client:
            ids = set()
            for hz, expected in [(82.4069, "E|0"), (110, "A|0"), (0, "No notes detected")]:
                response = client.post("/api/transcribe", data={"audio": (recording(hz), "riff.wav")})
                self.assertEqual(response.status_code, 200)
                ids.add(UUID(response.headers["X-Transcription-ID"]))
                self.assertEqual(response.mimetype, "text/plain")
                self.assertIn(expected, response.get_data(as_text=True))

            self.assertEqual(len(ids), 3)

    def test_example_through_upload_route(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        with app.test_client() as client:
            with client.get("/examples/practice-riff.wav") as clip:
                self.assertEqual(clip.status_code, 200)
                data = {"audio": (BytesIO(clip.data), "practice-riff.wav")}
            response = client.post("/api/transcribe", data=data)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.data, (examples / "practice-riff.txt").read_bytes())

    def test_invalid_wav(self):
        with app.test_client() as client:
            response = client.post("/api/transcribe", data={"audio": (BytesIO(b"bad"), "bad.wav")})
            self.assertEqual(response.status_code, 400)
            self.assertIn("error", response.json)
