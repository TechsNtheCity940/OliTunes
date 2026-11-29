from io import BytesIO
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
            for hz, expected in [(82.4069, "E|0"), (110, "A|0"), (0, "No notes detected")]:
                response = client.post("/api/transcribe", data={"audio": (recording(hz), "riff.wav")})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.mimetype, "text/plain")
                self.assertIn(expected, response.get_data(as_text=True))

    def test_invalid_wav(self):
        with app.test_client() as client:
            response = client.post("/api/transcribe", data={"audio": (BytesIO(b"bad"), "bad.wav")})
            self.assertEqual(response.status_code, 400)
            self.assertIn("error", response.json)
