"""The speech server (`python -m siri_ru --bind`): the Rust engine's `tests/cli.rs` test of
the server, and what `src/server.rs` promises beyond it - OpenAI's error format, the
routes, streaming being the whole audio, requests spoken together, several workers."""

import http.client
import json
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TIMEOUT = 120


class Server:
    """The server started on a port the operating system picks (0), as `tests/cli.rs` does;
    the banner on stderr says which."""

    def __init__(self, *args):
        self.args = args
        self.proc = None
        self.port = None
        self.log = []

    def __enter__(self):
        self.proc = subprocess.Popen([sys.executable, "-m", "siri_ru", "--bind", "127.0.0.1", "--port", "0", *self.args],
                                     cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        # the reader has to outlive the server: dropping it would close its stderr, and a
        # server that cannot write its log loses the connection it is serving
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        deadline = time.time() + TIMEOUT
        while self.port is None:
            if time.time() > deadline or self.proc.poll() is not None:
                raise AssertionError(f"the server did not start: {''.join(self.log)}")
            time.sleep(0.05)
        self._wait_listening()
        return self

    def _read(self):
        for line in self.proc.stderr:
            text = line.decode("utf-8", "replace")
            self.log.append(text)
            if self.port is None and "127.0.0.1:" in text:
                rest = text.split("127.0.0.1:", 1)[1].split()[0]
                if rest.isdigit():
                    self.port = int(rest)

    def _wait_listening(self):
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                return
            except OSError:
                time.sleep(0.05)
        raise AssertionError("the server does not listen")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.proc.stderr.close()
        return False

    def request(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=TIMEOUT)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        head = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, head, data

    def speech(self, **fields):
        return self.request("POST", "/v1/audio/speech", json.dumps(fields).encode("utf-8"), {"Content-Type": "application/json"})


def error(data: bytes) -> dict:
    return json.loads(data)["error"]


class TheServerSpeaks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Server()
        cls.server.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.server.__exit__(None, None, None)

    def test_the_banner_names_the_default_port_and_the_lists(self):
        log = "".join(self.server.log)
        self.assertIn("server: http://127.0.0.1:", log)
        self.assertIn("POST /v1/audio/speech", log)
        self.assertIn("GET  /v1/models", log)
        self.assertIn("stress dictionary: ", log)
        self.assertIn("stress overrides: ", log)
        self.assertIn("е said as э: ", log)
        self.assertIn("е said as ё: ", log)

    def test_models(self):
        status, head, data = self.server.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertTrue(data.startswith(b'{"data":['), data[:40])
        self.assertIn(b'"tts-1"', data)
        self.assertIn(b'"owned_by":"siri-ru"', data)
        self.assertEqual(head["content-type"], "application/json")
        # the query string and a trailing slash are fine
        self.assertEqual(self.server.request("GET", "/v1/models?x=1")[0], 200)
        self.assertEqual(self.server.request("GET", "/v1/models/")[0], 200)

    def test_wav(self):
        status, head, data = self.server.speech(model="tts-1", input="Привет, мир!", voice="alloy", response_format="wav")
        self.assertEqual(status, 200)
        self.assertEqual(head["content-type"], "audio/wav")
        riff = data.find(b"RIFF")
        self.assertGreaterEqual(riff, 0, "a WAV file in the response")
        self.assertEqual(data[riff + 24:riff + 28], (24000).to_bytes(4, "little"), "24 kHz")
        samples = int.from_bytes(data[riff + 40:riff + 44], "little") // 2
        self.assertTrue(18000 <= samples <= 20000, f"{samples} samples: the same phrase as on the command line")
        self.assertEqual(int(head["content-length"]), len(data))

    def test_mp3_aac_and_pcm(self):
        status, head, data = self.server.speech(input="Привет")
        self.assertEqual((status, head["content-type"]), (200, "audio/mpeg"))
        self.assertEqual(data[0], 0xFF, "an MPEG frame")
        status, head, data = self.server.speech(input="Привет", response_format="AAC ")
        self.assertEqual((status, head["content-type"]), (200, "audio/aac"))
        self.assertEqual(data[:1], b"\xff", "an ADTS frame")
        status, head, data = self.server.speech(input="Привет", response_format="pcm")
        self.assertEqual(head["content-type"], "audio/pcm")
        self.assertEqual(len(data) % 2, 0, "16-bit samples")

    def test_the_errors_are_openai_s(self):
        status, _, data = self.server.request("POST", "/v1/audio/speech", b"{not json", {"Content-Type": "application/json"})
        self.assertEqual(status, 400)
        self.assertEqual(error(data), {"message": "We could not parse the JSON body of your request.", "type": "invalid_request_error",
                                       "param": None, "code": None})
        cases = [
            ({}, "Missing required parameter: 'input'.", "input"),
            ({"input": 5}, "Invalid type for 'input': expected a string.", "input"),
            ({"input": "  "}, "Invalid 'input': empty string. Expected a string with at least 1 character.", "input"),
            ({"input": "а" * 4097}, "Invalid 'input': string too long. Expected a string with maximum length 4096, but got a string "
                                   "with length 4097 instead.", "input"),
            ({"input": "Привет", "response_format": "ogg"}, "Invalid value: 'ogg'. Supported values are: 'mp3', 'aac', 'wav' and 'pcm'.",
             "response_format"),
            ({"input": "Привет", "response_format": 3}, "Invalid type for 'response_format': expected a string.", "response_format"),
            ({"input": "Привет", "speed": 5}, "Invalid 'speed': must be between 0.25 and 4.", "speed"),
            ({"input": "Привет", "speed": "fast"}, "Invalid type for 'speed': expected a number.", "speed"),
            ({"input": "Привет", "stream": "yes"}, "Invalid type for 'stream': expected a boolean.", "stream"),
            ({"input": "123456789012345678901234567890123456789012345678901"}, "Input text produced no speakable phonemes.", "input"),
        ]
        for fields, message, param in cases:
            status, _, data = self.server.speech(**fields)
            self.assertEqual(status, 400, fields)
            self.assertEqual(error(data)["message"], message, fields)
            self.assertEqual(error(data)["param"], param)
        # optional fields set to null count as not sent
        self.assertEqual(self.server.speech(input="Привет", speed=None, stream=None, response_format=None)[0], 200)

    def test_the_routes(self):
        status, head, data = self.server.request("GET", "/v1/audio/speech")
        self.assertEqual(status, 405)
        self.assertEqual(head["allow"], "POST")
        self.assertEqual(error(data)["message"], "Not allowed to GET on this endpoint; use POST.")
        status, head, data = self.server.request("POST", "/v1/models", b"")
        self.assertEqual((status, head["allow"]), (405, "GET"))
        status, _, data = self.server.request("GET", "/nope")
        self.assertEqual(status, 404)
        self.assertEqual(error(data)["message"], "Unknown request URL: GET /nope.")
        status, _, data = self.server.request("DELETE", "/v1/audio/speech?x=1")
        self.assertEqual(error(data)["message"], "Not allowed to DELETE on this endpoint; use POST.")

    def test_a_body_too_large_is_refused(self):
        status, _, data = self.server.request("POST", "/v1/audio/speech", b"x" * (1 << 20) + b"!")
        self.assertEqual(status, 413)
        self.assertEqual(error(data)["message"], "The request body is too large.")


class Streaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Server()
        cls.server.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.server.__exit__(None, None, None)

    def test_the_stream_is_the_whole_audio(self):
        text = "Привет, мир! Как дела? И днём и ночью кот учёный."
        _, _, whole = self.server.speech(input=text, response_format="pcm")
        # chunked, piece by piece: read the raw response and count the chunks
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=TIMEOUT)
        conn.request("POST", "/v1/audio/speech", json.dumps({"input": text, "response_format": "pcm", "stream": True}).encode(),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Transfer-Encoding"), "chunked")
        self.assertEqual(resp.getheader("Content-Type"), "audio/pcm")
        pieces = []
        while True:
            piece = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
            if not piece:
                break
            pieces.append(piece)
        conn.close()
        self.assertGreater(len(pieces), 2, "the sentences come one by one")
        self.assertEqual(b"".join(pieces), whole, "the stream is the whole file, byte for byte")

    def test_mp3_and_aac_stream_and_wav_does_not(self):
        for fmt in ("mp3", "aac"):
            conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=TIMEOUT)
            conn.request("POST", "/v1/audio/speech", json.dumps({"input": "Привет, мир! Как дела?", "response_format": fmt,
                                                                 "stream": True}).encode(), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.getheader("Transfer-Encoding"), "chunked", fmt)
            data = resp.read()
            conn.close()
            self.assertGreater(len(data), 1000, fmt)
            self.assertEqual(data[0], 0xFF, f"a {fmt} frame")
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=TIMEOUT)
        conn.request("POST", "/v1/audio/speech", json.dumps({"input": "Привет, мир!", "response_format": "wav", "stream": True}).encode(),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertIsNone(resp.getheader("Transfer-Encoding"), "wav carries its length and is never streamed")
        self.assertEqual(resp.read()[:4], b"RIFF")
        conn.close()

    def test_a_client_that_stops_reading_is_let_go(self):
        s = socket.create_connection(("127.0.0.1", self.server.port), timeout=TIMEOUT)
        body = json.dumps({"input": "И днём и ночью кот учёный. Всё ходит по цепи кругом. Идёт направо — песнь заводит.",
                           "response_format": "pcm", "stream": True}).encode()
        s.sendall(f"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        time.sleep(1.0)  # the header and the first sentence are on their way
        s.close()
        time.sleep(0.5)
        # the server goes on serving
        status, _, data = self.server.speech(input="Привет", response_format="pcm")
        self.assertEqual(status, 200)
        deadline = time.time() + 60
        while time.time() < deadline and not any("stream cut after" in l for l in self.server.log):
            time.sleep(0.1)
        self.assertTrue(any("stream cut after" in l for l in self.server.log), "".join(self.server.log[-5:]))

    def test_requests_that_arrive_together_are_spoken_together(self):
        results = []
        threads = [threading.Thread(target=lambda i=i: results.append(self.server.speech(input=f"Привет, мир {i}!", response_format="wav")))
                   for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(TIMEOUT)
        self.assertEqual([r[0] for r in results], [200, 200, 200])
        self.assertEqual(len({len(r[2]) for r in results}), 3, "three different texts, three different lengths")

    def test_the_log_lines(self):
        log = "".join(self.server.log)
        self.assertRegex(log, r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC\] 127\.0\.0\.1 POST /v1/audio/speech -> 200 \(")
        self.assertIn("streamed, \"Привет, мир! Как дела?", log)


class SeveralWorkers(unittest.TestCase):
    def test_two_processes_share_the_port(self):
        with Server("--workers", "2") as server:
            for _ in range(4):
                status, _, data = server.speech(input="Привет", response_format="pcm")
                self.assertEqual(status, 200)
                self.assertGreater(len(data), 1000)
            status, _, data = server.request("GET", "/v1/models")
            self.assertEqual(status, 200)


class TheDefaultPort(unittest.TestCase):
    def test_9000_is_the_default(self):
        out = subprocess.run([sys.executable, "-m", "siri_ru", "--help"], cwd=REPO, capture_output=True)
        self.assertIn(b"Server port (default: 9000)", out.stderr)


if __name__ == "__main__":
    unittest.main()
