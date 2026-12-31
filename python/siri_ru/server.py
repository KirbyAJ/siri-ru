"""The OpenAI-compatible speech server (`python -m siri_ru --bind HOST`), on FastAPI and uvicorn.

    python -m siri_ru --bind 0.0.0.0 [--port 9000]
    POST /v1/audio/speech  {"model": "tts-1", "input": "...", "voice": "alloy",
                            "speed": 1.0, "response_format": "aac"}
`model` and `voice` are ignored: the server speaks with the one voice (`voice/`) it was
started with.  `response_format` picks mp3 (OpenAI's default) | aac | wav | pcm.

Only the server needs FastAPI, uvicorn and the two encoders: `cli` imports this module
when `--bind` is given, so the command line alone runs on numpy.

The request handling is the Rust server's (`src/server.rs`): the same routes, the same
answers and refusals in OpenAI's wire format, the same log lines.  Synthesis only reads
the voice, so requests that arrive together are spoken together; every sentence of a
request is one row of the vocoder's batch.  With `--workers N`, N server processes share
the port (uvicorn's workers), each with the voice loaded once.
"""

from __future__ import annotations

import enum
import json
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import aac, assets, e_to_yo, hard_e, mp3, stress_dict, voice, wav

SAMPLE_RATE = 24000
MP3_BITRATE_KBPS = 64
AAC_BITRATE_BPS = 64_000
# OpenAI's own limit on the `input` string.
MAX_INPUT_CHARS = 4096
MAX_BODY_BYTES = 1 << 20
# Requests spoken at the same time; beyond that clients get an immediate 503.
MAX_REQUESTS = 128
PARSE_ERROR = "We could not parse the JSON body of your request."
# With `--workers`, the processes find their settings here (uvicorn imports the app).
_ENV = "SIRI_RU_SERVER"


@dataclass
class Server:
    """What `cli.run` learned from the command line that the server needs."""
    voice: voice.SiriVoice
    host: str
    port: int = 9000
    workers: int = 1
    rate: float = 1.0
    pitch: float = 1.0
    seed: int = 42
    temp: float = 1.0
    trim: bool = True
    verbose: bool = False


class Format(enum.Enum):
    Mp3 = "mp3"
    Aac = "aac"
    Wav = "wav"
    Pcm = "pcm"

    @classmethod
    def parse(cls, name: str) -> "Format | None":
        n = name.strip().lower()
        for f in cls:
            if f.value == n:
                return f
        return None

    @property
    def content_type(self) -> str:
        return {"mp3": "audio/mpeg", "aac": "audio/aac", "wav": "audio/wav", "pcm": "audio/pcm"}[self.value]

    @property
    def name(self) -> str:
        return self.value


Format.NAMES = "'mp3', 'aac', 'wav' and 'pcm'"  # not an enum member: the plain text


class ApiError(Exception):
    """An error in OpenAI's wire format: `{"error": {"message": ..., "type": ...}}`."""

    def __init__(self, status: int, message: str, param: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.param = param

    @classmethod
    def bad(cls, param: str | None, message: str) -> "ApiError":
        return cls(400, message, param)

    @classmethod
    def internal(cls, message: str) -> "ApiError":
        return cls(500, message, None)

    def body(self) -> bytes:
        kind = "server_error" if self.status >= 500 else "invalid_request_error"
        return json.dumps({"error": {"message": self.message, "type": kind, "param": self.param, "code": None}},
                          sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# ----------------------------------------------------------------------------
# The request side: OpenAI's wire format
# ----------------------------------------------------------------------------

@dataclass
class Requested:
    """What a speech request asked for, once it passed validation."""
    input: str
    format: Format
    rate: float
    stream: bool


def parse_speech(state: Server, body: bytes) -> Requested:
    """Request body -> what was asked for."""
    try:
        root = json.loads(body)
    except ValueError:
        raise ApiError.bad(None, PARSE_ERROR) from None
    if not isinstance(root, dict):
        raise ApiError.bad(None, PARSE_ERROR)

    # An optional field set to null counts as not sent, which is how lenient clients spell it.
    def field(name: str):
        return root.get(name)

    v = field("input")
    if v is None:
        raise ApiError.bad("input", "Missing required parameter: 'input'.")
    if not isinstance(v, str):
        raise ApiError.bad("input", "Invalid type for 'input': expected a string.")
    length = len(v)
    if length > MAX_INPUT_CHARS:
        raise ApiError.bad("input", f"Invalid 'input': string too long. Expected a string with maximum length "
                                    f"{MAX_INPUT_CHARS}, but got a string with length {length} instead.")
    text = v.strip()
    if not text:
        raise ApiError.bad("input", "Invalid 'input': empty string. Expected a string with at least 1 character.")

    v = field("response_format")
    if v is None:
        fmt = Format.Mp3
    elif isinstance(v, str):
        fmt = Format.parse(v)
        if fmt is None:
            raise ApiError.bad("response_format", f"Invalid value: '{v.strip()}'. Supported values are: {Format.NAMES}.")
    else:
        raise ApiError.bad("response_format", "Invalid type for 'response_format': expected a string.")

    # `speed` is OpenAI's rate multiplier; without it the --rate of the command line applies.
    v = field("speed")
    if v is None:
        rate = state.rate
    elif isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ApiError.bad("speed", "Invalid type for 'speed': expected a number.")
    elif 0.25 <= v <= 4.0:
        rate = float(np.float32(v))
    else:
        raise ApiError.bad("speed", "Invalid 'speed': must be between 0.25 and 4.")

    # `stream`: the audio goes out sentence by sentence (mp3, aac and pcm).
    v = field("stream")
    if v is None:
        stream = False
    elif isinstance(v, bool):
        stream = v
    else:
        raise ApiError.bad("stream", "Invalid type for 'stream': expected a boolean.")
    return Requested(text, fmt, rate, stream)


def chunks_for(state: Server, text: str) -> list[list[str]]:
    """The sentences of a text, with request-shaped refusals."""
    try:
        chunks = voice.text_to_chunks(state.voice, text, False)
    except (ValueError, RuntimeError) as e:
        raise ApiError.internal(f"Speech synthesis failed: {e}") from None
    if not chunks:
        raise ApiError.bad("input", "Input text produced no speakable phonemes.")
    return chunks


def render_audio(state: Server, want: Requested) -> tuple[Format, bytes]:
    """What was asked for -> the audio in the requested format, all at once."""
    try:
        pcm = voice.synthesize_chunks(state.voice, chunks_for(state, want.input), want.rate, state.pitch, state.seed,
                                      state.temp, state.trim, state.verbose)
    except ApiError:
        raise
    except Exception as e:
        raise ApiError.internal(f"Speech synthesis failed: {e}") from None
    try:
        # OpenAI's pcm: "24kHz 16-bit signed, low-endian, mono", which is exactly the engine's output.
        if want.format == Format.Wav:
            data = wav.encode_pcm16_mono(SAMPLE_RATE, pcm)
        elif want.format == Format.Pcm:
            data = pcm.astype("<i2").tobytes()
        elif want.format == Format.Mp3:
            data = mp3.encode_pcm16_mono(pcm, SAMPLE_RATE, MP3_BITRATE_KBPS)
        else:
            data = aac.encode_pcm16_mono(pcm, SAMPLE_RATE, AAC_BITRATE_BPS)
    except Exception as e:
        raise ApiError.internal(f"Audio encoding failed: {e}") from None
    return want.format, data


class Encoder:
    """A format fed sentence by sentence: after each sentence the frames that are final, the
    rest at the end.  pcm has nothing to encode: its bytes are the samples."""

    def __init__(self, fmt: Format):
        if fmt == Format.Pcm:
            self.enc = None
        elif fmt == Format.Mp3:
            self.enc = mp3.Mp3Encoder(MP3_BITRATE_KBPS, SAMPLE_RATE)
        else:
            self.enc = aac.AacEncoder(SAMPLE_RATE, AAC_BITRATE_BPS)

    def push(self, pcm: np.ndarray) -> bytes:
        return pcm.astype("<i2").tobytes() if self.enc is None else self.enc.push(pcm)

    def finish(self) -> bytes:
        return b"" if self.enc is None else self.enc.finish()


# ----------------------------------------------------------------------------
# Output, as the Rust server prints it
# ----------------------------------------------------------------------------

def _is_control(c: str) -> bool:
    o = ord(c)
    return o < 32 or 127 <= o < 160


def printable(s: str) -> str:
    """Control characters become `?`: the method, the path and error notes reach the log
    straight from the wire, and must not be able to forge log lines or drive the terminal."""
    return "".join("?" if _is_control(c) else c for c in s)


def preview(s: str) -> str:
    """The spoken text for the log: one line, at most 60 characters."""
    out: list[str] = []
    for c in s:
        if len(out) == 60:
            out.append("...")
            break
        out.append(" " if _is_control(c) else c)
    return '"' + "".join(out) + '"'


def byte_size(n: int) -> str:
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.1f} kB"
    return f"{n} bytes"


def utc_now() -> str:
    """`YYYY-MM-DD HH:MM:SS UTC` for the log."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _normalized(path: str) -> str:
    """Without the query string and a trailing slash, so `/v1/audio/speech?x=1` works too."""
    p = path.split("?", 1)[0].rstrip("/")
    return p if p else "/"


# ----------------------------------------------------------------------------
# The app
# ----------------------------------------------------------------------------

class _ClientGone(Exception):
    """The client stopped reading: the maker of the sentences stops."""


class _State:
    """Shared by every request; only the counter changes while serving."""

    def __init__(self, cfg: Server):
        self.cfg = cfg
        self.started = int(time.time())
        self.lock = threading.Lock()
        self.active = 0

    def enter(self) -> bool:
        with self.lock:
            if self.active >= MAX_REQUESTS:
                return False
            self.active += 1
            return True

    def leave(self) -> None:
        with self.lock:
            self.active -= 1


def create_app(cfg: Server):
    """The FastAPI application of one server process."""
    state = _State(cfg)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)

    def error_response(e: ApiError, allow: str | None = None) -> Response:
        r = Response(content=e.body(), status_code=e.status, media_type="application/json")
        if allow:
            r.headers["Allow"] = allow
        return r

    def models_json() -> bytes:
        entry = lambda model_id: {"id": model_id, "object": "model", "created": state.started, "owned_by": "siri-ru"}
        return json.dumps({"object": "list", "data": [entry("tts-1"), entry("tts-1-hd")]}, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")

    def log_request(peer: str, request: Request, status: int, nbytes: int, note: str, took: float) -> None:
        print(f"[{utc_now()}] {peer} {printable(request.method)} {printable(request.url.path)} -> {status} "
              f"({byte_size(nbytes)}, {took:.2f}s) {printable(note)}", file=sys.stderr)

    def refused(peer: str, request: Request, e: ApiError, started: float, allow: str | None = None) -> Response:
        log_request(peer, request, e.status, len(e.body()), f"error: {e.message}", time.perf_counter() - started)
        return error_response(e, allow)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        peer = request.client.host if request.client else "client"
        started = time.perf_counter()
        path = _normalized(request.url.path)
        if exc.status_code == 405:
            allow = "POST" if path == "/v1/audio/speech" else "GET"
            e = ApiError(405, f"Not allowed to {request.method} on this endpoint; use {allow}.")
        else:
            e = ApiError(exc.status_code, f"Unknown request URL: {request.method} {path}.")
        return refused(peer, request, e, started, "POST" if (exc.status_code == 405 and path == "/v1/audio/speech") else
                       ("GET" if exc.status_code == 405 else None))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        print(f"[{utc_now()}] a request failed: {exc!r}", file=sys.stderr)
        return error_response(ApiError.internal("Internal server error"))

    @app.get("/v1/models")
    @app.get("/v1/models/")  # a trailing slash is served, not redirected, as the Rust server does
    def models():
        return Response(content=models_json(), status_code=200, media_type="application/json")

    @app.post("/v1/audio/speech")
    @app.post("/v1/audio/speech/")
    async def speech(request: Request):
        started = time.perf_counter()
        peer = request.client.host if request.client else "client"
        if not state.enter():
            return error_response(ApiError(503, "The server is handling too many connections."))
        try:
            # Everything below runs on input from the network.
            length = request.headers.get("content-length")
            if length is not None and length.isdigit() and int(length) > MAX_BODY_BYTES:
                # refused before the body: a client that announced `Expect: 100-continue` then
                # never sends it
                return refused(peer, request, ApiError(413, "The request body is too large."), started)
            body = await request.body()
            if len(body) > MAX_BODY_BYTES:
                return refused(peer, request, ApiError(413, "The request body is too large."), started)
            try:
                want = parse_speech(cfg, body)
            except ApiError as e:
                return refused(peer, request, e, started)
            except Exception:
                return refused(peer, request, ApiError.internal("Speech synthesis failed on this input; see the server log."), started)
            # A stream sends its header before the first sentence, so everything that can be
            # refused is refused first.  wav is never streamed: its length is written in its
            # first bytes.
            chunked_ok = request.scope.get("http_version", "1.1") != "1.0"
            if not want.stream or want.format == Format.Wav or not chunked_ok:
                try:
                    fmt, data = await run_in_threadpool(render_audio, cfg, want)
                except ApiError as e:
                    return refused(peer, request, e, started)
                except Exception:
                    return refused(peer, request, ApiError.internal("Speech synthesis failed on this input; see the server log."), started)
                log_request(peer, request, 200, len(data), f"{fmt.name} {preview(want.input)}", time.perf_counter() - started)
                return Response(content=data, status_code=200, media_type=fmt.content_type)
            try:
                chunks = await run_in_threadpool(chunks_for, cfg, want.input)
                encoder = Encoder(want.format)
            except ApiError as e:
                return refused(peer, request, e, started)
            except Exception as e:
                return refused(peer, request, ApiError.internal(f"Audio encoding failed: {e}"), started)
            return StreamingResponse(stream_body(chunks, want, encoder, peer, request, started), status_code=200,
                                     media_type=want.format.content_type)
        finally:
            state.leave()

    async def stream_body(chunks, want, encoder, peer, request, started):
        """The audio of a request sentence by sentence, each as soon as it is made, in a chunked
        response.  The sentences are made in a thread of their own; this coroutine hands them
        on in order, and a client that stops reading is let go: the maker stops after the frame
        it is on.  A cut stream is not terminated, so that the client cannot take a part of the
        text for the whole."""
        import asyncio
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        sent = [0]

        def put(item) -> None:
            loop.call_soon_threadsafe(q.put_nowait, item)

        def emit(pcm: np.ndarray) -> None:
            if stop.is_set():
                raise _ClientGone()
            put(encoder.push(pcm))

        def make() -> None:
            try:
                voice.stream_chunks(cfg.voice, chunks, want.rate, cfg.pitch, cfg.seed, cfg.temp, cfg.trim, emit, stop.is_set)
                put(encoder.finish())
                put(None)
            except BaseException as e:  # the maker's refusals reach the coroutine through the queue
                put(e)
                put(None)

        threading.Thread(target=make, name="siri-ru-speech", daemon=True).start()
        clean, note = False, ""
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                if item:
                    sent[0] += len(item)
                    yield item
            clean = True
            note = f"{want.format.name} streamed, {preview(want.input)}"
        except (_ClientGone, asyncio.CancelledError, GeneratorExit):
            # the client stopped reading: the response is cancelled while this coroutine waits
            note = f"stream cut after {byte_size(sent[0])}: the client stopped reading"
            raise
        except Exception as e:
            note = f"stream cut after {byte_size(sent[0])}: {e}"
        finally:
            stop.set()
            log_request(peer, request, 200 if clean else 500, sent[0], note, time.perf_counter() - started)

    return app


# ----------------------------------------------------------------------------
# Running it
# ----------------------------------------------------------------------------

def _version() -> str:
    from . import __version__
    return __version__


def banner(cfg: Server, host: str, port: int) -> None:
    print(f"siri-ru {_version()} server: http://{host}:{port}  (voice: {cfg.voice.name})", file=sys.stderr)
    print('  POST /v1/audio/speech   {"model":"tts-1","input":"...","voice":"alloy","response_format":"mp3|aac|wav|pcm"}',
          file=sys.stderr)
    print("  GET  /v1/models", file=sys.stderr)
    print('  "stream": true sends the audio sentence by sentence (mp3, aac, pcm).', file=sys.stderr)
    loaded = stress_dict.loaded()
    if loaded is not None:
        print(f"  stress dictionary: {loaded[1]} word forms from {loaded[0]}", file=sys.stderr)
    else:
        print(f"  stress dictionary: {stress_dict.FILE_NAME} not found - only the overrides and suffix rules, and the "
              "rules are often wrong (see README.md)", file=sys.stderr)
    o_path, n = stress_dict.load_overrides()
    print(f"  stress overrides: {n} words from {o_path}", file=sys.stderr)
    print(f"  е said as э: {hard_e.load()[1]} entries from {hard_e.load()[0]}", file=sys.stderr)
    print(f"  е said as ё: {e_to_yo.load()[1]} entries from {e_to_yo.load()[0]}", file=sys.stderr)
    if cfg.workers > 1:
        print(f"  {cfg.workers} server processes share the port", file=sys.stderr)
    print('  "model" and "voice" in the request are ignored, as is the Authorization header. Ctrl+C stops the server.',
          file=sys.stderr)


def serve(cfg: Server) -> None:
    """Accepts connections until the process is stopped; only startup errors return."""
    import uvicorn

    sock = _bind(cfg)
    host, port = sock.getsockname()[:2]
    banner(cfg, host, port)
    if cfg.workers > 1:
        # N processes on one socket: the main process bound it and printed the banner, the
        # workers import `app_from_env` and each load the voice
        os.environ[_ENV] = json.dumps({"rate": cfg.rate, "pitch": cfg.pitch, "seed": cfg.seed, "temp": cfg.temp,
                                       "trim": cfg.trim, "verbose": cfg.verbose, "assets": str(assets.dir())})
        config = uvicorn.Config("siri_ru.server:app_from_env", log_level="warning", access_log=False, workers=cfg.workers,
                                timeout_keep_alive=30)
    else:
        config = uvicorn.Config(create_app(cfg), log_level="warning", access_log=False, timeout_keep_alive=30)
    uvicorn.Server(config).run(sockets=[sock])


def _bind(cfg: Server) -> socket.socket:
    """The listening socket: bound here, so that port 0 (any free port) can be reported."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((cfg.host, cfg.port))
        sock.listen(128)
        return sock
    except OSError as e:
        raise RuntimeError(f"Cannot listen on {cfg.host}:{cfg.port}: {e}") from None


def app_from_env():
    """The application of a worker process (`--workers N`): the settings come from the
    environment the main process wrote, the voice is loaded here."""
    settings = json.loads(os.environ.get(_ENV, "{}"))
    if "assets" in settings:
        os.environ.setdefault("SIRI_RU_ASSETS", settings["assets"])
    cfg = Server(voice=voice.SiriVoice.load(assets.voice_dir()), host="", port=0, rate=settings.get("rate", 1.0),
                 pitch=settings.get("pitch", 1.0), seed=int(settings.get("seed", 42)), temp=settings.get("temp", 1.0),
                 trim=settings.get("trim", True), verbose=settings.get("verbose", False))
    return create_app(cfg)
