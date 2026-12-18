"""Real-time speech-to-LaTeX server.

Browser --16 kHz mono PCM16--> /ws/transcribe
    receive loop   buffers audio, runs the streaming VAD (never blocks on a model)
    ASR task       Stage 1: interim decodes while speaking, final decode after a pause
    math task      Stage 2: local MathLM, only ever on finalized sentences

Server -> client messages (JSON)
    {type:"status",  state:"loading"|"ready", asr, math, math_warning}
    {type:"vad",     speaking}
    {type:"interim", id, committed, tentative, text}
    {type:"pending", id, raw_transcript}             Stage 1 done, Stage 2 running
    {type:"final",   id, raw_transcript, latex_sentence, has_math, engine, note, ms}
    {type:"discard", id}                             noise, or nothing recognised
    {type:"stopped"}                                 everything flushed after "stop"
    {type:"error",   message}

Client -> server: binary PCM16 little-endian frames, or JSON {type:"start"|"stop"}
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .mathlm import MathConverter
from .streaming_asr import UtteranceTranscriber, make_asr
from .vad import StreamingVAD

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("faster_whisper").setLevel(logging.WARNING)
log = logging.getLogger("stl")

SR = config.SAMPLE_RATE
TAIL = int(0.3 * SR)            # audio kept after the last speech frame


class Models:
    """Process-wide models. One thread each, so inference never overlaps itself."""

    def __init__(self):
        self.asr = None
        self.math: MathConverter | None = None
        self.error = ""
        self.ready = asyncio.Event()
        self.asr_pool = ThreadPoolExecutor(1, "asr")
        self.math_pool = ThreadPoolExecutor(1, "math")

    async def load(self) -> None:
        loop = asyncio.get_running_loop()

        def load_asr():
            return make_asr()       # ASR_BACKEND: faster-whisper or nemo (FastConformer)

        def load_math():
            # SWAP POINT: MathConverter picks the backend from MATH_BACKEND
            # ("gemini" for the Gemini API, "ollama" / "hf-causal" for a local
            # Qwen2.5-Math, "hf-seq2seq" for a
            # MathBridge or MathSpeech T5). See the classes in mathlm.py.
            m = MathConverter()
            m.load()
            return m

        try:
            self.asr, self.math = await asyncio.gather(
                loop.run_in_executor(self.asr_pool, load_asr),
                loop.run_in_executor(self.math_pool, load_math))
            log.info("Stage 1: %s | Stage 2: %s", self.asr.name, self.math.name)
        except Exception as e:
            log.exception("Model loading failed")
            missing = "LocalEntryNotFound" in type(e).__name__
            model = config.NEMO_MODEL if config.ASR_BACKEND == "nemo" else config.WHISPER_MODEL
            self.error = (f"The speech model {model} is not downloaded yet. Run: "
                          "python scripts/download_models.py, then restart the server."
                          if missing else f"Could not load the models: {e}")
        self.ready.set()

    def status(self) -> dict:
        if not self.ready.is_set():
            return {"type": "status", "state": "loading"}
        if self.error:
            return {"type": "error", "message": self.error}
        return {"type": "status", "state": "ready", "asr": self.asr.name,
                "math": self.math.name, "math_warning": self.math.error}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = models = Models()
    task = asyncio.create_task(models.load())       # the page is served while loading
    yield
    task.cancel()
    models.asr_pool.shutdown(wait=False, cancel_futures=True)
    models.math_pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Speech to LaTeX", lifespan=lifespan)


class Utterance:
    def __init__(self, uid: int, start: int, asr):
        self.id = uid
        self.start = start                  # absolute sample index
        self.decoded = start                # audio up to here was already decoded
        self.transcriber = UtteranceTranscriber(asr)
        self.closed = False
        self.audio: np.ndarray | None = None        # set when finalized


class Session:
    """One WebSocket connection."""

    def __init__(self, ws: WebSocket, models: Models):
        self.ws = ws
        self.models = models
        self.vad = StreamingVAD()
        self.uid = 0
        self.wake = asyncio.Event()
        self.finals: deque[Utterance | None] = deque()      # None = flush marker
        self.math_queue: asyncio.Queue = asyncio.Queue()
        self.current: Utterance | None = None
        self.reset_audio()

    # -- audio buffer ---------------------------------------------------------
    def reset_audio(self) -> None:
        self.vad.reset()
        self.pcm = bytearray()      # int16 samples from absolute index self.base
        self.base = 0
        self.current = None

    @property
    def pos(self) -> int:
        return self.base + len(self.pcm) // 2

    def slice(self, start: int, end: int) -> np.ndarray:
        a, b = max(start - self.base, 0) * 2, max(end - self.base, 0) * 2
        return np.frombuffer(bytes(self.pcm[a:b]), "<i2").astype(np.float32) / 32768.0

    # -- receive side ---------------------------------------------------------
    async def on_audio(self, data: bytes) -> None:
        data = data[:len(data) // 2 * 2]
        self.pcm += data
        for kind, index in self.vad.feed(np.frombuffer(data, "<i2").astype(np.float32) / 32768.0):
            if kind == "start":
                self.open_utterance(max(index - config.PRE_ROLL_MS * SR // 1000, self.base))
                await self.ws.send_json({"type": "vad", "speaking": True})
            else:
                await self.ws.send_json({"type": "vad", "speaking": False})
                await self.close_utterance(index + TAIL)
        if self.current and self.pos - self.current.start > config.MAX_UTTERANCE_S * SR:
            cut = self.pos
            await self.close_utterance(cut)
            self.vad.speech_samples = 0
            self.open_utterance(cut)
        if not self.current:                    # idle: keep one second for the pre-roll
            drop = len(self.pcm) // 2 - SR
            if drop > 0:
                del self.pcm[:drop * 2]
                self.base += drop
        self.wake.set()

    def open_utterance(self, start: int) -> None:
        self.uid += 1
        self.current = Utterance(self.uid, start, self.models.asr)

    async def close_utterance(self, end: int) -> None:
        utt, self.current = self.current, None
        if not utt:
            return
        utt.closed = True
        if self.vad.speech_samples < config.MIN_SPEECH_MS * SR // 1000:
            await self.ws.send_json({"type": "discard", "id": utt.id})
            return
        utt.audio = self.slice(utt.start, min(end, self.pos))
        self.finals.append(utt)
        self.wake.set()

    async def on_stop(self) -> None:
        """Microphone off: finalize what is left without waiting for a pause."""
        await self.close_utterance(min(self.pos, self.vad.last_speech + TAIL))
        self.finals.append(None)
        self.reset_audio()
        self.wake.set()

    # -- Stage 1 ----------------------------------------------------------------
    def interim_due(self) -> int | None:
        """End index for the next interim decode, or None when there is no need."""
        utt = self.current
        if not utt or self.vad.speech_samples < config.MIN_SPEECH_MS * SR // 1000:
            return None
        end = min(self.pos, self.vad.last_speech + TAIL)
        fresh = end - utt.decoded
        in_pause = self.pos > self.vad.last_speech + TAIL
        if fresh >= config.INTERIM_INTERVAL_MS * SR // 1000 or (in_pause and fresh > 0):
            return end
        return None             # in silence nothing new arrives, so no wasted decodes

    async def asr_loop(self) -> None:
        loop, pool = asyncio.get_running_loop(), self.models.asr_pool
        while True:
            await self.wake.wait()
            self.wake.clear()
            while True:
                if self.finals:                              # finals take priority
                    utt = self.finals.popleft()
                    if utt is None:
                        await self.math_queue.put(None)
                        continue
                    t0 = time.perf_counter()
                    text = await loop.run_in_executor(pool, utt.transcriber.finish, utt.audio)
                    utt.audio = None
                    if not any(c.isalnum() for c in text):
                        await self.ws.send_json({"type": "discard", "id": utt.id})
                        continue
                    await self.ws.send_json(
                        {"type": "pending", "id": utt.id, "raw_transcript": text})
                    await self.math_queue.put((utt.id, text, t0))
                elif (end := self.interim_due()) is not None:
                    utt = self.current
                    utt.decoded = end
                    audio = self.slice(utt.start, end)
                    committed, tentative = await loop.run_in_executor(
                        pool, utt.transcriber.interim, audio)
                    if not utt.closed and (committed or tentative):
                        await self.ws.send_json({
                            "type": "interim", "id": utt.id, "committed": committed,
                            "tentative": tentative, "text": f"{committed} {tentative}".strip()})
                else:
                    break

    # -- Stage 2 ----------------------------------------------------------------
    async def math_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            item = await self.math_queue.get()
            if item is None:
                await self.ws.send_json({"type": "stopped"})
                continue
            uid, text, t0 = item
            r = await loop.run_in_executor(self.models.math_pool, self.models.math.convert, text)
            await self.ws.send_json({
                "type": "final", "id": uid, "raw_transcript": text,
                "latex_sentence": r.latex_sentence, "has_math": r.has_math,
                "engine": r.engine, "note": r.note,
                "ms": round((time.perf_counter() - t0) * 1000)})

    async def receive_loop(self) -> None:
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes"):
                await self.on_audio(msg["bytes"])
            elif msg.get("text"):
                try:
                    kind = json.loads(msg["text"]).get("type")
                except (ValueError, AttributeError):
                    continue
                if kind == "start":
                    self.reset_audio()
                elif kind == "stop":
                    await self.on_stop()

    async def run(self) -> None:
        tasks = [asyncio.create_task(t) for t in
                 (self.receive_loop(), self.asr_loop(), self.math_loop())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                t.result()                  # surface worker crashes
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def same_origin(ws: WebSocket) -> bool:
    """Browsers let any website open a socket to localhost, so check the origin.

    Behind a hosting proxy the Host header can name the internal address, so the
    public host in X-Forwarded-Host also counts. A browser cannot set that header
    itself. ALLOWED_ORIGINS lists any other page origins that may connect.
    """
    origin = ws.headers.get("origin")
    if origin is None:
        return True
    hosts = {ws.headers.get("host")}
    hosts.update(h.strip() for h in ws.headers.get("x-forwarded-host", "").split(",") if h.strip())
    return urlparse(origin).netloc in hosts or origin.rstrip("/") in config.ALLOWED_ORIGINS


@app.websocket("/ws/transcribe")
async def transcribe(ws: WebSocket):
    if not same_origin(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    models: Models = ws.app.state.models
    try:
        if not models.ready.is_set():
            await ws.send_json(models.status())
            await models.ready.wait()
        await ws.send_json(models.status())
        if models.error:
            await ws.close(code=1011)
            return
        await Session(ws, models).run()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.exception("Session failed")
        try:
            await ws.send_json({"type": "error", "message": f"Server error: {type(e).__name__}"})
            await ws.close(code=1011)
        except Exception:
            pass


class ConvertRequest(BaseModel):
    text: str = Field(max_length=2000)


@app.post("/api/convert")
async def convert_text(req: ConvertRequest):
    """Try Stage 2 on typed text, without a microphone."""
    models: Models = app.state.models
    await models.ready.wait()
    if models.error:
        return {"error": models.error}
    r = await asyncio.get_running_loop().run_in_executor(
        models.math_pool, models.math.convert, req.text.strip())
    return {"raw_transcript": req.text, **r.__dict__}


@app.get("/api/status")
async def status():
    return app.state.models.status()


@app.get("/")
async def index(request: Request):
    # The page itself may only talk to this server, also over wss:// when hosted.
    host = request.headers.get("x-forwarded-host", "").split(",")[0].strip() \
        or request.headers.get("host", "")
    own = f" wss://{host} ws://{host}" if re.fullmatch(r"[A-Za-z0-9.\-]+(:\d+)?", host) else ""
    return FileResponse(config.FRONTEND_DIR / "index.html", headers={
        "Cache-Control": "no-cache",
        "Content-Security-Policy":
            "default-src 'self'; script-src 'self' 'unsafe-inline' blob:; worker-src blob:; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            f"connect-src 'self' ws://localhost:* ws://127.0.0.1:*{own}"})


app.mount("/vendor", StaticFiles(directory=config.FRONTEND_DIR / "vendor"), name="vendor")


if __name__ == "__main__":
    import uvicorn
    import os
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
