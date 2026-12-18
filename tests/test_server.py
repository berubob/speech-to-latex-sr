"""End-to-end over a real WebSocket. tests/speech.wav holds three synthetic
sentences. Whisper is replaced by a script, because weights are not needed to
test buffering, VAD, agreement, ordering and the protocol."""
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config, main
from backend.streaming_asr import LocalAgreement, UtteranceTranscriber, Word, join

SCRIPT = ["The integral of sign x dx.", "Welcome to the lecture, this sentence has no formulas.",
          "The area is pie r squared."]


class ScriptedASR:
    """Reveals three words per second and gets the newest word wrong at first."""
    name = "scripted"

    def __init__(self): self.n = 0

    def words(self, audio, context="", final=False):
        assert audio.dtype == np.float32 and 0 < np.abs(audio).max() <= 1
        text = SCRIPT[self.n % 3].split()
        if final:
            self.n += 1
        else:
            k = int(len(audio) / config.SAMPLE_RATE * 3)
            text = text[:k] + (["uh"] if k < len(text) else [])
        return [Word(i / 3, (i + 1) / 3, " " + w) for i, w in enumerate(text)]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "make_asr", ScriptedASR)
    monkeypatch.setattr(config, "MATH_BACKEND", "rules")
    with TestClient(main.app) as c:
        yield c


def speech():
    with wave.open(str(Path(__file__).with_name("speech.wav"))) as w:
        return w.readframes(w.getnframes())


def until(ws, kind):
    out = []
    while not out or out[-1]["type"] != kind:
        out.append(ws.receive_json())
        assert out[-1]["type"] != "error", out[-1]
    return out


def stream(ws, pcm, speed=8):
    for i in range(0, len(pcm), 3200):
        ws.send_bytes(pcm[i:i + 3200])
        time.sleep(0.1 / speed)


def test_full_session(client):
    with client.websocket_connect("/ws/transcribe") as ws:
        until(ws, "status")
        ws.send_json({"type": "start"})
        stream(ws, speech())
        ws.send_json({"type": "stop"})
        msgs = until(ws, "stopped")
    finals = [m for m in msgs if m["type"] == "final"]
    assert [m["latex_sentence"] for m in finals] == [
        r"The integral of $\sin(x) \, dx$.", SCRIPT[1], r"The area is $\pi r^2$."]
    assert [m["raw_transcript"] for m in finals] == SCRIPT
    assert [m["has_math"] for m in finals] == [True, False, True]
    for f in finals:
        interims = [m for m in msgs if m["type"] == "interim" and m["id"] == f["id"]]
        assert len(interims) >= 2
        for a, b in zip(interims, interims[1:]):        # flicker-free: committed only grows
            assert b["committed"].startswith(a["committed"])
        assert not any("uh" in m["committed"] for m in interims)


def test_stop_flushes_without_waiting_for_a_pause(client):
    with client.websocket_connect("/ws/transcribe") as ws:
        until(ws, "status")
        stream(ws, speech()[:int(2.6 * 32000)])
        ws.send_json({"type": "stop"})
        assert [m["raw_transcript"] for m in until(ws, "stopped") if m["type"] == "final"] \
            == SCRIPT[:1]


def test_silence_and_noise_produce_nothing(client):
    rng = np.random.default_rng(0)
    pcm = (rng.normal(0, 300, 48000)).astype("<i2").tobytes()
    with client.websocket_connect("/ws/transcribe") as ws:
        until(ws, "status")
        stream(ws, bytes(64000) + pcm, speed=30)
        ws.send_text("not json"); ws.send_text("[]"); ws.send_bytes(b"\x01")
        ws.send_json({"type": "stop"})
        assert [m["type"] for m in until(ws, "stopped")] == ["stopped"]


def test_nonstop_speech_is_cut(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UTTERANCE_S", 1.5)
    with client.websocket_connect("/ws/transcribe") as ws:
        until(ws, "status")
        stream(ws, speech()[int(4.5 * 32000):int(7.8 * 32000)])
        ws.send_json({"type": "stop"})
        assert len([m for m in until(ws, "stopped") if m["type"] == "final"]) >= 2


def test_other_websites_cannot_connect(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/transcribe", headers={"origin": "https://evil.example"}):
            pass


def test_hosted_behind_a_proxy(client, monkeypatch):
    # The proxy forwards the public host; the page from that host may connect.
    public = {"origin": "https://stl.example.org", "x-forwarded-host": "stl.example.org"}
    with client.websocket_connect("/ws/transcribe", headers=public) as ws:
        assert until(ws, "status")[-1]["type"] == "status"
    monkeypatch.setattr(config, "ALLOWED_ORIGINS", {"https://notes.example.org"})
    with client.websocket_connect("/ws/transcribe", headers={"origin": "https://notes.example.org"}) as ws:
        assert until(ws, "status")[-1]["type"] == "status"
    csp = client.get("/", headers={"x-forwarded-host": "stl.example.org"}).headers["content-security-policy"]
    assert "wss://stl.example.org" in csp
    bad = client.get("/", headers={"x-forwarded-host": "a.org; script-src *"}).headers["content-security-policy"]
    assert "script-src *" not in bad


def test_convert_endpoint_and_page(client):
    r = client.post("/api/convert", json={"text": "x squared equals four"}).json()
    assert r["latex_sentence"] == "$x^2 = 4$"
    assert "Finalized Notes" in client.get("/").text
    assert client.get("/vendor/katex/katex.min.js").status_code == 200


def W(text, t0=0.0):
    return [Word(t0 + i * .3, t0 + i * .3 + .3, " " + w) for i, w in enumerate(text.split())]


def test_local_agreement():
    a = LocalAgreement()
    a.update(W("the integral of sign")); assert join(a.committed) == ""
    a.update(W("The integral of sine x")); assert join(a.committed) == "The integral of"
    a.update(W("the integral of sine x dx"))
    assert join(a.committed) == "The integral of sine x" and join(a.tentative) == "dx"


def test_long_utterance_is_trimmed_without_losing_words(monkeypatch):
    monkeypatch.setattr(config, "BUFFER_TRIM_S", 5)
    said = [f"w{i}" for i in range(60)]          # two words per second
    longest = 0

    class Oracle:
        """Recovers absolute time from the sample values."""
        def words(self, audio, context="", final=False):
            nonlocal longest
            longest = max(longest, len(audio) / 16000)
            lo, hi = float(audio[0]) * 100, float(audio[-1]) * 100
            return [Word(i / 2 - lo, i / 2 + .5 - lo, f" {w}") for i, w in enumerate(said)
                    if i / 2 >= lo - .05 and i / 2 + .5 <= hi + .05]

    audio = np.arange(30 * 16000, dtype=np.float64) / 16000 / 100
    u = UtteranceTranscriber(Oracle())
    for end in np.arange(1, 30.01, .4):
        u.interim(audio[:int(end * 16000)])
    assert u.finish(audio) == " ".join(said)
    assert longest < 8
