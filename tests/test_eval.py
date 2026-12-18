"""The evaluation harness, on a three-clip copy of the Speech2Latex layout."""
import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("datasets"); pytest.importorskip("jiwer"); pytest.importorskip("whisper_normalizer")
from datasets import Audio, Dataset  # noqa: E402

from backend.streaming_asr import Word  # noqa: E402
from eval import evaluate as ev  # noqa: E402

SAID = ["the integral of sine x d x", "welcome to the lecture this sentence has no formulas",
        "the area is pi r squared"]
LATEX = [r"The integral of $\sin x\,dx$", "Welcome to the lecture, this sentence has no formulas",
         r"The area is $\pi r^2$"]
CUTS = [(0.9, 3.0), (4.6, 8.0), (9.7, 11.5)]          # seconds in tests/speech.wav


@pytest.fixture
def data_dir(tmp_path):
    with wave.open(str(Path(__file__).with_name("speech.wav"))) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    clips = []
    for a, b in CUTS:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as o:          # stored at 48 kHz like a typical upload
            o.setnchannels(1); o.setsampwidth(2); o.setframerate(48000)
            seg = x[int(a * 16000):int(b * 16000)].astype(float)
            o.writeframes(np.interp(np.arange(len(seg) * 3) / 3, np.arange(len(seg)), seg)
                          .astype("<i2").tobytes())
        clips.append({"bytes": buf.getvalue(), "path": None})
    ds = Dataset.from_dict({
        "spk": ["a", "b", "c"], "language": ["eng"] * 3, "sentence_id": [1, 2, 3],
        "is_tts": [1, 0, 1], "pronunciation": SAID, "whisper_text": SAID,
        "sentence": LATEX, "audio_path": clips}).cast_column("audio_path", Audio())
    ds.save_to_disk(str(tmp_path / "s2l_sentences_test"))
    return tmp_path / "s2l_sentences_test"


class Oracle:
    """Says the reference, revealing it over time, with one wrong word in the noisy run."""
    name = "oracle"

    def __init__(self): self.text, self.noisy = "", False

    def words(self, audio, context="", final=False):
        words = self.text.split()
        if self.noisy:
            words = ["sign" if w == "sine" else w for w in words]
        k = len(words) if final else int(len(words) * min(1, len(audio) / 16000 / 2))
        return [Word(i * .2, i * .2 + .2, " " + w) for i, w in enumerate(words[:k])]


def test_harness(data_dir, tmp_path, monkeypatch):
    oracle = Oracle()
    monkeypatch.setattr(ev, "load_asr", lambda name, args: oracle)
    real_render = ev.render

    def render(sample, cond, pool, files, seed):
        oracle.text, oracle.noisy = sample.reference, cond != "clean"
        return real_render(sample, cond, pool, files, seed)

    monkeypatch.setattr(ev, "render", render)
    out = tmp_path / "res"
    ev.main(["--asr", "faster-whisper", "--conditions", "clean", "pink:10", "--stage2", "rules",
             "--data-dir", str(data_dir), "--limit", "0", "--out", str(out)])
    s = json.loads((out / "summary.json").read_text())
    clean, noisy = s["asr"]["faster-whisper|clean"], s["asr"]["faster-whisper|pink:10"]
    assert clean["wer"] == 0 and clean["clips"] == 3
    assert noisy["wer"] == pytest.approx(1 / 22)                   # 'sign' for 'sine'
    lat = clean["latency"]
    assert lat["endpointed_rate"] == 1
    assert 1.15 < lat["endpoint"]["p50"] < 1.35                    # END_SILENCE_MS + one frame
    assert 0.35 < lat["interim_gap"]["p50"] < 0.45                 # INTERIM_INTERVAL_MS
    assert lat["first_partial"]["p50"] < 0.8
    sysrow = s["systems"]["faster-whisper + rules|clean"]
    assert sysrow["engine_share"]["none"] == pytest.approx(1 / 3)
    assert "| faster-whisper + rules | clean |" in (out / "summary.md").read_text()

    # Resume: nothing is recomputed, Stage 1 is not even loaded.
    monkeypatch.setattr(ev, "load_asr", lambda *a: (_ for _ in ()).throw(AssertionError))
    ev.main(["--asr", "faster-whisper", "--conditions", "clean", "pink:10", "--stage2", "rules",
             "--data-dir", str(data_dir), "--limit", "0", "--out", str(out), "--resume"])


def test_noise_is_at_the_requested_snr(data_dir):
    s = ev.Sample(0, "x", "", 0, "", "", np.sin(np.arange(32000) / 5).astype(np.float32) * .05)
    for snr in (20, 5, 0):
        y = ev.render(s, f"white:{snr}", [s], [], 0)
        lead = int(ev.LEAD_S * 16000)
        noise = y.copy(); noise[lead:lead + 32000] -= s.audio
        got = 10 * np.log10(np.mean(s.audio ** 2) / np.mean(noise ** 2))
        assert abs(got - snr) < 0.3


def test_normalisation():
    n = ev.normalize
    assert n("x² + y = 2π") == n("x squared plus y equals two pi")
    assert n("sin(x) dx") == n("sine x d x")
    assert n("Let G be two-regular.") == n("let g be 2-regular")
