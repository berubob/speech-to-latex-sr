"""Stage 1: NVIDIA FastConformer (NeMo) with a LocalAgreement-2 streaming policy.

The growing utterance is re-decoded every few hundred ms. The newest words of
each hypothesis still change, so LocalAgreement-2 (Machacek et al.,
ufal/whisper_streaming) commits a word only after two consecutive hypotheses
agree on it. Committed words never change again.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from . import config


@dataclass
class Word:
    start: float        # seconds from the start of the decoded audio
    end: float
    text: str           # with a leading space

    @property
    def key(self) -> str:
        """Comparison form: agreement ignores case and punctuation."""
        return re.sub(r"[^\w+\-=/^²³]", "", self.text.lower()) or self.text.strip()


class NemoASR:
    """Loads the FastConformer checkpoint and returns time-stamped words."""

    def __init__(self, path=config.ASR_MODEL):
        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.utils import logging as nemo_logging

        if not path.is_file():
            raise FileNotFoundError(
                f"{path.name} is missing. Run: python scripts/download_models.py")
        nemo_logging.setLevel(logging.ERROR)
        self.torch = torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.name = f"NeMo {path.stem} ({device})"
        self.model = ASRModel.restore_from(str(path), map_location=device).eval()
        # The first inference allocates buffers; do it now instead of on the first word.
        self.words(np.zeros(config.SAMPLE_RATE, np.float32))

    def words(self, audio: np.ndarray) -> list[Word]:
        with self.torch.inference_mode():
            out = self.model.transcribe(audio=[audio.astype(np.float32)], batch_size=1,
                                        timestamps=True, verbose=False)
        if isinstance(out, tuple):          # some NeMo versions return (best, all)
            out = out[0]
        stamps = (out[0].timestamp or {}).get("word")
        if stamps:
            return [Word(float(w["start"]), float(w["end"]), " " + w["word"]) for w in stamps]
        # No timestamps: spread the words evenly so LocalAgreement still works.
        tokens = (out[0].text or "").split()
        step = len(audio) / config.SAMPLE_RATE / max(len(tokens), 1)
        return [Word(i * step, (i + 1) * step, " " + t) for i, t in enumerate(tokens)]


class LocalAgreement:
    """Commits the longest common prefix of two consecutive hypotheses."""

    def __init__(self):
        self.committed: list[Word] = []
        self.tentative: list[Word] = []

    def update(self, hypothesis: list[Word]) -> None:
        new = self.after_committed(hypothesis)
        n = 0
        while n < min(len(new), len(self.tentative)) and new[n].key == self.tentative[n].key:
            n += 1
        self.committed += new[:n]
        self.tentative = new[n:]

    def after_committed(self, words: list[Word]) -> list[Word]:
        """Drop the part of a hypothesis that repeats committed words."""
        if not self.committed:
            return words
        t = self.committed[-1].end
        new = [w for w in words if w.start > t - 0.1]
        # Timestamps jitter, so also strip an overlapping n-gram at the seam.
        if new and abs(new[0].start - t) < 1.0:
            for n in range(min(5, len(new), len(self.committed)), 0, -1):
                if [w.key for w in self.committed[-n:]] == [w.key for w in new[:n]]:
                    return new[n:]
        return new


def join(words: list[Word]) -> str:
    return re.sub(r"\s+", " ", "".join(w.text for w in words)).strip()


class UtteranceTranscriber:
    """Incremental transcription of one utterance. Runs in the ASR thread."""

    def __init__(self, asr):
        self.asr = asr
        self.agree = LocalAgreement()
        self.offset = 0.0           # seconds trimmed off the front so far
        self.frozen = 0             # committed words whose audio was trimmed

    def _decode(self, audio: np.ndarray) -> list[Word]:
        buf = audio[int(self.offset * config.SAMPLE_RATE):]
        if len(buf) < config.SAMPLE_RATE // 10:
            return []
        return [Word(w.start + self.offset, w.end + self.offset, w.text)
                for w in self.asr.words(buf)]

    def interim(self, audio: np.ndarray) -> tuple[str, str]:
        """Returns (committed text, tentative text)."""
        self.agree.update(self._decode(audio))
        self._trim(len(audio) / config.SAMPLE_RATE)
        return join(self.agree.committed), join(self.agree.tentative)

    def finish(self, audio: np.ndarray) -> str:
        """Final pass over everything not yet trimmed."""
        words = self._decode(audio)
        if self.frozen:
            seam = LocalAgreement()
            seam.committed = self.agree.committed[:self.frozen]
            words = seam.committed + seam.after_committed(words)
        return join(words)

    def _trim(self, duration: float) -> None:
        """Keep decoding cost bounded on long utterances."""
        if duration - self.offset <= config.BUFFER_TRIM_S:
            return
        candidates = range(self.frozen, len(self.agree.committed))
        if not candidates:
            return
        # Cut after the last committed word, preferring the end of a sentence.
        stops = [i for i in candidates if self.agree.committed[i].text.rstrip()[-1:] in ".?!"]
        cut = (stops or list(candidates))[-1]
        self.frozen = cut + 1
        self.offset = max(self.offset, self.agree.committed[cut].end)
