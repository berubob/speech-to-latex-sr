"""Stage 1: faster-whisper with a LocalAgreement-2 streaming policy.

Whisper is not a streaming model, so the growing utterance is re-decoded every
few hundred ms. The raw hypotheses flicker at the tail. LocalAgreement-2
(Machacek et al., ufal/whisper_streaming) commits a word only after two
consecutive hypotheses agree on it. Committed words never change again.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

from . import config


@dataclass
class Word:
    start: float        # seconds from the start of the utterance
    end: float
    text: str           # includes Whisper's leading space

    @property
    def key(self) -> str:
        """Comparison form: agreement ignores case and punctuation."""
        return re.sub(r"[^\w+\-=/^²³]", "", self.text.lower()) or self.text.strip()


class WhisperASR:
    """Thin wrapper so the model can be swapped or faked in tests."""

    def __init__(self):
        import ctranslate2
        from faster_whisper import WhisperModel

        device = config.WHISPER_DEVICE
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
        compute = config.WHISPER_COMPUTE
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"
        self.name = f"faster-whisper {config.WHISPER_MODEL} ({device}, {compute})"
        self.model = WhisperModel(config.WHISPER_MODEL, device=device, compute_type=compute,
                                  cpu_threads=config.WHISPER_THREADS,
                                  local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")
        # First inference allocates buffers; do it now instead of on the first word.
        self.words(np.zeros(config.SAMPLE_RATE, np.float32))

    def words(self, audio: np.ndarray, context: str = "", final: bool = False) -> list[Word]:
        prompt = " ".join(p for p in (config.WHISPER_PROMPT, context) if p)
        segments, _ = self.model.transcribe(
            audio,
            language=config.WHISPER_LANGUAGE,
            beam_size=config.FINAL_BEAM_SIZE if final else 1,
            temperature=[0.0, 0.2, 0.4] if final else 0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            word_timestamps=True,
            vad_filter=False,               # our streaming VAD already did this
        )
        return [Word(w.start, w.end, w.word) for s in segments for w in (s.words or [])]


class NemoASR:
    """NVIDIA FastConformer (CTC, RNNT or TDT) through NeMo, same interface as WhisperASR.

    NeMo has no text prompt, so ``context`` is ignored, and decoding is greedy
    for both interim and final passes.
    """

    def __init__(self, model_name: str | None = None):
        import logging as _logging

        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.utils import logging as nemo_logging

        nemo_logging.setLevel(_logging.ERROR)
        name = model_name or config.NEMO_MODEL
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.name = f"NeMo {os.path.basename(name).removesuffix('.nemo')} ({self.device})"
        if name.endswith(".nemo"):          # a saved checkpoint (scripts/download_models.py --nemo)
            path = name if os.path.isabs(name) else str(config.ROOT / name)   # relative to the project
            self.model = ASRModel.restore_from(path, map_location=self.device)
        else:                               # a Hugging Face / NGC name, downloaded on first use
            self.model = ASRModel.from_pretrained(name, map_location=self.device)
        self.model.eval()
        self.torch = torch
        self.words(np.zeros(config.SAMPLE_RATE, np.float32))

    def words(self, audio: np.ndarray, context: str = "", final: bool = False) -> list[Word]:
        with self.torch.inference_mode():
            out = self.model.transcribe(audio=[audio.astype(np.float32)], batch_size=1,
                                        timestamps=True, verbose=False)
        if isinstance(out, tuple):          # some RNNT versions return (best, all)
            out = out[0]
        hyp = out[0]
        if isinstance(hyp, str):
            text, stamps = hyp, None
        else:
            text = hyp.text or ""
            stamps = (getattr(hyp, "timestamp", None) or {}).get("word")
        if stamps:
            return [Word(float(w["start"]), float(w["end"]), " " + w["word"]) for w in stamps]
        # No timestamps: spread the words evenly so LocalAgreement still works.
        tokens = text.split()
        step = len(audio) / config.SAMPLE_RATE / max(len(tokens), 1)
        return [Word(i * step, (i + 1) * step, " " + t) for i, t in enumerate(tokens)]


def make_asr():
    """SWAP POINT for Stage 1: ASR_BACKEND=faster-whisper (default) or nemo."""
    if config.ASR_BACKEND == "nemo":
        return NemoASR()
    if config.ASR_BACKEND != "faster-whisper":
        raise ValueError("ASR_BACKEND must be faster-whisper or nemo")
    return WhisperASR()


class LocalAgreement:
    """Commits the longest common prefix of two consecutive hypotheses."""

    def __init__(self):
        self.committed: list[Word] = []
        self.tentative: list[Word] = []

    def update(self, hypothesis: list[Word]) -> None:
        new = self._after_committed(hypothesis)
        n = 0
        while n < min(len(new), len(self.tentative)) and new[n].key == self.tentative[n].key:
            n += 1
        self.committed += new[:n]
        self.tentative = new[n:]

    def _after_committed(self, words: list[Word]) -> list[Word]:
        """Drop the part of the hypothesis that repeats committed words."""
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

    def _decode(self, audio: np.ndarray, final: bool) -> list[Word]:
        buf = audio[int(self.offset * config.SAMPLE_RATE):]
        if len(buf) < config.SAMPLE_RATE // 10:
            return []
        context = join(self.agree.committed[:self.frozen])[-200:]
        return [Word(w.start + self.offset, w.end + self.offset, w.text)
                for w in self.asr.words(buf, context, final)]

    def interim(self, audio: np.ndarray) -> tuple[str, str]:
        """Returns (committed text, tentative text)."""
        self.agree.update(self._decode(audio, final=False))
        self._trim(len(audio) / config.SAMPLE_RATE)
        return join(self.agree.committed), join(self.agree.tentative)

    def finish(self, audio: np.ndarray) -> str:
        """Best-quality pass: beam search over everything not yet trimmed."""
        words = self._decode(audio, final=True)
        if self.frozen:
            kept = self.agree.committed[:self.frozen]
            seam = LocalAgreement()
            seam.committed = list(kept)
            words = kept + seam._after_committed(words)
        return join(words)

    def _trim(self, duration: float) -> None:
        """Keep decoding cost bounded on long utterances."""
        if duration - self.offset <= config.BUFFER_TRIM_S:
            return
        # Cut at the last committed word, preferring the end of a sentence.
        ends = [i for i in range(self.frozen, len(self.agree.committed))]
        if not ends:
            return
        stops = [i for i in ends if self.agree.committed[i].text.rstrip()[-1:] in ".?!"]
        cut = (stops or ends)[-1]
        self.frozen = cut + 1
        self.offset = max(self.offset, self.agree.committed[cut].end)
