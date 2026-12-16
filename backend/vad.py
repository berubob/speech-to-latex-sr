"""Streaming Silero VAD.

faster-whisper ships the Silero VAD ONNX weights, so no extra download and no
PyTorch is needed. Its own wrapper analyses complete recordings. Here the
network's recurrent state is carried across 32 ms frames so that speech onset
and end-of-utterance are detected live.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import onnxruntime
from faster_whisper.utils import get_assets_path

from . import config

FRAME = 512       # samples per decision: 32 ms at 16 kHz
CONTEXT = 64      # the model also sees the last 64 samples of the previous frame


@lru_cache(maxsize=1)
def _session() -> onnxruntime.InferenceSession:
    opts = onnxruntime.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    opts.log_severity_level = 4
    path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
    return onnxruntime.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


class StreamingVAD:
    """Feed samples in any chunk size, get (kind, sample_index) events back.

    kinds: "start"  speech began (index of the first speech sample)
           "end"    END_SILENCE_MS of silence followed the speech
                    (index of the last speech sample, not of the decision)
    """

    def __init__(self, threshold: float = config.VAD_THRESHOLD,
                 end_silence_ms: int = config.END_SILENCE_MS):
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)   # hysteresis
        self.end_silence = end_silence_ms * config.SAMPLE_RATE // 1000
        self.session = _session()
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.context = np.zeros(CONTEXT, np.float32)
        self.pending = np.zeros(0, np.float32)
        self.pos = 0                 # samples consumed so far
        self.speaking = False        # inside an utterance (short pauses included)
        self.last_speech = 0         # end of the most recent speech frame
        self.speech_samples = 0      # amount of speech in the current utterance

    def _prob(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, frame])[None]
        out, self.h, self.c = self.session.run(None, {"input": x, "h": self.h, "c": self.c})
        self.context = frame[-CONTEXT:]
        return float(np.asarray(out).reshape(-1)[0])

    def feed(self, samples: np.ndarray) -> list[tuple[str, int]]:
        self.pending = np.concatenate([self.pending, samples])
        events = []
        while len(self.pending) >= FRAME:
            frame, self.pending = self.pending[:FRAME], self.pending[FRAME:]
            p = self._prob(frame)
            begin, self.pos = self.pos, self.pos + FRAME
            if p >= self.threshold or (self.speaking and p >= self.neg_threshold):
                if not self.speaking:
                    self.speaking = True
                    self.speech_samples = 0
                    events.append(("start", begin))
                self.last_speech = self.pos
                self.speech_samples += FRAME
            elif self.speaking and self.pos - self.last_speech >= self.end_silence:
                self.speaking = False
                events.append(("end", self.last_speech))
        return events
