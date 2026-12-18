"""WER and latency evaluation of the streaming pipeline on Speech2Latex.

    python -m eval.evaluate --asr faster-whisper nemo --conditions clean babble:10 --limit 200

Dataset   marsianin500/Speech2Latex, split sentences_test (only that folder is downloaded).
          The WER reference is the `pronunciation` column: the sentence as it was spoken.
          The `sentence` column (text with LaTeX) is the Stage 2 reference.

Real-time simulation
    Every clip is streamed exactly as the browser streams it: int16 PCM in 100 ms chunks
    (1600 samples), arriving at the speed of real time. The server-side logic of
    backend/main.py Session is replayed with the same components and constants:
    Silero VAD on 512-sample frames, 300 ms pre-roll, an interim decode whenever 400 ms of
    new speech is available and the ASR thread is free, end of utterance after 1200 ms of
    silence, then the final beam-search decode.

    The clock is virtual by default: decode durations are measured and advance the
    clock, idle waits are skipped. Results equal a real-time run with one ASR thread,
    without waiting for the audio. --wallclock really waits instead.

Latency, per utterance, in seconds (audio time 0 = start of the stream)
    first_partial   first interim text   - VAD speech onset
    interim_gap     mean time between interim updates (target 0.3-0.5 s)
    endpoint        VAD end-of-utterance  - end of speech (about END_SILENCE_MS by design)
    stage1          final transcript      - end of speech (includes endpoint)
    stage2          MathLM time for the sentence
    e2e             stage1 + stage2      = end of speech -> LaTeX on screen
    rtf             ASR compute time / audio duration (below 1 keeps up with real time)
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "0")        # this batch job may download models/data

import argparse
import io
import json
import random
import re
import statistics
import time
import zlib
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config  # noqa: E402
from backend.streaming_asr import UtteranceTranscriber  # noqa: E402
from backend.vad import StreamingVAD  # noqa: E402

SR = config.SAMPLE_RATE
CHUNK = SR // 10                    # 100 ms, as posted by the browser AudioWorklet
TAIL = int(0.3 * SR)                # same as backend/main.py
LEAD_S, TRAIL_S = 0.5, 2.0          # silence around each clip, so the VAD can end it
REPO = "marsianin500/Speech2Latex"


# =========================================================================
# Data
# =========================================================================
@dataclass
class Sample:
    idx: int
    reference: str          # spoken form ("pronunciation")
    latex: str              # sentence with LaTeX ("sentence")
    is_tts: int
    speaker: str
    dataset_whisper: str    # the dataset's own Whisper transcript, for comparison
    audio: np.ndarray = field(repr=False)


def load_samples(args) -> list[Sample]:
    import soundfile as sf
    import soxr
    from datasets import Audio, load_from_disk

    sub = f"s2l_{args.split}"
    base = Path(args.data_dir)
    folder = base if (base / "state.json").exists() or (base / "dataset_dict.json").exists() \
        else base / sub
    if not folder.exists():
        from huggingface_hub import snapshot_download
        print(f"Downloading {REPO}/{sub} into {base} (about 2.2 GB for sentences_test)...")
        snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{sub}/*"],
                          local_dir=str(base))
    ds = load_from_disk(str(folder))
    if hasattr(ds, "keys"):                             # a DatasetDict
        ds = ds[args.split] if args.split in ds else ds[next(iter(ds))]
    audio_col = next(k for k, f in ds.features.items() if isinstance(f, Audio))
    ds = ds.cast_column(audio_col, Audio(decode=False))
    want_tts = {"all": (0, 1), "human": (0,), "tts": (1,)}[args.speech]
    ds = ds.filter(lambda lang, said, tts: lang == "eng" and bool((said or "").strip())
                   and tts in want_tts, input_columns=["language", "pronunciation", "is_tts"])
    order = list(range(len(ds)))
    random.Random(args.seed).shuffle(order)
    order = sorted(order[:args.limit] if args.limit else order)
    out = []
    for i in order:
        r = ds[i]
        a = r[audio_col]
        data, sr = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"],
                           dtype="float32", always_2d=True)
        x = data.mean(axis=1)
        if sr != SR:
            x = soxr.resample(x, sr, SR).astype(np.float32)
        out.append(Sample(i, r["pronunciation"], r.get("sentence") or "", int(r["is_tts"]),
                          str(r.get("spk", "")), r.get("whisper_text") or "", x))
    print(f"{len(out)} clips, {sum(len(s.audio) for s in out) / SR / 60:.1f} min of speech "
          f"({sum(s.is_tts for s in out)} TTS, {sum(1 - s.is_tts for s in out)} human)")
    return out


# =========================================================================
# Conditions
# =========================================================================
def pink(n: int, rng) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    spec /= np.sqrt(np.maximum(np.arange(len(spec)), 1))
    return np.fft.irfft(spec, n).astype(np.float32)


def make_noise(kind: str, n: int, rng, pool: list[Sample], own: int, noise_files) -> np.ndarray:
    if kind == "white":
        return rng.standard_normal(n).astype(np.float32)
    if kind == "pink":
        return pink(n, rng)
    if kind == "babble":            # six other speakers of the test set talking at once
        others = [s for s in pool if s.idx != own] or pool
        mix = np.zeros(n, np.float32)
        for s in rng.choice(len(others), size=min(6, len(others)), replace=False):
            a = others[s].audio
            a = np.tile(a, n // len(a) + 2)
            start = rng.integers(0, len(a) - n)
            seg = a[start:start + n]
            mix += seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9)
        return mix
    if kind == "file":
        import soundfile as sf
        import soxr
        path = noise_files[rng.integers(len(noise_files))]
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        a = data.mean(axis=1)
        if sr != SR:
            a = soxr.resample(a, sr, SR).astype(np.float32)
        a = np.tile(a, n // len(a) + 2)
        start = rng.integers(0, len(a) - n)
        return a[start:start + n]
    raise ValueError(f"unknown noise {kind!r}")


def render(sample: Sample, condition: str, pool, noise_files, seed: int) -> np.ndarray:
    """Clip with lead/trail silence, plus background noise at the requested SNR."""
    speech = np.concatenate([np.zeros(int(LEAD_S * SR), np.float32), sample.audio,
                             np.zeros(int(TRAIL_S * SR), np.float32)])
    if condition == "clean":
        out = speech
    else:
        kind, snr = condition.split(":")
        rng = np.random.default_rng([seed, sample.idx, zlib.crc32(condition.encode())])
        noise = make_noise(kind, len(speech), rng, pool, sample.idx, noise_files)
        p_speech = np.mean(sample.audio ** 2)         # SNR against the speech itself
        p_noise = np.mean(noise ** 2) + 1e-12
        noise *= np.sqrt(p_speech / (p_noise * 10 ** (float(snr) / 10)))
        out = speech + noise                          # noise also fills the silences
    peak = np.abs(out).max()
    if peak > 0.99:
        out = out * (0.99 / peak)
    # The browser sends 16-bit PCM.
    return (np.round(np.clip(out, -1, 1) * 32767) / 32768).astype(np.float32)


# =========================================================================
# Real-time streaming simulation (mirrors backend/main.py Session)
# =========================================================================
class Clock:
    def __init__(self, wallclock: bool):
        self.wall = wallclock
        self.t0 = time.perf_counter()
        self.virtual = 0.0

    def now(self) -> float:
        return time.perf_counter() - self.t0 if self.wall else self.virtual

    def wait_until(self, t: float) -> None:
        if self.wall:
            time.sleep(max(0.0, t - self.now()))
        else:
            self.virtual = max(self.virtual, t)

    def spend(self, seconds: float) -> None:
        if not self.wall:
            self.virtual += seconds


@dataclass
class UttLog:
    onset: float                        # audio time of the VAD speech start
    speech_end: float | None = None     # audio time of the last speech frame
    end_decided: float | None = None    # when the VAD (or Stop) ended it
    interims: list = field(default_factory=list)       # (time, committed, tentative)
    final: str = ""
    final_ready: float | None = None
    final_compute: float = 0.0
    endpointed: bool = False            # ended by a pause rather than by Stop
    discarded: bool = False


def simulate(asr, audio: np.ndarray, wallclock: bool = False) -> tuple[list[UttLog], float]:
    clock = Clock(wallclock)
    vad = StreamingVAD()
    n_chunks = -(-len(audio) // CHUNK)
    arrival = lambda k: (k + 1) * CHUNK / SR       # chunk k is complete after its 100 ms
    min_speech = config.MIN_SPEECH_MS * SR // 1000
    utts: list[UttLog] = []
    finals: deque = deque()
    cur = None              # (UttLog, transcriber, start_sample, decoded_until)
    pos = 0
    compute = 0.0

    def close(end_sample: int, decided: float, endpointed: bool):
        nonlocal cur
        if not cur:
            return
        log, tr, start, _ = cur
        cur = None
        log.speech_end = vad.last_speech / SR
        log.end_decided, log.endpointed = decided, endpointed
        if vad.speech_samples < min_speech:
            log.discarded = True
            return
        finals.append((log, tr, audio[start:min(end_sample, pos)]))

    k, stopped = 0, False
    while True:
        while k < n_chunks and arrival(k) <= clock.now() + 1e-9:
            chunk = audio[k * CHUNK:(k + 1) * CHUNK]
            pos += len(chunk)
            for kind, index in vad.feed(chunk):
                if kind == "start":
                    log = UttLog(onset=index / SR)
                    utts.append(log)
                    start = max(index - config.PRE_ROLL_MS * SR // 1000, 0)
                    cur = (log, UtteranceTranscriber(asr), start, start)
                else:
                    close(index + TAIL, arrival(k), True)
            if cur and pos - cur[2] > config.MAX_UTTERANCE_S * SR:
                close(pos, arrival(k), False)
                vad.speech_samples = 0
                log = UttLog(onset=pos / SR)
                utts.append(log)
                cur = (log, UtteranceTranscriber(asr), pos, pos)
            k += 1
        if k == n_chunks and not stopped:                  # the user presses Stop
            stopped = True
            close(min(pos, vad.last_speech + TAIL), clock.now(), False)

        job = None
        if finals:
            job = "final"
        elif cur and vad.speech_samples >= min_speech:
            end = min(pos, vad.last_speech + TAIL)
            fresh = end - cur[3]
            if fresh >= config.INTERIM_INTERVAL_MS * SR // 1000 or (
                    pos > vad.last_speech + TAIL and fresh > 0):
                job = "interim"

        if job == "final":
            log, tr, clip = finals.popleft()
            t = time.perf_counter()
            log.final = tr.finish(clip)
            d = time.perf_counter() - t
            clock.spend(d)
            compute += d
            log.final_compute = d
            log.final_ready = clock.now()
        elif job == "interim":
            log, tr, start, _ = cur
            cur = (log, tr, start, end)
            t = time.perf_counter()
            committed, tentative = tr.interim(audio[start:end])
            d = time.perf_counter() - t
            clock.spend(d)
            compute += d
            if (committed or tentative) and cur and cur[0] is log:
                log.interims.append((clock.now(), committed, tentative))
        elif k < n_chunks:
            clock.wait_until(arrival(k))
        else:
            break
    return utts, compute


# =========================================================================
# Metrics
# =========================================================================
SYMBOLS = [("≤", " less than or equal to "), ("≥", " greater than or equal to "),
           ("≠", " not equal to "), ("≈", " approximately "), ("±", " plus or minus "),
           ("∞", " infinity "), ("√", " square root of "), ("∫", " integral "), ("∑", " sum "),
           ("²", " squared "), ("³", " cubed "), ("=", " equals "), ("+", " plus "),
           ("×", " times "), ("÷", " divided by "), ("<", " less than "), (">", " greater than "),
           ("%", " percent "), ("^", " to the power of "), ("π", " pi "), ("θ", " theta "),
           ("α", " alpha "), ("β", " beta "), ("λ", " lambda "), ("μ", " mu "), ("σ", " sigma "),
           ("ε", " epsilon "), ("δ", " delta "), ("φ", " phi "), ("ω", " omega ")]
ABBREV = {"sin": "sine", "cos": "cosine", "tan": "tangent", "sinh": "hyperbolic sine",
          "cosh": "hyperbolic cosine", "lim": "limit", "max": "maximum", "min": "minimum",
          "sqrt": "square root", "eq": "equation", "vs": "versus"}
_normalizer = None


def normalize(text: str) -> str:
    """Spoken-form normalisation used for both reference and hypothesis.

    ASR systems sometimes write symbols ("x²", "a = b") where the reference has words,
    so symbols are verbalised first. Then Whisper's English normaliser handles case,
    punctuation, spelling variants and number formats (it removes text in brackets,
    which is why brackets become spaces first).
    """
    global _normalizer
    if _normalizer is None:
        from whisper_normalizer.english import EnglishTextNormalizer
        _normalizer = EnglishTextNormalizer()
    # TTS references mark formulas with <formula_start>/<formula_end>; these are not spoken.
    t = re.sub(r"</?formula_(?:start|end)>", " ", text)
    for sym, word in SYMBOLS:
        t = t.replace(sym, word)
    t = re.sub(r"(?<=\w)\s*-\s*(?=\d)", " minus ", t)      # "x - 1", but keep "two-regular"
    t = re.sub(r"[()\[\]{}]", " ", t)
    t = re.sub(r"\bd([a-zθ])\b", r"d \1", t)                  # "dx" -> "d x", as spoken
    t = re.sub(r"[A-Za-z]+", lambda m: ABBREV.get(m.group().lower(), m.group()), t)
    return _normalizer(t)


def wer_stats(refs: list[str], hyps: list[str]) -> dict:
    import jiwer
    pairs = [(normalize(r), normalize(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r.strip()]
    if not pairs:
        return {}
    o = jiwer.process_words([r for r, _ in pairs], [h for _, h in pairs])
    c = jiwer.process_characters([r for r, _ in pairs], [h for _, h in pairs])
    n = o.hits + o.substitutions + o.deletions
    return {"wer": o.wer, "cer": c.cer, "sub": o.substitutions / n, "del": o.deletions / n,
            "ins": o.insertions / n, "ref_words": n, "clips": len(pairs)}


def latex_cer(refs: list[str], hyps: list[str]) -> float | None:
    """Secondary Stage 2 score. Format-sensitive: \\sin x and \\sin(x) count as different."""
    import jiwer
    squash = lambda s: re.sub(r"\s+|\$", "", s)
    pairs = [(squash(r), squash(h)) for r, h in zip(refs, hyps) if squash(r)]
    return jiwer.cer([r for r, _ in pairs], [h for _, h in pairs]) if pairs else None


def dist(values: list[float]) -> dict:
    v = sorted(x for x in values if x is not None)
    if not v:
        return {}
    pick = lambda q: v[min(len(v) - 1, int(round(q * (len(v) - 1))))]
    return {"mean": statistics.fmean(v), "p50": pick(.5), "p90": pick(.9), "n": len(v)}


# =========================================================================
# Runner
# =========================================================================
def load_asr(name: str, args):
    if name == "faster-whisper":
        from backend.streaming_asr import WhisperASR
        if args.whisper_model:
            config.WHISPER_MODEL = args.whisper_model
        return WhisperASR()
    if name == "nemo":
        from backend.streaming_asr import NemoASR
        return NemoASR(args.nemo_model)
    raise ValueError(name)


def load_stage2(name: str):
    from backend.mathlm import MathConverter
    config.MATH_BACKEND = name
    conv = MathConverter()
    conv.load()
    if name != "rules" and not conv.ready:
        raise SystemExit(f"Stage 2 backend {name!r} is not available: {conv.error}")
    return conv


def run(args) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args)
    noise_files = sorted(str(p) for p in Path(args.noise_dir).rglob("*.wav")) \
        if args.noise_dir else []
    if any(c.startswith("file:") for c in args.conditions) and not noise_files:
        raise SystemExit("--noise-dir with .wav files is needed for file:<snr> conditions")

    rows_path = out_dir / "utterances.jsonl"
    done = set()
    if rows_path.exists() and args.resume:
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["asr"], r["condition"], r["idx"]))
    elif rows_path.exists():
        rows_path.unlink()

    for asr_name in args.asr:
        todo = [(c, s) for c in args.conditions for s in samples
                if (asr_name, c, s.idx) not in done]
        if not todo:
            continue
        print(f"\n== Stage 1: {asr_name}")
        asr = load_asr(asr_name, args)
        t_start = time.time()
        with rows_path.open("a") as f:
            for i, (cond, s) in enumerate(todo, 1):
                audio = render(s, cond, samples, noise_files, args.seed)
                utts, compute = simulate(asr, audio, args.wallclock)
                kept = [u for u in utts if not u.discarded and u.final.strip()]
                row = {
                    "asr": asr_name, "asr_model": getattr(asr, "name", asr_name),
                    "condition": cond, "idx": s.idx, "is_tts": s.is_tts, "speaker": s.speaker,
                    "reference": s.reference, "latex_reference": s.latex,
                    "dataset_whisper": s.dataset_whisper,
                    "hypothesis": " ".join(u.final.strip() for u in kept),
                    "segments": [u.final for u in kept],
                    "audio_s": len(s.audio) / SR, "compute_s": compute,
                    "utterances": [asdict(u) | {"interims": len(u.interims),
                                                "interim_times": [t for t, *_ in u.interims]}
                                   for u in utts],
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                if i % 10 == 0 or i == len(todo):
                    rate = (time.time() - t_start) / i
                    print(f"  {i}/{len(todo)}  {cond:<10} ~{rate * (len(todo) - i) / 60:.0f} min left")
        del asr

    rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
    rows = [r for r in rows if r["asr"] in args.asr and r["condition"] in args.conditions
            and r["idx"] in {s.idx for s in samples}]

    # ---- Stage 2 on each finalized sentence -----------------------------------
    stage2_path = out_dir / "stage2.jsonl"
    s2_done = {}
    if stage2_path.exists() and args.resume:
        for line in stage2_path.read_text().splitlines():
            r = json.loads(line)
            s2_done[(r["backend"], r["asr"], r["condition"], r["idx"])] = r
    for backend in args.stage2:
        todo = [r for r in rows if (backend, r["asr"], r["condition"], r["idx"]) not in s2_done]
        if not todo:
            continue
        print(f"\n== Stage 2: {backend} on {len(todo)} transcripts")
        conv = load_stage2(backend)
        gap = 60.0 / args.gemini_rpm if backend == "gemini" and args.gemini_rpm else 0.0
        with stage2_path.open("a") as f:
            for r in todo:
                outs, times, engines = [], [], []
                for seg in r["segments"]:
                    t = time.perf_counter()
                    res = conv.convert(seg)
                    times.append(time.perf_counter() - t)
                    outs.append(res.latex_sentence)
                    engines.append(res.engine)
                    if gap and res.engine != "none":
                        time.sleep(gap)
                rec = {"backend": backend, "asr": r["asr"], "condition": r["condition"],
                       "idx": r["idx"], "latex": " ".join(outs), "times": times,
                       "engines": engines}
                s2_done[(backend, r["asr"], r["condition"], r["idx"])] = rec
                f.write(json.dumps(rec) + "\n")

    summarize(rows, s2_done, args, out_dir)


def utterance_latencies(rows: list[dict]) -> dict:
    fp, gaps, endp, s1, comp, closed = [], [], [], [], [], []
    endpointed = total = 0
    for r in rows:
        for u in r["utterances"]:
            if u["discarded"] or u["final_ready"] is None:
                continue
            total += 1
            endpointed += u["endpointed"]
            times = u["interim_times"]
            if times:
                fp.append(times[0] - u["onset"])
                if len(times) > 1:
                    gaps.append(statistics.fmean(np.diff(times)))
            if u["endpointed"]:          # only real pauses: Stop has no silence wait
                endp.append(u["end_decided"] - u["speech_end"])
                s1.append(u["final_ready"] - u["speech_end"])
            comp.append(u["final_compute"])
            closed.append(u["final_ready"] - u["end_decided"])
    return {"first_partial": dist(fp), "interim_gap": dist(gaps), "endpoint": dist(endp),
            "stage1": dist(s1), "final_decode": dist(comp), "after_close": dist(closed),
            "endpointed_rate": endpointed / total if total else None,
            "rtf": sum(r["compute_s"] for r in rows) / sum(r["audio_s"] + LEAD_S + TRAIL_S
                                                           for r in rows)}


def summarize(rows, s2, args, out_dir: Path) -> None:
    summary = {"settings": {k: v for k, v in vars(args).items()},
               "pipeline": {"chunk_ms": 100, "vad_frame": 512,
                            "interim_interval_ms": config.INTERIM_INTERVAL_MS,
                            "end_silence_ms": config.END_SILENCE_MS,
                            "pre_roll_ms": config.PRE_ROLL_MS, "final_beam": config.FINAL_BEAM_SIZE},
               "asr": {}, "systems": {}}
    lines = ["# Evaluation results", "",
             f"Dataset: {REPO} / {args.split}, {len({r['idx'] for r in rows})} clips, "
             f"seed {args.seed}. WER reference: `pronunciation` (spoken form).", ""]

    def fmt(d, key="p50"):
        return f"{d[key]:.2f}" if d else "-"

    # ---- Stage 1 table ---------------------------------------------------------
    lines += ["## Stage 1: WER and latency", "",
              "| ASR | Condition | WER | CER | Sub/Del/Ins | First partial p50 | Interim gap p50 "
              "| Ended by pause | Endpoint p50 | Final after speech p50 / p90 "
              "| Final after close p50 | RTF |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for asr in args.asr:
        for cond in args.conditions:
            sub = [r for r in rows if r["asr"] == asr and r["condition"] == cond]
            if not sub:
                continue
            w = wer_stats([r["reference"] for r in sub], [r["hypothesis"] for r in sub])
            lat = utterance_latencies(sub)
            per_type = {name: wer_stats([r["reference"] for r in sub if r["is_tts"] == t],
                                        [r["hypothesis"] for r in sub if r["is_tts"] == t])
                        for name, t in (("human", 0), ("tts", 1))}
            summary["asr"][f"{asr}|{cond}"] = {"model": sub[0]["asr_model"], **w,
                                               "by_speech": per_type, "latency": lat}
            lines.append(
                f"| {sub[0]['asr_model']} | {cond} | {w['wer']:.1%} | {w['cer']:.1%} | "
                f"{w['sub']:.1%} / {w['del']:.1%} / {w['ins']:.1%} | "
                f"{fmt(lat['first_partial'])} s | {fmt(lat['interim_gap'])} s | "
                f"{lat['endpointed_rate'] or 0:.0%} | "
                f"{fmt(lat['endpoint'])} s | {fmt(lat['stage1'])} / {fmt(lat['stage1'], 'p90')} s | "
                f"{fmt(lat['after_close'])} s | {lat['rtf']:.2f} |")
    ref_rows = [r for r in rows if r["condition"] == args.conditions[0] and r["asr"] == args.asr[0]]
    if any(r["dataset_whisper"] for r in ref_rows):
        w = wer_stats([r["reference"] for r in ref_rows], [r["dataset_whisper"] for r in ref_rows])
        summary["dataset_whisper_text"] = w
        lines += ["", f"Sanity check: the dataset's own `whisper_text` column scores "
                      f"{w['wer']:.1%} WER on the same clips (offline, clean audio)."]

    # ---- System table --------------------------------------------------------------
    if args.stage2:
        lines += ["", "## Systems: Stage 1 + Stage 2", "",
                  "| System | Condition | WER | LaTeX CER | Stage 2 p50 | End of speech to LaTeX "
                  "p50 / p90 | Close to LaTeX p50 | Model used / fallback / no maths |",
                  "|---|---|---|---|---|---|---|---|"]
        for asr in args.asr:
            for backend in args.stage2:
                for cond in args.conditions:
                    sub = [r for r in rows if r["asr"] == asr and r["condition"] == cond]
                    recs = [s2.get((backend, asr, cond, r["idx"])) for r in sub]
                    if not sub or None in recs:
                        continue
                    s2_times, e2e, after_close, engines = [], [], [], []
                    for r, rec in zip(sub, recs):
                        kept = [u for u in r["utterances"]
                                if not u["discarded"] and u["final"].strip()]
                        for u, t, e in zip(kept, rec["times"], rec["engines"]):
                            s2_times.append(t)
                            engines.append(e)
                            after_close.append(u["final_ready"] - u["end_decided"] + t)
                            if u["endpointed"]:
                                e2e.append(u["final_ready"] - u["speech_end"] + t)
                    w = summary["asr"][f"{asr}|{cond}"]["wer"]
                    cer = latex_cer([r["latex_reference"] for r in sub], [x["latex"] for x in recs])
                    n = len(engines) or 1
                    share = {k: engines.count(k) / n for k in ("model", "rules", "none")}
                    name = f"{asr} + {backend}"
                    summary["systems"][f"{name}|{cond}"] = {
                        "wer": w, "latex_cer": cer, "stage2": dist(s2_times), "e2e": dist(e2e),
                        "after_close": dist(after_close), "engine_share": share}
                    lines.append(
                        f"| {name} | {cond} | {w:.1%} | {cer:.1%} | {fmt(dist(s2_times))} s | "
                        f"{fmt(dist(e2e))} / {fmt(dist(e2e), 'p90')} s | "
                        f"{fmt(dist(after_close))} s | {share['model']:.0%} / {share['rules']:.0%} / {share['none']:.0%} |")
        lines += ["", "LaTeX CER compares with the dataset's `sentence` column after removing spaces "
                      "and `$`. It is format-sensitive (`\\sin x` vs `\\sin(x)`), so use it to compare "
                      "systems with each other, not as an absolute score."]
    lines += ["", "Latency is in seconds of a real-time stream.",
              f"- 'Final after speech' and 'End of speech to LaTeX' include the {config.END_SILENCE_MS} ms "
              "silence wait and only count utterances ended by a pause.",
              "- 'Final after close' counts every utterance from the moment it was closed (pause, "
              "Stop, or the length limit), so it stays comparable when noise prevents the VAD "
              "from detecting pauses.",
              "- 'Ended by pause' below 100% means the VAD kept hearing speech in the noise; "
              "those utterances only ended when the stream stopped."]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved {out_dir / 'summary.md'}, summary.json and per-clip JSONL files.")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asr", nargs="+", default=["faster-whisper", "nemo"],
                    choices=["faster-whisper", "nemo"])
    ap.add_argument("--conditions", nargs="+", default=["clean", "babble:10"],
                    help="clean, or <noise>:<SNR dB> with noise babble|pink|white|file")
    ap.add_argument("--stage2", nargs="*", default=[],
                    choices=["rules", "ollama", "gemini", "hf-seq2seq", "hf-causal"],
                    help="Stage 2 backends to time on the transcripts (MathLM = ollama)")
    ap.add_argument("--limit", type=int, default=200, help="clips to sample, 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speech", choices=["all", "human", "tts"], default="all")
    ap.add_argument("--split", default="sentences_test")
    ap.add_argument("--data-dir", default="eval/data", help="dataset folder (download target)")
    ap.add_argument("--noise-dir", help="folder of .wav noise files for file:<snr>")
    ap.add_argument("--whisper-model", help="override WHISPER_MODEL, e.g. small.en")
    ap.add_argument("--nemo-model", help="override NEMO_MODEL, e.g. nvidia/parakeet-tdt-0.6b-v2")
    ap.add_argument("--gemini-rpm", type=float, default=0,
                    help="max Gemini requests per minute (free tier limits)")
    ap.add_argument("--wallclock", action="store_true", help="really wait in real time")
    ap.add_argument("--resume", action="store_true", help="keep finished clips from --out")
    ap.add_argument("--out", default="eval/results")
    args = ap.parse_args(argv)
    for c in args.conditions:
        if c != "clean" and not re.fullmatch(r"(babble|pink|white|file):-?\d+(\.\d+)?", c):
            ap.error(f"bad condition {c!r}")
    run(args)


if __name__ == "__main__":
    main()
