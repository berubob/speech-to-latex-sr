# Speech to LaTeX

Speak maths, get notes with typeset formulas. Speech recognition runs on your own machine; the maths
formatting step uses the Gemini API, with a built-in parser as fallback.

```
mic -> AudioWorklet (16 kHz PCM16) -> WebSocket -> Silero VAD
                                                    |
              while speaking, every ~400 ms         |   after 1.2 s of silence
         NeMo FastConformer + LocalAgreement-2 <----+----> final decode
                         |                                        |
                  "interim" message                  maths gate -> Gemini -> check()
                                                                  |   (rejected: rule parser)
                                                            "final" message
```

| Stage | Model |
|---|---|
| Voice activity detection | Silero VAD v6 (ONNX, in `backend/assets/`) |
| Stage 1: speech to text | NVIDIA `stt_en_fastconformer_transducer_large` through NeMo |
| Stage 2: text to LaTeX | Google `gemini-3.5-flash-lite`, fallback: rule-based parser |

## Layout

```
backend/
  main.py            FastAPI app, /ws/transcribe, per-connection pipeline
  vad.py             streaming Silero VAD, end-of-utterance detection
  streaming_asr.py   Stage 1: NeMo FastConformer + LocalAgreement-2
  mathlm.py          Stage 2: Gemini, output checks, fallback
  spoken_math.py     maths gate and rule-based fallback converter
  config.py          all settings (fixed); only GEMINI_API_KEY comes from .env
  assets/            Silero VAD weights
frontend/
  index.html         the whole UI
  vendor/katex/      KaTeX served locally, no CDN
eval/evaluate.py     WER + latency benchmark on Speech2Latex
eval/speech2latex_eval_colab.ipynb   the same benchmark on a Colab GPU
scripts/download_models.py           downloads the FastConformer once
tests/
requirements.txt       the app
requirements-eval.txt  + pytest, datasets, jiwer (tests and evaluation)
```

## Run it

Python 3.12 and a Gemini API key from https://aistudio.google.com/apikey. Run everything from this folder.

**1. Install** (several GB, because NeMo needs PyTorch)

```powershell
# Windows (PowerShell): call the venv's Python directly, no activation needed
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
```bash
# macOS / Linux
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

PowerShell often blocks `Activate.ps1` (execution policy). Then a plain `python` is the system Python,
which lacks these packages, and the server fails with `No module named ...`. Use
`.\.venv\Scripts\python.exe` in place of `python` in every command below.

**2. Download the speech model** (once, about 440 MB, saved to `models/`)

```powershell
.\.venv\Scripts\python.exe scripts\download_models.py
```

**3. Add your Gemini key.** Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY=...`.
`.env` is in `.gitignore`. Never commit it or put the key in the frontend.

**4. Start the server**

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**5. Open http://localhost:8000**, wait for the Ready badge (the speech model takes about 20 s to load),
press Start and allow the microphone. If the key is missing or wrong, a yellow banner says so and the
built-in parser is used instead.

To try Stage 2 without a microphone:

```bash
curl -s localhost:8000/api/convert -H "content-type: application/json" -d "{\"text\":\"The integral of sign x dx\"}"
```

## How Stage 2 stays faithful

1. Sentences without maths skip Gemini (and the API call) and are returned unchanged.
2. Gemini's output is rejected if it adds a number, symbol, equation or word that was not spoken, drops
   one, or has unbalanced `$` or braces. This is what blocks `2 + 2 = 4` when you only said "two plus two".
3. Rejected output, an API error or a rate limit (HTTP 429) falls back to the built-in parser. Each note
   shows which one produced it, and "Show LaTeX" gives the reason.

## Evaluation: WER and latency

`eval/evaluate.py` benchmarks Stage 1 (and optionally Stage 2) on the
[Speech2Latex](https://huggingface.co/datasets/marsianin500/Speech2Latex) `sentences_test` split.

- **Reference.** WER is scored against the `pronunciation` column, the sentence as it was spoken.
  Both sides are normalised: symbols such as `=`, `²` and `π` become words, then an English text
  normaliser handles case, punctuation and number formats.
- **Real-time simulation.** Each clip is streamed exactly like the browser does it: 16-bit PCM in
  100 ms chunks at real-time speed, through the same VAD, interim decodes and end-of-utterance logic as
  the server. The clock is virtual: decode time moves it forward, idle waiting is skipped.
  `--wallclock` really waits instead.
- **Conditions.** `clean`, or `<noise>:<SNR dB>` with noise `babble` (six other test-set speakers),
  `pink`, `white`, or `file` (your own recordings, given with `--noise-dir`).
- **Latency.** First partial, the gap between interim updates, endpoint delay, final transcript after
  end of speech, Stage 2 time, end of speech to LaTeX, and the real-time factor.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt

# Stage 1, clean vs babble noise at 10 dB SNR, 200 random clips
.\.venv\Scripts\python.exe -m eval.evaluate --conditions clean babble:10 --limit 200

# Add Stage 2 (Gemini) to the same run
.\.venv\Scripts\python.exe -m eval.evaluate --conditions clean babble:10 --stage2 gemini --gemini-rpm 15 --resume
```

The first run downloads only the test split, about 2.2 GB, into `eval/data/`. Results go to
`eval/results/summary.md` (tables), `summary.json`, and one JSON line per clip. With `--resume`,
finished clips are kept, so you can stop and continue. Start with `--limit 20`: the script prints the
remaining time after 10 clips.

The comparison with Whisper `base.en` reported in the presentation was made with the version of this
script in git commit `a77b64c`.

## Privacy

Audio never leaves your machine: the VAD and the speech model run locally, and audio is kept in memory
only. The text of each sentence that contains maths is sent to Google's Gemini API. On the free tier
Google may use that text to improve its products. WebSocket connections from other websites are rejected.

## Ambiguous speech

Some phrases have more than one reading: "one over n plus one" becomes 1/n + 1, and "a sub n plus one"
becomes a_n + 1. Say "all over" for a long numerator, or "open paren ... close paren" for grouping.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe -m pytest -q
```

KaTeX and Silero VAD are MIT licensed, see `frontend/vendor/katex/LICENSE` and
https://github.com/snakers4/silero-vad.
