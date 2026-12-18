# Speech to LaTeX

Speak maths, get notes with typeset formulas. Speech recognition runs on your own server; the maths formatting step uses the Gemini API by default,
or a fully local model if you prefer.

```
mic -> AudioWorklet (16 kHz PCM16) -> WebSocket -> Silero VAD
                                                    |
              while speaking, every ~400 ms         |   after 1.2 s of silence
              faster-whisper + LocalAgreement-2 <---+---> final beam-search decode
                         |                                        |
                  "interim" message                  maths gate -> Gemini / local MathLM -> checks
                                                                  |
                                                            "final" message
```

## Layout

```
backend/
  main.py            FastAPI app, /ws/transcribe, per-connection pipeline
  vad.py             streaming Silero VAD, end-of-utterance detection
  streaming_asr.py   Stage 1: faster-whisper or NVIDIA FastConformer + LocalAgreement-2
  mathlm.py          Stage 2: model backends, output checks, fallback  <- swap models here
  spoken_math.py     finds formula spans; rule-based fallback converter
  config.py          every setting, overridable by environment variable
frontend/
  index.html         the whole UI
  vendor/katex/      KaTeX served locally, no CDN
eval/evaluate.py     WER + latency benchmark on Speech2Latex
eval/speech2latex_eval_colab.ipynb   Colab notebook: both ASR models on a GPU
scripts/download_models.py
tests/
requirements.txt       core
requirements-hf.txt    + PyTorch, transformers (local T5 / Qwen)
requirements-nemo.txt  + NVIDIA NeMo (FastConformer)
requirements-eval.txt  + datasets, jiwer (evaluation)
```

## Run it

Python 3.10 or newer and a Gemini API key from https://aistudio.google.com/apikey. Run everything from this folder.

**1. Install**

```bash
# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
```bat
:: Windows (cmd)
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
```powershell
# Windows (PowerShell): call the venv's Python directly, no activation needed
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PowerShell often blocks `Activate.ps1` (execution policy). Then a plain `python` is the system Python,
which lacks these packages, and the server fails with `No module named 'onnxruntime'`. Use
`.\.venv\Scripts\python.exe` in place of `python` in every command below.

**2. Download Whisper** (once). Stage 1 still runs on your own machine or server.

```bash
python scripts/download_models.py
```

**3. Add your Gemini key.** Copy `.env.example` to `.env` (Windows: `copy .env.example .env`) and fill in
`GEMINI_API_KEY=...`. `.env` is in `.gitignore`. Never commit it or put the key in the frontend.

**4. Start the server**

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**5. Open http://localhost:8000**, wait for the Ready badge, press Start, allow the microphone.
If the key is missing or wrong, a yellow banner says so and the built-in converter is used instead.

To try Stage 2 without a microphone:

```bash
curl -s localhost:8000/api/convert -H "content-type: application/json" -d "{\"text\":\"The integral of sign x dx\"}"
```

## Swapping the Stage 2 model

Set these in `.env` or as environment variables.

| `MATH_BACKEND` | Model | Runs where | Extra setup |
|---|---|---|---|
| `gemini` (default) | `GEMINI_MODEL`, default `gemini-3.5-flash-lite` | Google's servers | `GEMINI_API_KEY` |
| `ollama` | `OLLAMA_MODEL`, Qwen2.5-Math-1.5B Q4 | your machine | install Ollama, `ollama pull hf.co/second-state/Qwen2.5-Math-1.5B-Instruct-GGUF:Q4_K_M` |
| `hf-seq2seq` | `HF_SEQ2SEQ_MODEL`, MathSpeech T5-small | your machine | `pip install -r requirements-hf.txt`, then `python scripts/download_models.py --hf-seq2seq` |
| `hf-causal` | `HF_CAUSAL_MODEL`, Qwen2.5-Math-1.5B | your machine | same, with `--hf-causal` |
| `rules` | none, built-in parser | your machine | none |

- Gemini: for a stronger model use `GEMINI_MODEL=gemini-3.8-flash` together with `GEMINI_THINKING=low`,
  because that model rejects the `minimal` thinking level. Gemini 3 ignores `temperature`, so none is sent.
- For MathBridge, set `HF_SEQ2SEQ_MODEL=aaai25withanonymous/MathBridge_T5_large` (about 3 GB).
- The T5 checkpoints translate bare formulas, not sentences with prose. The app finds each formula in the
  sentence and sends only that part. Their model pages document no input prefix. If one is needed, set
  `HF_SEQ2SEQ_PREFIX`.

## Swapping the Stage 1 model

`ASR_BACKEND=faster-whisper` (default) or `ASR_BACKEND=nemo` for an NVIDIA FastConformer
(`NEMO_MODEL`, default `nvidia/stt_en_fastconformer_transducer_large`; `nvidia/parakeet-tdt-0.6b-v2`
also works). Both run through the same VAD and LocalAgreement streaming policy.
NeMo needs `pip install -r requirements-nemo.txt` and runs on Linux, WSL2 or Google Colab,
not on native Windows. The model downloads on first use.

## How Stage 2 stays faithful

1. Sentences without maths skip the model (and the API call) and are returned unchanged.
2. Model output is rejected if it adds a number, symbol, equation or word that was not spoken, drops one,
   or has unbalanced `$` or braces. This is what blocks `2 + 2 = 4` when you only said "two plus two".
3. Rejected output, an API error or a rate limit (HTTP 429) falls back to the built-in parser. Each note
   shows which one produced it, and "Show LaTeX" gives the reason.

## Evaluation: WER and latency

`eval/evaluate.py` benchmarks Stage 1 (and optionally Stage 2) on the
[Speech2Latex](https://huggingface.co/datasets/marsianin500/Speech2Latex) `sentences_test` split.

- **Reference.** WER is scored against the `pronunciation` column, the sentence as it was spoken.
  Both sides are normalised: symbols such as `=`, `²` and `π` become words, then Whisper's
  English normaliser handles case, punctuation and number formats.
- **Real-time simulation.** Each clip is streamed exactly like the browser does it: 16-bit PCM in
  100 ms chunks at real-time speed. The server logic is replayed with the same settings: Silero VAD on
  512-sample frames, 300 ms pre-roll, interim decodes every 400 ms, end of utterance after 1200 ms of
  silence, then the final beam-search pass. The clock is virtual: decode time is measured and moves
  the clock forward, idle waiting is skipped. `--wallclock` really waits instead.
- **Conditions.** `clean`, or `<noise>:<SNR dB>`:
  - `babble`: six other test-set speakers talking at once.
  - `pink` or `white`: generated noise.
  - `file`: your own recordings, given with `--noise-dir`.

  Noise also fills the silences, the way real background noise does.
- **Latency.** First partial, the gap between interim updates, endpoint delay, final transcript after
  end of speech, Stage 2 time, end of speech to LaTeX, and the real-time factor.

```bash
pip install -r requirements-eval.txt                 # + requirements-nemo.txt for FastConformer

# Stage 1 only: both ASR models, clean vs babble noise at 10 dB SNR, 200 random clips
python -m eval.evaluate --asr faster-whisper nemo --conditions clean babble:10 --limit 200

# The four systems: add Stage 2 (local MathLM = ollama, Gemini needs GEMINI_API_KEY)
python -m eval.evaluate --asr faster-whisper nemo --conditions clean babble:10 \
       --stage2 ollama gemini --gemini-rpm 15 --resume
```

The first run downloads only the test split, about 2.2 GB, into `eval/data/`. Results go to
`eval/results/summary.md` (tables), `summary.json`, and one JSON line per clip.
With `--resume`, finished clips are kept, so you can stop and continue, or add Stage 2 later
without re-running Stage 1.

- Start with `--limit 20`: the script prints the remaining time after 10 clips.
- On Windows, run the FastConformer part in WSL2 or Colab and merge the runs by pointing
  `--out` at the same folder with `--resume`.
- Run both ASR models on the same hardware, or the latency comparison is meaningless.
- The browser's noise suppression is not simulated, so noisy WER here is a worst case.

## Tuning

| Variable | Default | Use |
|---|---|---|
| `WHISPER_MODEL` | `base.en` | `tiny.en` for slow CPUs, `small.en` or `turbo` with a GPU. Re-run the download script after changing it. |
| `INTERIM_INTERVAL_MS` | `400` | Target gap between interim updates |
| `END_SILENCE_MS` | `1200` | Pause that ends an utterance |
| `VAD_THRESHOLD` | `0.5` | Raise it in noisy rooms |
| `FINAL_BEAM_SIZE` | `5` | `1` gives faster, less accurate finals |

Interim updates arrive every 400 ms only if one Whisper decode takes less than that. On a slower machine
they arrive as fast as decoding allows, and no audio is lost. An NVIDIA GPU is used automatically when
CTranslate2 can find the CUDA 12 and cuDNN 9 libraries.

For languages other than English, use a multilingual model (`WHISPER_MODEL=base`) and set
`WHISPER_LANGUAGE`. The maths parser and prompts are English only.

## Privacy

Audio never leaves the server: VAD and Whisper run there, and audio is kept in memory only.
With `MATH_BACKEND=gemini`, the text of each sentence that contains maths is sent to Google.
On the free tier Google may use that text to improve its products. Use `ollama`, `hf-*` or `rules` for a
fully local setup. The Ollama backend refuses a non-local `OLLAMA_URL` or an Ollama cloud model, and
WebSocket connections from other websites are rejected.

## Deploying

- Whisper runs on the server's CPU. `base.en` needs roughly 1 GB of RAM and a few CPU cores to keep up with
  one speaker; use `tiny.en` on a small instance.
- Browsers only allow the microphone over HTTPS (or on localhost), so put the app behind HTTPS. The
  WebSocket then uses `wss://` automatically.
- Listen on all interfaces and the platform's port:
  `python -m uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- Set `GEMINI_API_KEY` in the platform's secret settings instead of uploading `.env`.
- Run `python scripts/download_models.py` at build time so Whisper is in the image.
- One Whisper thread is shared by all visitors, so several people speaking at once will slow each other down.

## Ambiguous speech

Some phrases have more than one reading: "one over n plus one" becomes 1/n + 1, and "a sub n plus one"
becomes a_n + 1. Say "all over" for a long numerator, or "open paren ... close paren" for grouping.

## Tests

```bash
pip install pytest && python -m pytest -q
```

KaTeX is MIT licensed, see `frontend/vendor/katex/LICENSE`.
