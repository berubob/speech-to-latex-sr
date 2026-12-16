# Speech to LaTeX

Speak maths, get notes with typeset formulas. Everything runs on your own machine.

```
mic -> AudioWorklet (16 kHz PCM16) -> WebSocket -> Silero VAD
                                                    |
              while speaking, every ~400 ms         |   after 1.2 s of silence
              faster-whisper + LocalAgreement-2 <---+---> final beam-search decode
                         |                                        |
                  "interim" message                  maths gate -> local MathLM -> checks
                                                                  |
                                                            "final" message
```

## Layout

```
backend/
  main.py            FastAPI app, /ws/transcribe, per-connection pipeline
  vad.py             streaming Silero VAD, end-of-utterance detection
  streaming_asr.py   Stage 1: faster-whisper + LocalAgreement-2
  mathlm.py          Stage 2: model backends, output checks, fallback  <- swap models here
  spoken_math.py     finds formula spans; rule-based fallback converter
  config.py          every setting, overridable by environment variable
frontend/
  index.html         the whole UI
  vendor/katex/      KaTeX served locally, no CDN
scripts/download_models.py
tests/
requirements.txt     core            requirements-hf.txt   adds PyTorch + transformers
```

## Run it

Python 3.10 or newer, and [Ollama](https://ollama.com/download). Run everything from this folder.

**1. Install**

```bash
# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
```powershell
# Windows PowerShell
py -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Download the models** (once, needs internet)

```bash
python scripts/download_models.py
ollama pull hf.co/second-state/Qwen2.5-Math-1.5B-Instruct-GGUF:Q4_K_M
```

Silero VAD needs no download, it ships inside faster-whisper. The Qwen file is about 1 GB.
If Ollama is not already running in the background, start it with `ollama serve`.

**3. Start the server**

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**4. Open http://localhost:8000**, wait for the Ready badge, press Start, allow the microphone.
Browsers only allow microphone access on `localhost` or HTTPS.

To try Stage 2 without a microphone:

```bash
curl -s localhost:8000/api/convert -H "content-type: application/json" \
     -d '{"text":"The integral of sign x dx"}'
```

## Swapping the Stage 2 model

Set environment variables before starting the server
(PowerShell: `$env:MATH_BACKEND="hf-seq2seq"`).

| `MATH_BACKEND` | Model | Extra setup |
|---|---|---|
| `ollama` (default) | `OLLAMA_MODEL`, Qwen2.5-Math-1.5B Q4 | `ollama pull ...` |
| `hf-seq2seq` | `HF_SEQ2SEQ_MODEL`, MathSpeech T5-small | `pip install -r requirements-hf.txt`, then `python scripts/download_models.py --hf-seq2seq` |
| `hf-causal` | `HF_CAUSAL_MODEL`, Qwen2.5-Math-1.5B | same, with `--hf-causal` |
| `rules` | none, built-in parser | none |

- For MathBridge, set `HF_SEQ2SEQ_MODEL=aaai25withanonymous/MathBridge_T5_large` (about 3 GB) for both the
  download and the server.
- The T5 checkpoints translate bare formulas, not sentences with prose. The app finds each formula in the
  sentence and sends only that part. Their model pages document no input prefix. If one is needed, set
  `HF_SEQ2SEQ_PREFIX`.
- Qwen2.5-Math is trained to solve problems. If many notes say "Built-in converter", try a general
  instruction model: `ollama pull qwen2.5:3b` and `OLLAMA_MODEL=qwen2.5:3b`.

## How Stage 2 stays faithful

1. Sentences without maths skip the model and are returned unchanged.
2. Model output is rejected if it adds a number, symbol, equation or word that was not spoken, drops one,
   or has unbalanced `$` or braces. This is what blocks `2 + 2 = 4` when you only said "two plus two".
3. Rejected output is replaced by the built-in parser's version. Each note shows which one produced it, and
   "Show LaTeX" gives the reason.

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

The server binds to 127.0.0.1, runs with `HF_HUB_OFFLINE=1`, refuses a non-local `OLLAMA_URL` or an Ollama
cloud model, and rejects WebSocket connections from other websites. Audio is kept in memory only.

## Ambiguous speech

Some phrases have more than one reading: "one over n plus one" becomes 1/n + 1, and "a sub n plus one"
becomes a_n + 1. Say "all over" for a long numerator, or "open paren ... close paren" for grouping.

## Tests

```bash
pip install pytest && python -m pytest -q
```

KaTeX is MIT licensed, see `frontend/vendor/katex/LICENSE`.
