"""Stage 2: plain sentence -> sentence with inline $LaTeX$, using a local model.

    sentence --> gate --(no maths)--------------------------> unchanged
                   |
                   +--> local model --> validate --(ok)-----> model output
                                            |
                                            +--(rejected)---> rule-based parser

============================  SWAPPING THE MODEL  ============================
Set MATH_BACKEND (see config.py); nothing else has to change.

  MATH_BACKEND=gemini      -> GeminiBackend      Google Gemini API (default, for deployment)
  MATH_BACKEND=ollama      -> OllamaBackend      Qwen2.5-Math through Ollama
  MATH_BACKEND=hf-causal   -> HFCausalBackend    Qwen2.5-Math through transformers
  MATH_BACKEND=hf-seq2seq  -> HFSeq2SeqBackend   MathBridge / MathSpeech T5
  MATH_BACKEND=rules       -> no model

To add your own, subclass MathBackend and register it in BACKENDS.
==============================================================================
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from . import config
from .spoken_math import (FRACTIONS, ONES, ORDINALS, TENS, Span, convert, find_spans,
                          may_contain_math, splice)

log = logging.getLogger("stl.math")

SYSTEM_PROMPT = """You are a transcription formatter, not a problem solver. You receive one sentence \
from a speech recognizer. Return the same sentence with every spoken mathematical expression \
rewritten as inline LaTeX between single dollar signs.

Rules:
- Keep all other words exactly as they are. Never add explanations, steps or answers.
- Never solve, simplify, evaluate or complete anything.
- If the sentence has no mathematics, return it unchanged.
- Fix recognizer mistakes inside expressions: "sign x" is \\sin(x), "pie" is \\pi, \
"theater" is \\theta, "a sub n" is a_n.
- Output only the sentence."""

FEW_SHOT = [
    ("The integral of sign x dx", r"The integral of $\sin(x) \, dx$"),
    ("What is two plus two?", r"What is $2 + 2$?"),
    ("Okay, let's move on to the next chapter.", "Okay, let's move on to the next chapter."),
    ("So the area is pie r squared, as we saw before.",
     r"So the area is $\pi r^2$, as we saw before."),
    ("Solve x squared minus four equals zero for x.", r"Solve $x^2 - 4 = 0$ for $x$."),
    ("The sequence a sub n converges if the limit as n approaches infinity of a sub n exists.",
     r"The sequence $a_n$ converges if $\lim_{n \to \infty} a_n$ exists."),
    ("Here cosine of theater equals x over r.", r"Here $\cos(\theta) = \frac{x}{r}$."),
]


def chat_messages(sentence: str) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for said, written in FEW_SHOT:
        msgs += [{"role": "user", "content": said}, {"role": "assistant", "content": written}]
    return msgs + [{"role": "user", "content": sentence}]


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class RejectedOutput(Exception):
    """The model answered, but nothing it produced was usable."""


class MathBackend:
    name = "base"

    def load(self) -> None:
        """Load weights or check the server. Raise with a helpful message on failure."""

    def generate(self, sentence: str) -> str:
        """Return the whole sentence with inline LaTeX."""
        raise NotImplementedError


class GeminiBackend(MathBackend):
    """Google Gemini over its REST API. Only the finalized text sentence is sent,
    never audio. The API key stays on the server and is never sent to the browser."""

    def __init__(self):
        self.name = f"gemini {config.GEMINI_MODEL}"

    def load(self) -> None:
        import httpx

        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Put it in the .env file.")
        self.client = httpx.Client(
            base_url=config.GEMINI_API_BASE, timeout=config.MATH_TIMEOUT_S,
            headers={"x-goog-api-key": config.GEMINI_API_KEY})
        # Checks the key and the model name without spending tokens.
        try:
            r = self.client.get(f"/models/{config.GEMINI_MODEL}")
        except httpx.HTTPError as e:
            raise RuntimeError(f"Cannot reach the Gemini API: {type(e).__name__}") from e
        if r.status_code in (400, 401, 403):
            raise RuntimeError("Gemini rejected the API key. Check GEMINI_API_KEY.")
        if r.status_code == 404:
            raise RuntimeError(f"Unknown Gemini model {config.GEMINI_MODEL!r}. Check GEMINI_MODEL.")
        r.raise_for_status()

    def generate(self, sentence: str) -> str:
        contents = []
        for said, written in FEW_SHOT:
            contents += [{"role": "user", "parts": [{"text": said}]},
                         {"role": "model", "parts": [{"text": written}]}]
        contents.append({"role": "user", "parts": [{"text": sentence}]})
        # Gemini 3 ignores temperature (it is deprecated), so determinism comes
        # from the strict system instruction plus the output checks below.
        generation = {"maxOutputTokens": max(config.MATH_MAX_NEW_TOKENS, 512)}
        if config.GEMINI_THINKING:
            generation["thinkingConfig"] = {"thinkingLevel": config.GEMINI_THINKING}
        r = self.client.post(f"/models/{config.GEMINI_MODEL}:generateContent", json={
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": contents,
            "generationConfig": generation,
        })
        if r.status_code == 429:
            raise RuntimeError("Gemini rate limit reached")
        r.raise_for_status()
        candidates = r.json().get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no answer (blocked or empty)")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


class OllamaBackend(MathBackend):
    """Option A: local quantized instruction model behind Ollama's HTTP API."""

    def __init__(self):
        self.name = f"ollama {config.OLLAMA_MODEL}"

    def load(self) -> None:
        import httpx

        config.check_local_ollama(config.OLLAMA_URL, config.OLLAMA_MODEL)
        # trust_env=False: ignore HTTP(S)_PROXY so a transcript cannot leave the machine.
        self.client = httpx.Client(base_url=config.OLLAMA_URL, timeout=config.MATH_TIMEOUT_S,
                                   trust_env=False)
        try:
            r = self.client.post("/api/show", json={"model": config.OLLAMA_MODEL})
        except httpx.HTTPError as e:
            raise RuntimeError(f"Ollama is not running at {config.OLLAMA_URL}. "
                               "Start it with: ollama serve") from e
        if r.status_code != 200:
            raise RuntimeError(f"Model missing. Run: ollama pull {config.OLLAMA_MODEL}")
        # An empty request loads the weights into memory before the first sentence.
        self.client.post("/api/chat", timeout=300, json={
            "model": config.OLLAMA_MODEL, "messages": [], "keep_alive": "30m"})

    def generate(self, sentence: str) -> str:
        r = self.client.post("/api/chat", json={
            "model": config.OLLAMA_MODEL,
            "messages": chat_messages(sentence),
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": 2048, "stop": ["\n\n"],
                        "num_predict": config.MATH_MAX_NEW_TOKENS},
        })
        r.raise_for_status()
        return r.json()["message"]["content"]


class HFCausalBackend(MathBackend):
    """Option B: the same instruction model in-process through transformers."""

    def __init__(self):
        self.name = f"transformers {config.HF_CAUSAL_MODEL}"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(config.HF_CAUSAL_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(config.HF_CAUSAL_MODEL, dtype="auto")
        self.model.to(self.device).eval()

    def generate(self, sentence: str) -> str:
        prompt = self.tok.apply_chat_template(chat_messages(sentence), tokenize=False,
                                              add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=False,
                                      max_new_tokens=config.MATH_MAX_NEW_TOKENS)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class HFSeq2SeqBackend(MathBackend):
    """Option C: fine-tuned MathBridge / MathSpeech T5 checkpoint.

    These checkpoints map a spoken FORMULA to LaTeX and do not handle prose, so
    each formula span is translated separately and spliced back into the
    untouched sentence. To use another checkpoint, for example
    aaai25withanonymous/MathBridge_T5_large, set HF_SEQ2SEQ_MODEL, plus
    HF_SEQ2SEQ_PREFIX if it was trained with a task prefix.
    """

    def __init__(self):
        self.name = f"seq2seq {config.HF_SEQ2SEQ_MODEL}"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(config.HF_SEQ2SEQ_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(config.HF_SEQ2SEQ_MODEL)
        self.model.to(self.device).eval()

    def translate(self, formula: str) -> str:
        inputs = self.tok(config.HF_SEQ2SEQ_PREFIX + formula, return_tensors="pt",
                          truncation=True, max_length=512).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, num_beams=4,
                                      max_new_tokens=config.MATH_MAX_NEW_TOKENS)
        tex = self.tok.decode(out[0], skip_special_tokens=True).strip()
        return re.sub(r"^(\$+|\\\(|\\\[)|(\$+|\\\)|\\\])$", "", tex).strip()

    def generate(self, sentence: str) -> str:
        done: list[tuple[Span, str]] = []
        problems = []
        for span in find_spans(sentence):
            said = sentence[span.start:span.end]
            tex = self.translate(said)
            problem = check(said, f"${tex}$")
            if problem:
                log.info("T5 span rejected (%s): %r -> %r", problem, said, tex)
                problems.append(problem)
                tex = span.tex
            done.append((span, tex))
        if problems and len(problems) == len(done):
            raise RejectedOutput(problems[0])
        return splice(sentence, done)


BACKENDS = {"gemini": GeminiBackend, "ollama": OllamaBackend, "hf-causal": HFCausalBackend, "hf-seq2seq": HFSeq2SeqBackend}


# --------------------------------------------------------------------------
# Output clean-up and validation
# --------------------------------------------------------------------------
MATH_RE = re.compile(r"(?<!\\)\$(.+?)(?<!\\)\$", re.S)
# Spoken maths still sitting in the prose means the model left work undone.
LEFTOVER_RE = re.compile(r"\b(?:squared|cubed|plus|equals|sine|cosine|theta|sub [a-z0-9])\b", re.I)


NUMBER_WORDS = {**FRACTIONS, **ORDINALS, **TENS, **ONES, "squared": 2, "square": 2,
                "cubed": 3, "cube": 3}


def clean(out: str) -> str:
    """Normalise delimiters and strip the wrappers small models like to add."""
    out = re.sub(r"^```\w*\n?|```$", "", out.strip()).strip()
    out = re.sub(r"^(?:output|answer|result|latex|sentence)\s*:\s*", "", out, flags=re.I)
    out = re.sub(r"\\[(\[]\s*(.+?)\s*\\[)\]]", r"$\1$", out, flags=re.S)
    out = re.sub(r"\$\$\s*(.+?)\s*\$\$", r"$\1$", out, flags=re.S)
    out = re.sub(r"(?<!\\)\$\s*([^$]+?)\s*(?<!\\)\$", r"$\1$", out)
    if len(out) > 1 and out[0] == out[-1] == '"':
        out = out[1:-1]
    return out.strip()


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower().replace("’", "'"))


def _symbols(tex: str) -> tuple[set[str], set[str]]:
    """(numbers, variable letters) used in LaTeX source."""
    body = re.sub(r"\\(?:text|mathrm|operatorname)\{[^}]*\}", " ", tex)
    body = re.sub(r"\\[A-Za-z]+", " ", body)
    return set(re.findall(r"\d+(?:\.\d+)?", body)), set(re.findall(r"[a-z]", body.lower()))


def check(raw: str, out: str) -> str | None:
    """Return the reason to reject a model output, or None when it is faithful.

    The reference is the rule parser's reading of the same sentence. It only
    supplies which numbers and letters were spoken, so the model stays free to
    structure the formula better than the parser did.
    """
    if not out or "\n" in out:
        return "empty or multi-line output"
    prose = MATH_RE.sub(" ", out)
    if re.search(r"(?<!\\)\$", prose):
        return "unbalanced $"
    formulas = [m.group(1) for m in MATH_RE.finditer(out)]
    for f in formulas:
        depth = 0
        for ch in re.sub(r"\\[{}]", "", f):
            depth += (ch == "{") - (ch == "}")
            if depth < 0:
                break
        if depth:
            return "unbalanced braces"
        if re.search(r"\\(?:href|url|include|input|html\w*|def|newcommand|boxed)\b", f):
            return "command not allowed"

    # 1. Prose must be the speaker's own words, in order.
    raw_words, i = _words(raw), 0
    for w in _words(prose):
        try:
            i = raw_words.index(w, i) + 1
        except ValueError:
            return f"prose changed at {w!r}"

    # 2. Nothing that was not spoken (this is what catches "= 4" answers).
    spans = find_spans(raw)
    said_nums, said_vars = _symbols(" ".join(s.tex for s in spans))
    said_nums |= set(re.findall(r"\d+(?:\.\d+)?", raw))
    allowed_nums = said_nums | {str(NUMBER_WORDS[w]) for w in _words(raw) if w in NUMBER_WORDS}
    letters = {w for w in re.findall(r"[a-z]+", raw.lower()) if len(w) <= 3}
    out_nums, out_vars = _symbols(" ".join(formulas))
    if extra := out_nums - allowed_nums:
        return f"number not spoken: {sorted(extra)}"
    if extra := out_vars - said_vars - set("".join(letters)):
        return f"symbol not spoken: {sorted(extra)}"
    if spans:
        spoken_eq = " ".join(s.tex for s in spans).count("=") \
            + len(re.findall(r"\b(?:is|be|gives|equal|equals)\b", raw, re.I))
        if sum(f.count("=") for f in formulas) > spoken_eq:
            return "added an equation"

        # 3. Nothing lost.
        seen = " ".join(formulas) + " " + prose
        heard = set(re.findall(r"\d+(?:\.\d+)?", seen)) | out_nums
        if missing := {n for n in said_nums if n not in heard}:
            return f"number dropped: {sorted(missing)}"
        prose_vars = {w for w in _words(prose) if len(w) == 1}
        if missing := said_vars - out_vars - prose_vars:
            return f"symbol dropped: {sorted(missing)}"
        if any(s.strong for s in spans) and not formulas:
            return "formula left as text"
        if m := LEFTOVER_RE.search(prose):
            return f"maths left as text: {m.group()!r}"

    # 4. Ordinary words must survive: compare with the parser's prose.
    keep, pos = [], 0
    for s in spans:
        keep += _words(raw[pos:s.start])
        pos = s.end
    keep = [w for w in keep + _words(raw[pos:]) if len(w) > 3 and w not in
            {"limit", "integral", "summation", "equal", "than", "less", "greater", "from"}]
    present = set(_words(out))
    lost = [w for w in keep if w not in present]
    if len(lost) > 0.15 * len(keep):
        return f"words dropped: {lost[:4]}"
    return None


@dataclass
class MathResult:
    latex_sentence: str
    has_math: bool
    engine: str             # "none" | "model" | "rules"
    note: str = ""


class MathConverter:
    """Gate + model + validation + fallback. Runs in the Stage 2 thread."""

    def __init__(self, backend: MathBackend | None = None):
        self.backend = backend
        self.ready = False
        self.error = ""
        if backend is None and config.MATH_BACKEND != "rules":
            if config.MATH_BACKEND not in BACKENDS:
                raise ValueError(f"MATH_BACKEND must be one of {[*BACKENDS, 'rules']}")
            self.backend = BACKENDS[config.MATH_BACKEND]()

    @property
    def name(self) -> str:
        return self.backend.name if self.backend and self.ready else "rule-based parser"

    def load(self) -> None:
        if not self.backend:
            return
        try:
            self.backend.load()
            self.ready = True
        except Exception as e:                      # keep serving with the parser
            self.error = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
            log.warning("Stage 2 model unavailable, using the rule-based parser: %s", self.error)

    def convert(self, sentence: str) -> MathResult:
        if not may_contain_math(sentence):
            return MathResult(sentence, False, "none")
        note = self.error
        if self.ready:
            try:
                raw_out = self.backend.generate(sentence)
                out = clean(raw_out)
                problem = check(sentence, out)
                if problem is None:
                    has = bool(MATH_RE.search(out))
                    return MathResult(out if has else sentence, has, "model")
                note = f"model output rejected: {problem}"
                log.info("%s | %r -> %r", note, sentence, raw_out)
            except RejectedOutput as e:
                note = f"model output rejected: {e}"
            except Exception as e:
                note = f"model error: {e}" if isinstance(e, RuntimeError) \
                    else f"model error: {type(e).__name__}"
                log.exception("Stage 2 model failed")
        out = convert(sentence)
        has = bool(find_spans(sentence))
        return MathResult(out if has else sentence, has, "rules" if has else "none", note)
