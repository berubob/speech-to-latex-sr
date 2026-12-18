"""Stage 2: plain sentence -> sentence with inline $LaTeX$.

    sentence --> gate --(no maths)----------------------------> unchanged
                   |
                   +--> Gemini --> check() --(faithful)--------> Gemini's output
                                       |
                                       +--(rejected / error)---> rule-based parser
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import httpx

from . import config
from .spoken_math import FRACTIONS, ONES, ORDINALS, TENS, convert, find_spans, may_contain_math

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


class Gemini:
    """Google Gemini over its REST API. Only the finished text sentence is sent,
    never audio. The API key stays on the server."""

    name = f"Gemini {config.GEMINI_MODEL}"

    def load(self) -> None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Put it in the .env file.")
        self.client = httpx.Client(
            base_url=config.GEMINI_API_BASE, timeout=config.GEMINI_TIMEOUT_S,
            headers={"x-goog-api-key": config.GEMINI_API_KEY})
        # Checks the key and the model name without spending tokens.
        try:
            r = self.client.get(f"/models/{config.GEMINI_MODEL}")
        except httpx.HTTPError as e:
            raise RuntimeError(f"Cannot reach the Gemini API: {type(e).__name__}") from e
        if r.status_code in (400, 401, 403):
            raise RuntimeError("Gemini rejected the API key. Check GEMINI_API_KEY.")
        r.raise_for_status()

    def generate(self, sentence: str) -> str:
        contents = []
        for said, written in FEW_SHOT:
            contents += [{"role": "user", "parts": [{"text": said}]},
                         {"role": "model", "parts": [{"text": written}]}]
        contents.append({"role": "user", "parts": [{"text": sentence}]})
        # Gemini 3 ignores temperature, so faithfulness comes from the strict
        # system instruction plus check() below.
        r = self.client.post(f"/models/{config.GEMINI_MODEL}:generateContent", json={
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": contents,
            "generationConfig": {"maxOutputTokens": config.GEMINI_MAX_TOKENS,
                                 "thinkingConfig": {"thinkingLevel": config.GEMINI_THINKING}},
        })
        if r.status_code == 429:
            raise RuntimeError("Gemini rate limit reached")
        r.raise_for_status()
        candidates = r.json().get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no answer (blocked or empty)")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


# --------------------------------------------------------------------------
# Output clean-up and validation
# --------------------------------------------------------------------------
MATH_RE = re.compile(r"(?<!\\)\$(.+?)(?<!\\)\$", re.S)
# Spoken maths still sitting in the prose means the model left work undone.
LEFTOVER_RE = re.compile(r"\b(?:squared|cubed|plus|equals|sine|cosine|theta|sub [a-z0-9])\b", re.I)
NUMBER_WORDS = {**FRACTIONS, **ORDINALS, **TENS, **ONES, "squared": 2, "square": 2,
                "cubed": 3, "cube": 3}


def clean(out: str) -> str:
    """Normalise delimiters and strip wrappers such as code fences."""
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
    """Gate + Gemini + validation + fallback. Runs in the Stage 2 thread."""

    def __init__(self, model=None):
        self.model = model or Gemini()
        self.ready = False
        self.error = ""

    @property
    def name(self) -> str:
        return self.model.name if self.ready else "rule-based parser"

    def load(self) -> None:
        try:
            self.model.load()
            self.ready = True
        except Exception as e:                      # keep serving with the parser
            self.error = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
            log.warning("Gemini unavailable, using the rule-based parser: %s", self.error)

    def convert(self, sentence: str) -> MathResult:
        if not may_contain_math(sentence):
            return MathResult(sentence, False, "none")
        note = self.error
        if self.ready:
            try:
                raw_out = self.model.generate(sentence)
                out = clean(raw_out)
                problem = check(sentence, out)
                if problem is None:
                    has = bool(MATH_RE.search(out))
                    return MathResult(out if has else sentence, has, "model")
                note = f"model output rejected: {problem}"
                log.info("%s | %r -> %r", note, sentence, raw_out)
            except Exception as e:
                note = f"model error: {e}" if isinstance(e, RuntimeError) \
                    else f"model error: {type(e).__name__}"
                log.exception("Gemini failed")
        out = convert(sentence)
        has = bool(find_spans(sentence))
        return MathResult(out if has else sentence, has, "rules" if has else "none", note)
