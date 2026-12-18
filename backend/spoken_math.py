"""Deterministic spoken-math parser.

This is NOT the main Stage 2 converter (that is the language model in
``mathlm.py``). It does three supporting jobs, instantly and without a model:

1. Gate      - decide whether a sentence contains maths at all, so that plain
               prose is returned untouched and never reaches the model.
2. Segment   - find the exact character span of each spoken formula. The
               MathBridge / MathSpeech T5 checkpoints translate bare formulas,
               so they must be given the formula only, not the whole sentence.
3. Fallback  - give a usable LaTeX answer when the model is offline or its
               output fails validation (solved the equation, dropped text...).

It is a small recursive-descent parser over word tokens. ``find_spans`` tries
to parse an expression at every position and keeps parses that contain real
mathematical structure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------
GREEK = {
    **{g: "\\" + g for g in (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
        "pi rho sigma tau upsilon phi chi psi omega").split()},
    "lamda": r"\lambda", "epsilon": r"\epsilon",
}
GREEK_UNICODE = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta",
    "η": "eta", "θ": "theta", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi",
    "π": "pi", "ρ": "rho", "σ": "sigma", "τ": "tau", "φ": "phi", "χ": "chi", "ψ": "psi",
    "ω": "omega", "∞": "infinity", "∂": "partial",
}
CAPITAL_GREEK = {"gamma", "delta", "theta", "lambda", "xi", "pi", "sigma", "phi", "psi", "omega"}
# Also ordinary words or brand names, so they need mathematical context.
AMBIGUOUS_GREEK = {"alpha", "beta", "gamma", "delta", "lambda", "lamda", "omega", "eta",
                   "iota", "chi", "nu", "xi", "mu", "tau", "rho", "sigma", "zeta", "kappa"}

FUNCS = {
    "sine": r"\sin", "sin": r"\sin", "cosine": r"\cos", "cos": r"\cos",
    "tangent": r"\tan", "tan": r"\tan", "secant": r"\sec", "cosecant": r"\csc",
    "cotangent": r"\cot", "cot": r"\cot", "arcsine": r"\arcsin", "arcsin": r"\arcsin",
    "arccosine": r"\arccos", "arccos": r"\arccos", "arctangent": r"\arctan",
    "arctan": r"\arctan", "sinh": r"\sinh", "cosh": r"\cosh", "tanh": r"\tanh",
    "log": r"\log", "logarithm": r"\log", "ln": r"\ln",
}
# ASR homophones for function names. Only accepted when a variable follows.
FUNC_HOMOPHONES = {"sign": r"\sin", "signs": r"\sin", "sines": r"\sin", "cosign": r"\cos",
                   "cosigns": r"\cos", "cosines": r"\cos", "lawn": r"\ln"}
# ASR homophones for symbols. Only accepted next to a mathematical token.
SYMBOL_HOMOPHONES = {"pie": ("greek", "pi"), "theater": ("greek", "theta"),
                     "theatre": ("greek", "theta"), "fada": ("greek", "theta"),
                     "ex": ("var", "x"), "why": ("var", "y"), "bee": ("var", "b"),
                     "cee": ("var", "c"), "sea": ("var", "c")}
NUM_HOMOPHONES = {"to": "2", "too": "2", "for": "4", "won": "1", "ate": "8"}

ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
ORDINALS = {w: i for i, w in enumerate(
    "zeroth first second third fourth fifth sixth seventh eighth ninth tenth".split())}
FRACTIONS = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "fourth": 4, "fourths": 4,
             "quarter": 4, "quarters": 4, "fifth": 5, "fifths": 5, "sixth": 6, "sixths": 6,
             "seventh": 7, "sevenths": 7, "eighth": 8, "eighths": 8, "ninth": 9,
             "ninths": 9, "tenth": 10, "tenths": 10}

RELATIONS = [  # longest first
    ("is less than or equal to", r"\le"), ("is greater than or equal to", r"\ge"),
    ("less than or equal to", r"\le"), ("greater than or equal to", r"\ge"),
    ("is approximately equal to", r"\approx"), ("approximately equal to", r"\approx"),
    ("is not equal to", r"\neq"), ("is approximately", r"\approx"),
    ("is proportional to", r"\propto"), ("is an element of", r"\in"),
    ("does not equal", r"\neq"), ("not equal to", r"\neq"),
    ("is greater than", ">"), ("is less than", "<"), ("is equal to", "="),
    ("greater than", ">"), ("less than", "<"), ("equal to", "="), ("belongs to", r"\in"),
    ("not equals", r"\neq"), ("approaches", r"\to"), ("tends to", r"\to"), ("goes to", r"\to"),
    ("implies", r"\implies"), ("equals", "="), ("equal", "="),
    ("=", "="), ("<", "<"), (">", ">"), ("≤", r"\le"), ("≥", r"\ge"), ("≠", r"\neq"),
    ("≈", r"\approx"), ("→", r"\to"),
]
ADD_OPS = [("plus or minus", r"\pm"), ("minus or plus", r"\mp"), ("plus", "+"), ("minus", "-"),
           ("union", r"\cup"), ("intersection", r"\cap"), ("intersect", r"\cap"),
           ("+", "+"), ("-", "-"), ("−", "-"), ("±", r"\pm")]
MUL_OPS = [("multiplied by", r"\times"), ("times", r"\times"), ("cross", r"\times"),
           ("dot", r"\cdot"), ("*", r"\cdot"), ("×", r"\times"), ("·", r"\cdot")]
DIV_OPS = ["divided by", "over", "/", "÷"]
POSTFIX_HEADS = {"squared", "cubed", "prime", "factorial", "sub", "subscript", "^", "²", "³",
                 "inverse", "transpose", "hat", "bar", "!", "'", "_"}
DIFF_VARS = set("xyztruvsw") | {"theta", "phi", "tau", "omega", "mu"}

RELATIONS = [(p.split(), t) for p, t in RELATIONS]
ADD_OPS = [(p.split(), t) for p, t in ADD_OPS]
MUL_OPS = [(p.split(), t) for p, t in MUL_OPS]
DIV_PHRASES = [p.split() for p in DIV_OPS]

# Letter groups the ASR glues together ("ax squared plus bx", "mc squared").
GLUED = {"ax", "bx", "cx", "dx", "dy", "dt", "du", "dv", "xy", "xz", "yz", "ab", "ac", "bc",
         "kx", "nx", "ix", "mx", "mc", "ma", "mv", "rt", "pv", "pq", "uv", "hx", "ky", "by",
         "ij", "jk", "mn", "kt", "abc", "xyz"}

SQUARE_OPS = {"plus", "minus", "equals", "times", "over", "+", "-", "=", "/"}
SQUARE_ENDS = {"", ".", ",", "?", "!", ";", ")", "is", "and"}

TOKEN_RE = re.compile(
    r"\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|[A-Za-z]+(?:['’][A-Za-z]+)?|\S", re.UNICODE)


@dataclass
class Tok:
    text: str      # original text
    low: str       # lower-cased / normalised
    start: int
    end: int
    tight: bool    # no whitespace before this token


@dataclass
class Node:
    tex: str
    strong: bool = False    # has unmistakable mathematical structure
    var: bool = False       # contains a symbol (as opposed to only numbers)
    add: bool = False       # top level is a sum, so needs brackets in a product
    number: bool = False    # bare number
    callable: str = ""      # symbol that may take "of x"
    article: bool = False   # lone "a" or "i"


@dataclass
class Span:
    start: int
    end: int
    tex: str
    strong: bool


def tokenize(text: str) -> list[Tok]:
    raw: list[Tok] = []
    last = 0
    for m in TOKEN_RE.finditer(text):
        s = m.group()
        raw.append(Tok(s, GREEK_UNICODE.get(s, s.lower()), m.start(), m.end(),
                       m.start() == last and last > 0))
        last = m.end()
    out: list[Tok] = []
    for i, t in enumerate(raw):
        nxt = raw[i + 1].low if i + 1 < len(raw) else ""
        prv = raw[i - 1].low if i else ""
        after_num = t.tight and prv[:1].isdigit()
        # "x-squared" -> drop the hyphen
        if t.text == "-" and nxt in ("squared", "cubed", "prime", "th", "axis", "sub"):
            if nxt != "axis":
                continue
        # Some recognizers (NeMo) write "x square" for "x squared". Only after a
        # symbol and before an operator or the end, so "draw a square" stays prose.
        if t.low in ("square", "cube") and (
                (len(prv) == 1 and prv.isalpha() or prv[:1].isdigit() or prv == ")")
                and (nxt in SQUARE_OPS or prv not in ("a", "i") and nxt in SQUARE_ENDS)):
            out.append(Tok(t.text, t.low + "d", t.start, t.end, t.tight))
            continue
        glued = t.low in GLUED and (
            after_num or t.low in {"dx", "dy", "dt", "du", "dv"}
            or nxt in POSTFIX_HEADS or nxt in {"plus", "minus", "equals", "+", "-", "=", "over", "is"}
            and t.low not in {"by", "ma"}
            or prv in {"plus", "minus", "equals", "+", "-", "=", "over", "sub", "times", "sine", "cosine"}
            and t.low != "by")
        if glued:
            for k, ch in enumerate(t.text):
                out.append(Tok(ch, ch.lower(), t.start + k, t.start + k + 1, k > 0 or t.tight))
        else:
            out.append(t)
    return out


class _Fail(Exception):
    pass


class Parser:
    def __init__(self, text: str):
        self.text = text
        self.toks = tokenize(text)
        self.p = 0
        self.begin = 0
        self.no_to = 0     # inside "from A to B": "to" closes the lower bound
        self.no_call = 0   # inside bounds: "from a to b of f" is not b(f)
        self.no_all = 0    # inside a root: "all over" belongs to the outer expression

    # -- helpers ------------------------------------------------------------
    def low(self, k: int = 0) -> str:
        i = self.p + k
        return self.toks[i].low if 0 <= i < len(self.toks) else ""

    def phrase(self, words: list[str], at: int | None = None) -> bool:
        i = self.p if at is None else at
        return (i + len(words) <= len(self.toks)
                and all(self.toks[i + k].low == w for k, w in enumerate(words)))

    def eat(self, *phrases: str) -> bool:
        for ph in phrases:
            w = ph.split()
            if self.phrase(w):
                self.p += len(w)
                return True
        return False

    def match(self, table, at: int | None = None):
        for words, tex in table:
            if self.phrase(words, at):
                return words, tex
        return None

    def attempt(self, fn, *args):
        save = self.p
        try:
            return fn(*args)
        except _Fail:
            self.p = save
            return None

    def is_op(self, i: int) -> bool:
        """Does an infix operator or a relation start at token i?"""
        if not 0 <= i < len(self.toks):
            return False
        return bool(self.match(RELATIONS, i) or self.match(ADD_OPS, i) or self.match(MUL_OPS, i)
                    or any(self.phrase(w, i) for w in DIV_PHRASES))

    def continues(self, i: int) -> bool:
        """Does token i continue an expression (operator or postfix)?"""
        if self.is_op(i):
            return True
        if not 0 <= i < len(self.toks):
            return False
        return self.toks[i].low in POSTFIX_HEADS or self.phrase(["to", "the"], i)

    def after_op(self, i: int) -> bool:
        """Is token i directly preceded by an operator or another math opener?"""
        if i <= 0:
            return False
        w = self.toks[i - 1].low
        return w in {"plus", "minus", "times", "over", "equals", "+", "-", "=", "*", "/", "(",
                     "than", "sub", "by", "cross", "approaches", "quantity", "sine", "cosine",
                     "tangent", "log", "sign", "cosign", "^", "squared", "cubed"} \
            or self.phrase(["equal", "to"], i - 2)

    def at_end(self, i: int) -> bool:
        return i >= len(self.toks) or not self.toks[i].text[0].isalnum()

    # -- grammar ------------------------------------------------------------
    def relation(self) -> Node:
        left = self.expr()
        while True:
            save = self.p
            if self.low() == "," and self.match(RELATIONS, self.p + 1):
                self.p += 1
            m = self.match(RELATIONS)
            if not m:
                self.p = save
                return left
            self.p += len(m[0])
            right = self.attempt(self.expr)
            if right is None:
                self.p = save
                return left
            # "5 is less than 10" is ordinary prose; "two plus two equals four" is not.
            strong = left.strong or right.strong or left.var or right.var \
                or m[1] == "="
            left = Node(f"{left.tex} {m[1]} {right.tex}", strong=strong,
                        var=left.var or right.var, add=True)

    def expr(self) -> Node:
        left = self.term()
        while True:
            save = self.p
            if self.low() == "," and (self.match(ADD_OPS, self.p + 1)
                                      or self.phrase(["all", "over"], self.p + 1)):
                self.p += 1
            if not self.no_all and self.eat("all over", "all divided by", "the whole over"):
                den = self.attempt(self.term)
                if den is None:
                    self.p = save
                    return left
                left = Node(rf"\frac{{{left.tex}}}{{{den.tex}}}", True, left.var or den.var)
                continue
            m = self.match(ADD_OPS)
            if not m:
                self.p = save
                return left
            hyphen = m[0] == ["-"]
            self.p += len(m[0])
            right = self.attempt(self.term)
            if right is None:
                self.p = save
                return left
            # "5-10 minutes" is a range, not a subtraction.
            strong = left.strong or right.strong or left.var or right.var or not hyphen
            left = Node(f"{left.tex} {m[1]} {right.tex}", strong, left.var or right.var, add=True)

    def term(self) -> Node:
        sign = None
        for words, tex in ((["minus"], "-"), (["negative"], "-"), (["-"], "-"), (["−"], "-"),
                           (["plus", "or", "minus"], r"\pm ")):
            if self.phrase(words):
                self.p += len(words)
                sign = tex
                break
        left = self.factor()
        while True:
            save = self.p
            if self.low() == "," and any(self.phrase(w, self.p + 1) for w in DIV_PHRASES):
                self.p += 1
            div = next((w for w in DIV_PHRASES if self.phrase(w)), None)
            if div:
                self.p += len(div)
                den = self.attempt(self.product)
                if den is None:
                    self.p = save
                    break
                strong = left.strong or den.strong or left.var or den.var or div != ["/"]
                left = Node(rf"\frac{{{left.tex}}}{{{den.tex}}}", strong, left.var or den.var)
                continue
            m = self.match(MUL_OPS)
            if m:
                self.p += len(m[0])
                right = self.attempt(self.factor)
                if right is None:
                    self.p = save
                    break
                strong = left.strong or right.strong or (left.var and right.var) \
                    or m[0][0] not in ("dot", "cross")
                left = Node(f"{left.tex} {m[1]} {right.tex}", strong, left.var or right.var)
                continue
            self.p = save
            nxt = self.implicit(left)
            if nxt is None:
                break
            left = nxt
        if sign:
            left = Node(sign + left.tex, left.strong, left.var, number=left.number)
        return left

    def implicit(self, left: Node) -> Node | None:
        """Juxtaposition: 'four a c', 'x dx', 'two pi r'."""
        d = self.attempt(self.differential)
        if d:
            return Node(rf"{left.tex} \, {d.tex}", True, True)
        if self.low()[:1].isdigit() or self.low() in ONES or self.low() in TENS:
            return None                     # "x 5" is not a product
        right = self.attempt(self.factor)
        if right is None or right.number:
            return None
        unmistakable = left.strong or right.strong
        if left.number and re.fullmatch(r"[xyznt]|\\(pi|theta|phi|epsilon)", right.tex):
            unmistakable = True
        return Node(f"{left.tex} {right.tex}" if left.tex[-1:].isalpha() and "\\" in left.tex
                    else f"{left.tex}{right.tex}",
                    unmistakable, left.var or right.var)

    def product(self) -> Node:
        left = self.factor()
        while True:
            nxt = self.implicit(left)
            if nxt is None:
                return left
            left = nxt

    def differential(self) -> Node:
        if self.low() != "d":
            raise _Fail
        v = self.low(1)
        if v not in DIFF_VARS:
            raise _Fail
        # "dy dx" / "dy over dx" are derivatives, handled in atom().
        self.p += 2
        return Node("d" + (GREEK[v] if v in GREEK else self.toks[self.p - 1].text.lower()),
                    True, True)

    def factor(self) -> Node:
        base = self.atom()
        while True:
            tex, w = base.tex, self.low()
            wrap = f"({tex})" if base.add else tex
            if w in ("squared", "²"):
                self.p += 1
                base = Node(f"{wrap}^2", True, base.var)
            elif w in ("cubed", "³"):
                self.p += 1
                base = Node(f"{wrap}^3", True, base.var)
            elif w in ("sub", "subscript", "_"):
                self.p += 1
                sub = self.subscript()
                base = Node(f"{tex}_{_brace(sub)}", True, True, callable=base.callable)
            elif w in ("prime", "'") and base.var and not base.article:
                self.p += 1
                base = Node(f"{tex}'", True, True, callable=base.callable)
            elif w == "double" and self.low(1) == "prime" and base.var:
                self.p += 2
                base = Node(f"{tex}''", True, True, callable=base.callable)
            elif w == "factorial" or (w == "!" and self.toks[self.p].tight and base.var
                                      and not self.at_end(self.p + 1)):
                self.p += 1
                base = Node(f"{wrap}!", True, base.var)
            elif w in ("hat", "bar") and base.var and not base.article and not base.add:
                self.p += 1
                base = Node(rf"\{w}{{{tex}}}", True, True, callable=base.callable)
            elif w == "inverse" and base.var and not base.article:
                self.p += 1
                base = Node(f"{wrap}^{{-1}}", True, True, callable=base.callable)
            elif w == "transpose" and base.var and not base.article:
                self.p += 1
                base = Node(f"{wrap}^T", True, True)
            else:
                e = self.attempt(self.exponent, base)
                if e is not None:
                    base = Node(f"{wrap}^{_brace(e)}", True, True, callable=base.callable)
                    continue
                call = self.attempt(self.call, base) if base.callable and not self.no_call else None
                if call is not None:
                    base = call
                    continue
                c = self.attempt(self.choose, base)
                if c is not None:
                    base = c
                    continue
                return base

    def choose(self, base: Node) -> Node:
        if not (base.var or base.number) or not self.eat("choose"):
            raise _Fail
        k = self.atom()
        return Node(rf"\binom{{{base.tex}}}{{{k.tex}}}", True, True)

    def subscript(self) -> str:
        w = self.low()
        if w in ("end", "and", "in", "an"):          # "a sub end" -> a_n
            self.p += 1
            return "n"
        if w in ("eye", "aye"):
            self.p += 1
            return "i"
        if w == "(":
            return self.atom().tex.strip("()")
        n = self.attempt(self.number)
        if n:
            return n.tex
        if len(w) == 1 and w.isalpha():
            self.p += 1
            out = self.toks[self.p - 1].text
            if out in "ijkmn" and self.low() in ("i", "j", "k") and len(self.low()) == 1:
                out += self.low()
                self.p += 1
            return out
        if w in GREEK:
            self.p += 1
            return GREEK[w]
        if w in ("max", "min"):
            self.p += 1
            return rf"\{w}"
        raise _Fail

    def exponent(self, base: Node) -> str:
        if self.eat("^"):
            neg = "-" if self.eat("-", "minus") else ""
            return neg + self.atom().tex
        if not self.eat("raised to the power of", "raised to the power", "raised to the",
                        "to the power of", "to the power", "to the"):
            raise _Fail
        neg = "-" if self.eat("minus", "negative", "-") else ""
        w = self.low()
        if w in ORDINALS:
            self.p += 1
            self.eat("power")
            return neg + str(ORDINALS[w])
        m = re.fullmatch(r"\d+", w)
        if m and self.low(1) in ("th", "st", "nd", "rd"):
            self.p += 2
            self.eat("power")
            return neg + w
        if re.fullmatch(r"[a-z]th", w) or (len(w) == 1 and w.isalpha() and self.low(1) == "th"):
            self.p += 1 if len(w) == 3 else 2
            self.eat("power")
            return neg + w[0]
        first = self.factor_in_exponent()
        tex = first.tex
        greedy = base.tex in ("e", "2", "10") or not first.number
        while greedy:
            if any(self.phrase(d) for d in DIV_PHRASES) and base.tex == "e" \
                    and self.low(1) in ONES:
                self.p += 1
                tex = rf"{tex}/{self.number().tex}"
                break
            if self.low() in ("d",) and self.low(1) in DIFF_VARS:
                break
            if self.low() in FUNCS or self.low() in FUNC_HOMOPHONES or self.low() in ("e", "("):
                break
            nxt = self.attempt(self.factor_in_exponent)
            if nxt is None or nxt.number:
                break
            tex += (" " if tex[-1:].isalpha() and "\\" in tex else "") + nxt.tex
        self.eat("power")
        return neg + tex

    def factor_in_exponent(self) -> Node:
        w = self.low()
        # After "to the", single letters including a and i are always symbols.
        if len(w) == 1 and w.isalpha():
            self.p += 1
            n = Node(self.toks[self.p - 1].text.lower() if w == "i" else self.toks[self.p - 1].text,
                     var=True)
            if self.low() in ("squared", "cubed"):
                n.tex += "^2" if self.low() == "squared" else "^3"
                self.p += 1
            return n
        return self.factor()

    def call(self, base: Node) -> Node:
        """f of x, f prime of x, P of A given B."""
        args = []
        if self.low() == "(" and self.toks[self.p].tight:
            self.p += 1
            args.append(self.relation().tex)
            while self.eat(","):
                args.append(self.relation().tex)
            if not self.eat(")"):
                raise _Fail
            return Node(f"{base.tex}({', '.join(args)})", True, True)
        if not self.eat("of"):
            raise _Fail
        first = self.function_arg()
        if not first.var and not first.number:
            raise _Fail
        args = first.tex
        while self.low() == "comma" or (self.low() == "," and self.low(1) in "xyzt"
                                        and self.low(1) and not self.is_op(self.p + 2)):
            save = self.p
            self.p += 1
            nxt = self.attempt(self.product)
            if nxt is None:
                self.p = save
                break
            args += ", " + nxt.tex
        if self.low() == "given":
            save = self.p
            self.p += 1
            nxt = self.attempt(self.product)
            if nxt is None:
                self.p = save
            else:
                args += r" \mid " + nxt.tex
        if args.startswith("(") and args.endswith(")") and args.count("(") == 1:
            return Node(f"{base.tex}{args}", True, True)
        return Node(f"{base.tex}({args})", True, True)

    # -- atoms --------------------------------------------------------------
    def atom(self) -> Node:
        if self.p >= len(self.toks):
            raise _Fail
        w = self.low()
        for fn in (self.derivative, self.big_operator, self.root, self.group,
                   self.function, self.number, self.symbol):
            n = self.attempt(fn)
            if n is not None:
                return n
        if w in ("the", "a") and self.after_op(self.p):
            self.p += 1
            for fn in (self.big_operator, self.root, self.group, self.function):
                n = self.attempt(fn)
                if n is not None:
                    return n
        raise _Fail

    def derivative(self) -> Node:
        # d squared y d x squared
        if self.phrase(["d", "squared"]) and self.low(3) in ("d", "over"):
            self.p += 2
            f = self.toks[self.p].text.lower()
            if len(f) != 1 or not f.isalpha():
                raise _Fail
            self.p += 1
            self.eat("over", "by")
            if not self.eat("d"):
                raise _Fail
            v = self.low()
            if v not in DIFF_VARS:
                raise _Fail
            self.p += 1
            if not self.eat("squared"):
                raise _Fail
            return Node(rf"\frac{{d^2 {f}}}{{d{v}^2}}", True, True)
        partial = self.low() == "partial"
        head = "partial" if partial else "d"
        sym = r"\partial " if partial else "d"
        if self.low() != head:
            raise _Fail
        self.p += 1
        name = lambda: GREEK.get(self.low(), self.toks[self.p].text.lower()
                                 if self.p < len(self.toks) else "")
        if self.low() == head or (self.low() == "over" and self.low(1) == head) \
                or (self.low() == "by" and self.low(1) == head):     # d/dx, "d over d x"
            self.eat("over", "by")
            self.p += 1
            if self.low() not in DIFF_VARS:
                raise _Fail
            v = name()
            self.p += 1
            op = Node(rf"\frac{{{sym.strip()}}}{{{sym}{v}}}", True, True)
            self.eat("of")
            arg = self.attempt(self.product)
            return Node(f"{op.tex} {arg.tex}", True, True) if arg else op
        if self.low() == "/" and self.low(1) == head and self.low(2) in DIFF_VARS:
            self.p += 2
            v = name()
            self.p += 1
            arg = self.attempt(self.product)
            return Node(rf"\frac{{{sym.strip()}}}{{{sym}{v}}}" + (f" {arg.tex}" if arg else ""),
                        True, True)
        f = name()
        if not (len(f) == 1 and f.isalpha() or f.startswith("\\")):
            raise _Fail
        self.p += 1
        self.eat("over", "by", "/")
        if self.low() != head:
            raise _Fail
        self.p += 1
        if self.low() not in DIFF_VARS:
            raise _Fail
        v = name()
        self.p += 1
        return Node(rf"\frac{{{sym}{f}}}{{{sym}{v}}}", True, True)

    def big_operator(self) -> Node:
        start = self.p
        self.eat("the")
        w = self.low()
        ops = {"integral": r"\int", "sum": r"\sum", "summation": r"\sum", "product": r"\prod",
               "limit": r"\lim"}
        if w not in ops:
            raise _Fail
        self.p += 1
        tex = ops[w]
        if w == "limit":
            # "... of f(x) as x approaches 0" is left to the language model.
            if not self.eat("as"):
                raise _Fail
            var = self.symbol()
            m = self.match(RELATIONS)
            if not m or m[1] != r"\to":
                raise _Fail
            self.p += len(m[0])
            target = self.term()
            self.eat("of")
            self.eat(",")
            self.eat("of")
            body = self.product_or_fraction()
            return Node(rf"\lim_{{{var.tex} \to {target.tex}}} {body.tex}", True, True)
        bounded = False
        if self.eat("from"):
            self.no_to += 1
            self.no_call += 1
            try:
                lower = self.relation()
                if not self.eat("to"):
                    raise _Fail
                upper = self.term()
            finally:
                self.no_to -= 1
                self.no_call -= 1
            tex += f"_{_brace(lower.tex)}^{_brace(upper.tex)}"
            bounded = True
        elif w != "integral" and self.eat("over"):
            tex += f"_{_brace(self.symbol().tex)}"
            bounded = True
        # An unbounded "the integral of ..." opening a formula stays as prose,
        # following the brief: "The integral of $\sin(x) \, dx$".
        if not bounded and start == self.begin:
            raise _Fail
        if not bounded and w != "integral":
            raise _Fail
        if not self.eat("of"):
            raise _Fail
        body = self.expr() if w == "integral" else self.product_or_fraction()
        return Node(f"{tex} {body.tex}", True, True)

    def product_or_fraction(self) -> Node:
        return self.term()

    def root(self) -> Node:
        save = self.p
        self.eat("the")
        if self.eat("square root of", "square root", "root of", "sqrt of", "sqrt"):
            idx = ""
        elif self.eat("cube root of", "cubed root of"):
            idx = "[3]"
        elif (self.low() in ORDINALS or self.low() == "nth") and self.low(1) == "root":
            idx = f"[{ORDINALS.get(self.low(), 'n')}]"
            self.p += 2
            if not self.eat("of"):
                raise _Fail
        else:
            self.p = save
            raise _Fail
        self.eat("the quantity")
        self.no_all += 1
        try:
            body = self.expr()
        finally:
            self.no_all -= 1
        return Node(rf"\sqrt{idx}{{{body.tex}}}", True, True)

    def group(self) -> Node:
        if self.eat("the absolute value of", "absolute value of"):
            return Node(f"|{self.expr().tex}|", True, True)
        if self.eat("the quantity", "quantity"):
            inner = self.expr()
            if not inner.add:
                raise _Fail
            return Node(f"({inner.tex})", True, inner.var)
        if self.eat("(", "open parenthesis", "open parentheses", "open paren", "left parenthesis",
                    "left paren"):
            parts = [self.relation()]
            while self.eat(",", "comma"):
                parts.append(self.relation())
            if not self.eat(")", "close parenthesis", "close parentheses", "close paren",
                            "closed parenthesis", "right parenthesis", "right paren"):
                raise _Fail
            tex = ", ".join(x.tex for x in parts)
            l, r = (r"\left(", r"\right)") if r"\frac" in tex else ("(", ")")
            return Node(f"{l}{tex}{r}", any(x.strong for x in parts), any(x.var for x in parts))
        if self.eat("vector"):
            s = self.symbol()
            return Node(rf"\vec{{{s.tex}}}", True, True)
        raise _Fail

    def function(self) -> Node:
        w = self.low()
        homophone = False
        inverse = False
        if w == "inverse" and self.low(1) in FUNCS:
            inverse = True
            self.p += 1
            w = self.low()
        if self.eat("natural log of", "natural logarithm of", "natural log", "natural logarithm"):
            tex, w = r"\ln", "ln"
        elif w in FUNCS:
            tex = FUNCS[w]
            self.p += 1
        elif w in FUNC_HOMOPHONES:
            tex, homophone = FUNC_HOMOPHONES[w], True
            self.p += 1
        elif w in ("side", "science") and self.p > self.begin and (
                self.after_op(self.p) or self.low(-1) == "i"):
            tex, homophone = r"\sin", True          # "cosine x plus i side of x"
            self.p += 1
        elif w == "co" and self.low(1) in ("sign", "sine"):
            tex, homophone = r"\cos", True
            self.p += 2
        else:
            raise _Fail
        power = ""
        if inverse or self.eat("inverse"):
            power = "^{-1}"
        elif self.eat("squared"):
            power = "^2"
        elif self.eat("cubed"):
            power = "^3"
        if w in ("log", "logarithm") and self.eat("base", "to the base"):
            power += f"_{_brace(self.atom().tex)}"
        self.eat("of")
        self.eat("the quantity")
        save = self.p
        arg = self.attempt(self.function_arg)
        if arg is None or (homophone and not arg.var):
            self.p = save
            raise _Fail
        if arg.tex.startswith("(") and arg.tex.endswith(")"):
            return Node(f"{tex}{power}{arg.tex}", True, True)
        l, r = (r"\left(", r"\right)") if r"\frac" in arg.tex else ("(", ")")
        return Node(f"{tex}{power}{l}{arg.tex}{r}", True, True)

    def function_arg(self) -> Node:
        """One implicit product, stopping before a differential or another function."""
        left = self.factor()
        while True:
            if self.low() == "d" and self.low(1) in DIFF_VARS:
                return left
            if self.low() in FUNCS or self.low() in FUNC_HOMOPHONES:
                return left
            nxt = self.implicit(left)
            if nxt is None:
                return left
            left = nxt

    def number(self) -> Node:
        w = self.low()
        if w[:1].isdigit():
            self.p += 1
            return Node(w.replace(",", ""), number=True)
        if w == "infinity":
            self.p += 1
            return Node(r"\infty", var=True)
        if w == "point" and self.low(1) in ONES:
            self.p += 1
            return Node("0." + self._digits(), number=True)
        if w in NUM_HOMOPHONES and self.low(-1) in ("plus", "minus", "times", "over", "equals") \
                and self.p > self.begin and (self.at_end(self.p + 1) or self.is_op(self.p + 1)):
            self.p += 1
            return Node(NUM_HOMOPHONES[w], number=True)
        if w in TENS:
            v = TENS[w]
            self.p += 1
            if self.low() == "-" and 0 < ONES.get(self.low(1), 0) < 10:
                self.p += 1
            if 0 < ONES.get(self.low(), 0) < 10:
                v += ONES[self.low()]
                self.p += 1
        elif w in ONES:
            v = ONES[w]
            self.p += 1
            if v and self.low() in FRACTIONS:
                den = FRACTIONS[self.low()]
                self.p += 1
                self.eat("of")
                return Node(rf"\frac{{{v}}}{{{den}}}")
        else:
            raise _Fail
        if self.low() == "hundred":
            self.p += 1
            v *= 100
            save = self.p
            self.eat("and")
            rest = self.attempt(self.number)
            if rest and rest.tex.isdigit() and int(rest.tex) < 100:
                v += int(rest.tex)
            else:
                self.p = save
        if self.low() == "point" and self.low(1) in ONES:
            self.p += 1
            return Node(f"{v}." + self._digits(), number=True)
        return Node(str(v), number=True)

    def _digits(self) -> str:
        out = ""
        while self.low() in ONES and ONES[self.low()] < 10:
            out += str(ONES[self.low()])
            self.p += 1
        return out

    def symbol(self) -> Node:
        i, tok = self.p, self.toks[self.p] if self.p < len(self.toks) else None
        if tok is None:
            raise _Fail
        w = tok.low
        if w in ("capital", "uppercase") and (self.low(1) in CAPITAL_GREEK
                                              or len(self.low(1)) == 1 and self.low(1).isalpha()):
            self.p += 2
            n = self.low(-1)
            s = "\\" + n.capitalize() if n in GREEK else n.upper()
            return Node(s, strong=True, var=True, callable=s)
        kind, val = None, w
        if w in GREEK:
            kind = "greek"
        elif w in SYMBOL_HOMOPHONES:
            near = self.continues(i + 1) or (i > self.begin and (
                self.after_op(i) or self.toks[i - 1].low in FUNCS | FUNC_HOMOPHONES
                or self.toks[i - 1].low == "of" and w.startswith("thea")))
            prev_num = self.low(-1)[:1].isdigit() or self.low(-1) in ONES
            nxt = self.low(1)
            near = near or (w == "pie" and len(nxt) == 1 and nxt.isalpha() and nxt not in "ai"
                            and (prev_num or self.continues(i + 2) or self.at_end(i + 2)))
            if not near:
                raise _Fail
            kind, val = SYMBOL_HOMOPHONES[w]
        elif len(w) == 1 and w.isalpha() and w.isascii():
            kind = "var"
        if kind == "greek":
            if i and self.low(-1) == "raspberry":
                raise _Fail
            self.p += 1
            return Node(GREEK[val], strong=w not in AMBIGUOUS_GREEK and w in GREEK, var=True,
                        callable=val)
        if kind != "var":
            raise _Fail
        if w != val:                                  # homophone of a letter
            self.p += 1
            return Node(val, var=True, callable=val)
        # abbreviations: "e.g.", "U.S."
        if i + 2 < len(self.toks) and self.toks[i + 1].text == "." and self.toks[i + 1].tight \
                and self.toks[i + 2].tight and len(self.toks[i + 2].text) == 1 \
                and self.toks[i + 2].text.isalpha():
            raise _Fail
        if w in ("a", "i") and not self.letter_not_word(i):
            raise _Fail
        self.p += 1
        s = tok.text
        if s.isupper() and (w == "i" or self.sentence_initial(i) and not self.next_is_capital(i)):
            s = s.lower()
        return Node(s, var=True, callable="" if w in ("a", "i") else s,
                    article=w in ("a", "i"))

    def letter_not_word(self, i: int) -> bool:
        """Tell the variables a / i apart from the article 'a' and pronoun 'I'."""
        if self.toks[i].text == "I" and i == self.begin:      # "I plus one that idea"
            return self.low(1) in ("equals", "=", "squared", "sub")
        if self.continues(i + 1):
            return True
        nxt = self.toks[i + 1].low if i + 1 < len(self.toks) else ""
        next_letter = len(nxt) == 1 and nxt.isalpha() and nxt not in "ai"
        if next_letter and (self.continues(i + 2) or self.at_end(i + 2)):
            return True
        if i and self.toks[i - 1].low == "from" and nxt == "to" and self.no_to:
            return True
        prev_ok = self.after_op(i) or (i > self.begin and i and (
            self.toks[i - 1].low in ("to", "of", "from")
            or len(self.toks[i - 1].low) == 1 or self.toks[i - 1].low in ONES))
        closes = self.at_end(i + 1) or nxt in ("to", "of", "given", "and", "for", "is", "all") \
            or next_letter or nxt in FUNCS or nxt in FUNC_HOMOPHONES or nxt == "side"
        return prev_ok and closes

    def sentence_initial(self, i: int) -> bool:
        return i == 0 or self.toks[i - 1].text in ".?!"

    def next_is_capital(self, i: int) -> bool:
        """'A B equals' keeps its capitals; 'X squared plus y' does not."""
        rest = [t.text for t in self.toks[i + 1:i + 9] if len(t.text) == 1 and t.text.isalpha()]
        return bool(rest) and all(c.isupper() for c in rest)


def _brace(s: str) -> str:
    return s if len(s) == 1 else "{" + s + "}"


# Phrases after which a lone letter is a variable: "solve for x", "let n be ..."
LONE_CONTEXT = re.compile(
    r"\b(?:let|for all|for every|for each|for any|solve for|value of|values of|function of|"
    r"respect to|variables?|constant|integer|derivative of|integral of|there exists|find)\s+$", re.I)


def find_spans(text: str) -> list[Span]:
    """Return the non-overlapping spoken-math spans of ``text`` with LaTeX."""
    parser = Parser(text)
    toks = parser.toks
    found: list[tuple[Span, Node]] = []
    i = 0
    while i < len(toks):
        parser.p = parser.begin = i
        try:
            node = parser.relation()
        except (_Fail, RecursionError):
            i += 1
            continue
        end = parser.p
        if end <= i:
            i += 1
            continue
        s, e = toks[i].start, toks[end - 1].end
        strong = node.strong
        if not strong and node.var and not node.article and LONE_CONTEXT.search(text[:s]):
            strong = True
        found.append((Span(s, e, node.tex.strip(), strong), node))
        i = end
    if not any(sp.strong for sp, _ in found):
        return []
    # In a sentence that is certainly mathematical, lone variables count too.
    return [sp for sp, n in found if sp.strong or (n.var and not n.article)]


def convert(text: str) -> str:
    """Rule-based conversion: prose kept verbatim, formulas replaced by $...$."""
    return splice(text, [(s, s.tex) for s in find_spans(text)])


def splice(text: str, spans: list[tuple[Span, str]]) -> str:
    if not spans:
        return text
    out, pos = [], 0
    for sp, tex in spans:
        out.append(text[pos:sp.start].replace("$", r"\$"))
        out.append(f"${tex}$")
        pos = sp.end
    out.append(text[pos:].replace("$", r"\$"))
    return "".join(out)


CUE_RE = re.compile(
    r"\b(?:squared|cubed|equals|equal to|square root|cube root|integral|derivative|sine|cosine|"
    r"tangent|sub [a-z0-9]|to the power|theta|epsilon|infinity|summation|logarithm|matrix|"
    r"determinant|eigenvalue|approaches|less than or equal|greater than or equal|factorial|"
    r"d[xyt]|partial|gradient)\b|[=^²³√∫∑π∞≤≥]", re.I)


# One of these plus a single-letter symbol is enough: the recognizer may have garbled
# the rest ("the integral of scene x dense"), and the model can still repair it.
STRONG_CUE_RE = re.compile(
    r"\b(?:integral|derivative|summation|equals|equal to|square root|cube root|to the power|"
    r"logarithm|partial|gradient)\b", re.I)
SYMBOL_RE = re.compile(r"(?<![\w'’])(?![aAI]\b)[A-Za-z](?![\w'’])")


def may_contain_math(text: str) -> bool:
    """Cheap gate. High recall: the language model still makes the final call."""
    if find_spans(text):
        return True
    if STRONG_CUE_RE.search(text) and SYMBOL_RE.search(text):
        return True
    return len(set(m.group().lower() for m in CUE_RE.finditer(text))) >= 2
