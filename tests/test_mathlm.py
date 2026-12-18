import pytest
from backend import config
from backend.mathlm import MathBackend, MathConverter, check, clean


class Fake(MathBackend):
    name = "fake"
    def __init__(self, reply): self.reply, self.calls = reply, 0
    def generate(self, sentence):
        self.calls += 1
        if isinstance(self.reply, Exception): raise self.reply
        return self.reply


def run(said, reply):
    f = Fake(reply)
    c = MathConverter(f); c.load()
    return c.convert(said), f


@pytest.mark.parametrize("said,reply", [
    ("The integral of sine x dx", r"The integral of $\sin(x) \, dx$"),
    ("The integral of sine x dx", r"The integral of $\sin x\,dx$"),
    ("the integral from zero to one of x squared dx", r"$\int_{0}^{1} x^{2} \, dx$"),
    ("What is two plus two?", "What is $2 + 2$?"),
    ("Consider a sub n.", "Consider $a_{n}$."),
    ("the limit of sine x over x as x approaches zero is one",
     r"$\lim_{x \to 0} \frac{\sin x}{x} = 1$"),
    ("The cosine of theater is x", r"The $\cos(\theta)$ is $x$"),
    ("x equals minus b plus or minus the square root of b squared minus four a c, all over two a.",
     r"$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$."),
])
def test_accepts_faithful_output(said, reply):
    r, _ = run(said, reply)
    assert (r.latex_sentence, r.engine) == (reply, "model"), r.note


@pytest.mark.parametrize("said,reply", [
    ("What is two plus two?", "What is $2 + 2 = 4$?"),                         # solved
    ("What is two plus two?", "$4$"),
    ("Solve x squared minus four equals zero.", r"Solve $x = \pm 2$."),
    ("Solve x squared minus four equals zero.", "To solve the equation, we first factor it."),
    ("The area is pie r squared.", r"The area of a circle is $\pi r^2$."),     # added prose
    ("The area is pie r squared.", r"The area is $\pi r^2."),                  # unbalanced
    ("The area is pie r squared.", r"The area is $\frac{\pi r^2$."),
    ("The area is pie r squared.", "The area is pie r squared."),              # left undone
    ("y equals x squared plus three", "$y = x^2$"),                            # lost a term
    ("Clearly the surface has area pie r squared everywhere", r"$\pi r^2$"),   # lost prose
])
def test_rejects_unfaithful_output(said, reply):
    r, _ = run(said, reply)
    assert r.engine == "rules" and "rejected" in r.note


def test_prose_never_reaches_the_model():
    r, f = run("I ate a pie at the theater.", "$x$")
    assert r.latex_sentence == "I ate a pie at the theater." and f.calls == 0 and not r.has_math


def test_model_crash_falls_back():
    r, _ = run("x squared plus one", RuntimeError("boom"))
    assert r.latex_sentence == "$x^2 + 1$" and r.engine == "rules"


def test_clean():
    assert clean("```latex\nLet \\(x^2\\) be\n```") == "Let $x^2$ be"
    assert clean("Output: $$x$$") == "$x$"


def test_only_local_ollama_is_allowed():
    config.check_local_ollama("http://localhost:11434", "qwen2.5:3b")
    for url, model in (("https://ollama.com", "a"), ("http://10.0.0.2:11434", "a"),
                       ("http://127.0.0.1:11434", "big:120b-cloud")):
        with pytest.raises(ValueError):
            config.check_local_ollama(url, model)


def test_gemini_backend(monkeypatch):
    """Against a local stand-in for the Gemini REST API."""
    import json, threading, http.server
    from backend.mathlm import GeminiBackend
    seen = {}

    class API(http.server.BaseHTTPRequestHandler):
        def reply(self, code, body):
            d = json.dumps(body).encode()
            self.send_response(code); self.send_header("content-length", str(len(d)))
            self.end_headers(); self.wfile.write(d)
        def do_GET(self):
            ok = self.headers["x-goog-api-key"] == "k"
            self.reply(200 if ok else 403, {"name": self.path})
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["content-length"])))
            self.reply(200, {"candidates": [{"content": {"parts": [
                {"text": "thinking...", "thought": True},
                {"text": "The area is \\(\\pi r^2\\)."}]}}]})
        def log_message(self, *a): pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), API)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(config, "GEMINI_API_BASE", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    c = MathConverter(GeminiBackend()); c.load()
    r = c.convert("The area is pie r squared.")
    assert (r.latex_sentence, r.engine) == (r"The area is $\pi r^2$.", "model")
    body = seen["body"]
    assert seen["path"].endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert body["contents"][-1]["parts"][0]["text"] == "The area is pie r squared."
    assert "temperature" not in body["generationConfig"]

    monkeypatch.setattr(config, "GEMINI_API_KEY", "wrong")
    bad = MathConverter(GeminiBackend()); bad.load()
    assert not bad.ready and "rejected the API key" in bad.error
    assert bad.convert("x squared").engine == "rules"
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    none = MathConverter(GeminiBackend()); none.load()
    assert "GEMINI_API_KEY is not set" in none.error
    srv.shutdown()
