import pytest
from backend.spoken_math import convert, may_contain_math

MATH = [
    ("The integral of sine x dx", r"The integral of $\sin(x) \, dx$"),
    ("The integral of sign x dx.", r"The integral of $\sin(x) \, dx$."),
    ("The area is pie r squared.", r"The area is $\pi r^2$."),
    ("The circumference is two pie r.", r"The circumference is $2\pi r$."),
    ("Consider the sequence a sub n.", r"Consider the sequence $a_n$."),
    ("The cosine of theater is zero", r"The $\cos(\theta)$ is zero"),
    ("x equals minus b plus or minus the square root of b squared minus four a c, all over two a.",
     r"$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$."),
    ("e to the i pi plus one equals zero", r"$e^{i\pi} + 1 = 0$"),
    ("E equals m c squared.", r"$e = mc^2$."),
    ("We know that x squared plus y squared equals r squared, so it is a circle.",
     r"We know that $x^2 + y^2 = r^2$, so it is a circle."),
    ("Two plus two equals four.", r"$2 + 2 = 4$."),
    ("the integral from zero to one of x squared dx", r"$\int_0^1 x^2 \, dx$"),
    ("the integral from a to b of f of x dx", r"$\int_a^b f(x) \, dx$"),
    ("the sum from n equals one to infinity of one over n squared",
     r"$\sum_{n = 1}^{\infty} \frac{1}{n^2}$"),
    ("the limit as x approaches zero of sine x over x equals one",
     r"$\lim_{x \to 0} \frac{\sin(x)}{x} = 1$"),
    ("Solve for x.", "Solve for $x$."),
    ("dy dx equals three x squared", r"$\frac{dy}{dx} = 3x^2$"),
    ("e to the power of i x equals cosine of x plus i side of x",
     r"$e^{ix} = \cos(x) + i\sin(x)$"),
    ("f prime of x equals two x", "$f'(x) = 2x$"),
    ("If x is less than or equal to five then stop", r"If $x \le 5$ then stop"),
    ("a x squared plus b x plus c equals zero", "$ax^2 + bx + c = 0$"),
    ("ax² + bx + c = 0", "$ax^2 + bx + c = 0$"),
    ("n choose k", r"$\binom{n}{k}$"),
    ("sine squared x plus cosine squared x equals one", r"$\sin^2(x) + \cos^2(x) = 1$"),
    ("x to the fourth minus one", "$x^4 - 1$"),
    ("partial f partial x", r"$\frac{\partial f}{\partial x}$"),
    ("The price is $5 when x squared equals four", r"The price is \$5 when $x^2 = 4$"),
]

PROSE = [
    "Hello everyone, welcome to the lecture.",
    "I ate a pie at the theater last night.",
    "Please sign a contract and log in to the system.",
    "It costs $5 and takes 5-10 minutes.",
    "I have two dogs and one cat.",
    "There is a sign over the door.",
    "She plays the alpha version of the game.",
    "Take three times a day, e.g. before meals.",
    "We went to the store to buy a Raspberry Pi.",
    "I think we should take a break for ten minutes.",
    "He got an A in class and I got a B.",
    "In the U.S. it is 24/7.",
    "The tangent line of the argument went over my head.",
    "This is a prime example of a good plan.",
    "Is it over? I plus one that idea.",
]

@pytest.mark.parametrize("said,want", MATH)
def test_math(said, want):
    assert convert(said) == want
    assert may_contain_math(said)

@pytest.mark.parametrize("said", PROSE)
def test_prose_is_untouched(said):
    assert convert(said) == said
    assert not may_contain_math(said)

def test_never_hangs_or_crashes_on_noise():
    import random
    random.seed(1)
    v = ("a i x y n d sine sign pie of to the over plus minus equals ( ) , . sub squared "
         "integral from sum limit as approaches two ten half partial square root all $ ' ^ "
         "quantity e given choose hat prime double log base dx").split()
    for _ in range(3000):
        convert(" ".join(random.choice(v) for _ in range(random.randint(1, 25))))

# NeMo writes "square" where Whisper writes "squared".
@pytest.mark.parametrize("said,want", [
    ("x square", "$x^2$"),
    ("x square plus y square equals z square", "$x^2 + y^2 = z^2$"),
    ("x cube minus one", "$x^3 - 1$"),
])
def test_square_without_d(said, want):
    assert convert(said) == want

@pytest.mark.parametrize("said", ["Draw a square.", "The square is red.", "a square matrix is invertible",
                                  "I square up the bill"])
def test_square_in_prose_stays(said):
    assert convert(said) == said

def test_one_strong_cue_and_a_symbol_reach_the_model():
    # Garbled "sine x dx": the parser finds nothing, but the model can repair it.
    assert may_contain_math("the integral of scene x dense")
    assert not may_contain_math("Plan A equals success for us.")
