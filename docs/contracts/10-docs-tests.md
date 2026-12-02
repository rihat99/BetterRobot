# 10 Docs and tests

Documentation is part of the API: a tensor shape in a docstring is a contract users rely on, and a code
snippet in the docs is a test. Tests exist to pin contracts and parity, not to count.

## C-DOC-1 Every public object has a docstring that names its tensor shapes (MUST)

Every public object, a name in a package `__all__` and each method and property of a public class, has a
docstring in the Google style. Its first line is one short sentence: a command for a function ("Compute",
"Return"), a noun phrase for a class, a property or a field. Prose after it says what the caller must know. Then
`Args` lists each tensor parameter with its shape first, `q: (B..., nq) configuration.`, `Returns` gives the shape of
a tensor result, and `Raises` names each error class with its cause. A parameter whose name and type say all
there is to say gets no line, and a function of one tensor may keep its shape in the first sentence. A public
dataclass lists its fields under `Attributes`, each tensor field with its shape first, and not in `#:` comments
beside the fields. Every shape is then greppable. Private helpers need a docstring only when the maths is not
obvious.

Docstrings and comments are plain sentences wrapped at 88 columns. A docstring cites a name in single backticks or
as an mkdocstrings cross-reference (`[Model][better_robot.Model]`), never with a Sphinx role, which MkDocs prints as
literal text. A comment sits above the paragraph of code it explains, and an end-of-line comment holds a few words,
such as a shape or a unit.

```python { .no-run }
# good
def integrate(model: Model, q: Tensor, v: Tensor) -> Tensor:
    """Step a configuration along a tangent on the configuration manifold.

    Args:
        q: (B..., nq) configuration.
        v: (B..., nv) tangent step.

    Returns:
        (B..., nq) configuration after the step.
    """
# bad: no shape for q, v or the result
def integrate(model: Model, q: Tensor, v: Tensor) -> Tensor:
    """Advance a configuration by a tangent step."""

# good
@dataclass(frozen=True)
class KinematicState:
    """World placements of every joint at one configuration batch.

    Attributes:
        q: (B..., nq) configuration the state was computed at.
        joint_transforms: (B..., njoints, 3, 4) world `[R | p]` of every joint.
    """

    q: Tensor
    joint_transforms: Tensor
# bad: the shapes sit in trailing comments
    q: Tensor  #: ``(B..., nq)`` configuration the state was computed at.
```

`C-DOC-4` ("No Sphinx roles in docstrings") is retired and its ID is not reused: the owner retired it on 2 December
2026, and its rule, plain backticks or an mkdocstrings cross-reference and never a Sphinx role, is part of the second
paragraph of this rule, which review checks.

Enforcement: `tests/contract/test_ruff_ratchets.py` (ruff's `D1` rules on `src/`: every public name has a
docstring); `[review]` (the shapes, the form and the citations in it).

## C-DOC-2 Every documentation snippet executes (MUST)

Python blocks in `docs/` and `README.md` run under `tests/docs/` (markdown code-block runner) unless the fence
says why it cannot run (```` ```python { .no-run data-reason="..." } ````). Under `docs/contracts/` a bare
`{ .no-run }` is enough: a contract's or a record's example illustrates a rule, and its "bad" half is wrong on
purpose. A snippet that prints is followed by an ```` ```output ```` fence holding the real output.

Enforcement: `tests/docs/test_snippets.py` (runs every snippet in page order and checks the output fences).

## C-DOC-3 Every contract rule has an enforcer (MUST)

Each rule in `docs/contracts/` names a `ruff` code, a test file, or `[review]`. The enforcement matrix in
`00-index` lists them, and every test file and test function it cites exists.

Enforcement: `tests/contract/test_contract_matrix.py` (the matrix equals the pages, a cited test file and test
function exist, no enforcer is planned, a cited ruff code is selected).

## C-TEST-1 Tests pin contracts and parity; no trivial tests (SHOULD)

A test is justified when it fixes a bug, guards an invariant (`tests/contract/`), checks Pinocchio parity
(`tests/parity/`), or is the cheapest verification of a change. Never weaken, skip or `xfail` a contract or
parity test to land a change; fix the code or ask the owner.

Enforcement: `tests/contract/test_no_skips.py` (no skip or xfail, whatever spells it); `[review]`.

## C-TEST-2 Type hints on every public signature (MUST)

Public functions annotate every parameter and the return type; `Tensor` from `torch`, ids as `int | str`.

Enforcement: `[ruff:ANN201]` on `src/`; `tests/contract/test_ruff_ratchets.py` (ruff's `ANN001`); `tests/contract/test_pyright_ratchet.py`.
