"""Static guardrails that keep the brain task-blind and backprop-free.

Adapted from the anti_cheat scanner of BIB-5, an internal line of work whose
archive (``_archive/BIB-5/bib5/guardrails``) is not part of this repository,
but collecting every violation instead of stopping at the first, matching
identifier *tokens* (so ``value_and_grad`` is caught), checking string
constants and keyword arguments too, banning dynamic access that could hide
a forbidden name, and rejecting any non-source file that could smuggle in
weights trained elsewhere.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Set

# Global backprop, optimisers and closed-form solvers are not allowed in the brain.
FORBIDDEN_TOKENS: Set[str] = {
    "backward", "autograd", "optim", "grad", "vjp", "jvp", "jacrev", "jacfwd",
    "hessian", "adam", "adamw", "sgd", "rmsprop", "pinv", "lstsq", "solve",
}
# The brain may never reach into the test harness or an outside learning library.
FORBIDDEN_MODULES: Set[str] = {
    "arena", "gymnasium", "gym", "minatar", "chess", "scipy", "sklearn", "jax",
    "flax", "optax", "tensorflow", "keras", "importlib", "pickle",
}
# Dynamic access that could assemble a forbidden name at run time.
FORBIDDEN_DYNAMIC: Set[str] = {
    "getattr", "setattr", "delattr", "__import__", "eval", "exec", "compile",
    "globals", "locals", "vars", "modules",
}
# Words that would reveal knowledge of a specific world.
TASK_SUBSTRINGS: Set[str] = {
    "spiral", "pong", "paddle", "cartpole", "acrobot", "bandit", "shakespeare",
    "chess", "minatar", "breakout", "freeway", "asterix", "seaquest",
}
TASK_TOKENS: Set[str] = {"ball", "food", "water", "hazard", "stock", "price", "xor"}
ALLOWED_SUFFIXES: Set[str] = {".py", ".md"}


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


def tokens(text: str) -> List[str]:
    """Split identifiers/strings into lowercase words: ``valueAndGrad`` and
    ``value_and_grad`` both give ['value', 'and', 'grad']."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t]


def task_keyword(text: str) -> Optional[str]:
    low = text.lower()
    for word in TASK_SUBSTRINGS:
        if word in low:
            return word
    return next((t for t in tokens(text) if t in TASK_TOKENS), None)


def forbidden_word(text: str) -> Optional[str]:
    """A backprop/solver token, forbidden module or dynamic-access name."""
    if text in FORBIDDEN_DYNAMIC:
        return text
    for tok in tokens(text):
        if tok in FORBIDDEN_TOKENS or tok in FORBIDDEN_MODULES or tok in FORBIDDEN_DYNAMIC:
            return tok
    return None


def _names(node: ast.AST) -> Iterable[str]:
    """Every identifier a node introduces or refers to."""
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, ast.Attribute):
        yield node.attr
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield node.name
    elif isinstance(node, ast.arg):  # every argument kind, lambdas included
        yield node.arg
    elif isinstance(node, ast.keyword) and node.arg:
        yield node.arg
    elif isinstance(node, ast.alias):
        yield from node.name.split(".")
        if node.asname:
            yield node.asname


def scan_file(path: Path) -> List[Violation]:
    source = path.read_text(encoding="utf-8")
    found: List[Violation] = []

    def flag(line: int, msg: str) -> None:
        found.append(Violation(str(path), line, msg))

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [Violation(str(path), exc.lineno or 0, f"syntax error: {exc.msg}")]
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.ImportFrom) and node.module:
            for part in node.module.split("."):
                if part in FORBIDDEN_MODULES:
                    flag(line, f"forbidden import '{node.module}'")
        texts = list(_names(node))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            texts.append(node.value)
        for text in texts:
            bad = forbidden_word(text)
            if bad:
                flag(line, f"forbidden word '{bad}' in '{text[:60]}'")
            kw = task_keyword(text)
            if kw:
                flag(line, f"task keyword '{kw}' in '{text[:60]}'")
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT and task_keyword(tok.string):
            flag(tok.start[0], f"task keyword '{task_keyword(tok.string)}' in comment")
    return found


def scan_package(root: Path) -> List[Violation]:
    """Scan everything under ``root``. Empty list = clean."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"no package at {root}")
    violations: List[Violation] = []
    for item in sorted(root.rglob("*")):
        if not item.is_file() or "__pycache__" in item.parts:
            continue
        if item.suffix not in ALLOWED_SUFFIXES:
            violations.append(Violation(str(item), 0, "non-source file (could carry outside weights)"))
        elif item.suffix == ".py":
            violations.extend(scan_file(item))
    return violations
