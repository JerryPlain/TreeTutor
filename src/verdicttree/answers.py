"""Final answers: find the ``\\boxed{...}`` in a text and decide whether two answers are the same."""

from __future__ import annotations

import re


def last_boxed(text: str) -> str | None:
    """Return the content of the last ``\\boxed{...}``, or None if there is none or it never closes.

    Braces are counted rather than matched by a regular expression, so any nesting works. ``\\{`` and ``\\}`` are
    printed braces, not groups, and are skipped.
    """
    for match in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*(\{)?", text))):
        if not match.group(1):  # "\boxed 7", as a few MATH solutions write it
            token = re.match(r"[^\s$.,]+", text[match.end() :])
            if token:
                return token.group(0)
            continue
        depth, position = 1, match.end()
        while position < len(text):
            char = text[position]
            if char == "\\":
                position += 2
                continue
            depth += (char == "{") - (char == "}")
            if depth == 0:
                return text[match.end() : position].strip()
            position += 1
    return None


def normalize(answer: str) -> str:
    """Strip what never changes the meaning of an answer: spacing, dollar signs, a full stop, display styles."""
    answer = answer.strip().strip("$").strip().rstrip(".")
    answer = re.sub(r"\\(?:left|right|,|;|!|:|displaystyle)(?![a-zA-Z])", "", answer)
    answer = re.sub(r"\\[dt]frac", r"\\frac", answer)
    return re.sub(r"\s+", "", answer)


def same_answer(gold: str, answer: str) -> bool:
    """Whether two answers are mathematically equal. Run it in a :class:`~verdicttree.sandbox.Sandbox`."""
    if normalize(gold) == normalize(answer):
        return True
    from math_verify import parse, verify

    return bool(verify(parse(f"${gold}$"), parse(f"${answer}$")))
