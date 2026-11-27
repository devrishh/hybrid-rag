"""Tokenisation tuned for code documentation.

Identifiers like ``mkdir``, ``make_archive`` and ``NamedTemporaryFile`` carry most
of the meaning in API docs, so we split snake_case and CamelCase and keep both the
whole identifier and its parts.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

STOPWORDS = frozenset("""
a an and are as at be by can do does for from has have how i if in into is it its
of on or that the this to was what when where which will with you your my me we
should would could use using used get want need there their them then than so
not no yes all any some such only also may might must
""".split())


import os
from functools import lru_cache

STEMMER = os.environ.get("RAG_STEMMER", "porter")   # porter | light | none


def _light(tok: str) -> str:
    # plural / verb endings only, and never cut the stem below 4 chars ("named" must not become "nam")
    for suf in ("ing", "ies", "es", "ed", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


@lru_cache(maxsize=200_000)
def _stem(tok: str) -> str:
    if STEMMER == "porter":
        return _porter().stem(tok)
    if STEMMER == "light":
        return _light(tok)
    return tok


@lru_cache(maxsize=1)
def _porter():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for word in _WORD.findall(text):
        parts = [p for chunk in word.split("_") for p in _CAMEL.findall(chunk)] or [word]
        lower = word.lower()
        if len(parts) > 1 and lower not in STOPWORDS:
            out.append(lower)  # keep the full identifier too: "namedtemporaryfile"
        for p in parts:
            p = p.lower()
            if len(p) > 1 and p not in STOPWORDS:
                out.append(_stem(p))
    return out
