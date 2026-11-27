"""Build a document corpus from Python standard-library docstrings.

Why this corpus: it is real technical text, it is available offline, and
every chunk has a stable id (``module.qualname``) that makes a hand-labelled
eval set possible. Swap in your own documents with ``load_jsonl``.
"""
from __future__ import annotations

import importlib
import inspect
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MODULES = [
    "json", "os", "os.path", "pathlib", "re", "datetime", "collections", "itertools",
    "functools", "subprocess", "urllib.request", "urllib.parse", "http.client", "sqlite3",
    "csv", "logging", "argparse", "threading", "asyncio", "shutil", "random", "statistics",
    "hashlib", "base64", "time", "dataclasses", "socket", "gzip", "zipfile", "tempfile",
    "uuid", "string", "textwrap", "heapq", "bisect", "copy", "math", "glob", "pickle",
    "secrets", "contextlib", "enum", "queue", "struct", "difflib", "fnmatch", "hmac",
    "platform", "signal", "traceback", "warnings", "weakref", "zlib", "io", "concurrent.futures",
    "logging.handlers",
]

MIN_DOC_CHARS = 20


@dataclass
class Chunk:
    id: str        # e.g. "json.dumps" or "pathlib.Path.glob"
    title: str     # signature-ish header shown to the user / LLM
    text: str      # the docstring body

    def full_text(self) -> str:
        return f"{self.title}\n{self.text}"


def _clean(doc: str) -> str:
    doc = inspect.cleandoc(doc)
    return re.sub(r"\n{3,}", "\n\n", doc).strip()


def _signature(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return ""


def _public(name: str) -> bool:
    return not name.startswith("_")


def build_corpus() -> list[Chunk]:
    chunks: dict[str, Chunk] = {}

    def add(cid: str, obj, kind: str = "") -> None:
        doc = inspect.getdoc(obj)
        if not doc or len(doc) < MIN_DOC_CHARS or cid in chunks:
            return
        title = f"{kind}{cid}{_signature(obj) if callable(obj) else ''}".strip()
        chunks[cid] = Chunk(id=cid, title=title, text=_clean(doc))

    for modname in MODULES:
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        add(modname, mod, "module ")
        exported = set(getattr(mod, "__all__", ()))
        names = sorted(exported) or [n for n in dir(mod) if _public(n)]
        for name in names:
            obj = getattr(mod, name, None)
            if obj is None or inspect.ismodule(obj):
                continue
            # only document objects that live in (or are re-exported by) this module
            owner = getattr(obj, "__module__", "") or ""
            if name not in exported and not (owner == modname or owner.lstrip("_").startswith(modname.split(".")[0])
                    or modname.split(".")[0] in owner):
                continue
            if inspect.isclass(obj):
                add(f"{modname}.{name}", obj, "class ")
                for mname, member in vars(obj).items():
                    if _public(mname) and (inspect.isfunction(member) or inspect.ismethoddescriptor(member)
                                           or isinstance(member, (property, classmethod, staticmethod))):
                        target = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
                        add(f"{modname}.{name}.{mname}", target)
            elif callable(obj):
                add(f"{modname}.{name}", obj, "def ")
    return list(chunks.values())


def save_jsonl(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl"
    corpus = build_corpus()
    save_jsonl(corpus, out)
    print(f"wrote {len(corpus)} chunks -> {out}")
