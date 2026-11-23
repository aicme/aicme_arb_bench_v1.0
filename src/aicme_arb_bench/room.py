"""The sealed data room: a full-text index over a case record, and the three tools that read it.

A room is a folder with one subfolder per document the institution published (a pleading, an order, an expert
report), each holding the document's file. `build_index` extracts the text, reading scanned pages by OCR, and writes a
SQLite index with an FTS5 table of overlapping chunks. Documents are addressed by "<folder>/<file>".
"""

import html
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import regex as _regex
from pypdf import PdfReader
from pypdf.errors import PyPdfError

logging.getLogger("pypdf").setLevel(logging.ERROR)

DEFAULT_READ_CHARS, MAX_READ_CHARS = 20_000, 60_000
REGEX_SECONDS = 10
CHUNK, OVERLAP = 1500, 200
KIND = {"htm": "html", "html": "html", "txt": "text", "pdf": "pdf"}

OCR_MAX_LAYER_CHARS = 20
OCR_MAX_SCAN_LAYER_CHARS = 200
OCR_SCAN_PIXELS = 1_000_000
OCR_SCAN_GAIN = 2
OCR_WORKERS = min(4, os.cpu_count() or 1)
OCR_TIMEOUTS = {"pdftoppm": 120, "tesseract": 300}
OCR_LANGS = {"_Sp": "spa", "_Fr": "fra"}

SCHEMA = """
CREATE TABLE documents (
  id          INTEGER PRIMARY KEY,
  path        TEXT NOT NULL UNIQUE,
  name        TEXT NOT NULL,
  kind        TEXT NOT NULL,
  doc_type    TEXT,
  title       TEXT,
  text        TEXT,
  text_length INTEGER NOT NULL DEFAULT 0
);
CREATE VIRTUAL TABLE chunks USING fts5(text, doc_id UNINDEXED, start UNINDEXED, tokenize = 'porter unicode61');
"""

DESCRIPTIONS = {
    "list_documents": "List the documents in the data room with their type and how much text could be extracted. "
    "Optionally restrict to a folder prefix (a filing folder such as '2025-02-12_8-K_0000...').",
    "search_documents": "Search the extracted text of the data room. Full-text search by default (all words must match; "
    '"exact phrase", OR, NOT and prefix* are supported); set regex=true for a case-insensitive regular '
    "expression. Returns document path, character offset and a snippet for each match; read around it "
    "with read_document(path, offset).",
    "read_document": f"Read the extracted text of one document from a character offset. Output is cut at max_chars (default "
    f"{DEFAULT_READ_CHARS:,}, at most {MAX_READ_CHARS:,}); the response then says which offset to pass to "
    f"continue.",
}

_SKIP_TITLE = re.compile(
    r"^(table of contents|united states|securities and exchange commission|washington|page \d+|ex(hibit)?\b|ex-\d"
    r"|certain confidential|(private or )?confidential\.?$|\[)",
    re.I,
)
_OP = re.compile(r"^(OR|AND|NOT)$")


class NotFound(LookupError):
    pass


class NoOcr(RuntimeError):
    pass


def connect(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise SystemExit(f"No index at {path}: build one with `aicme-arb index <room folder>`")
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db


def _guess_title(text: str) -> str | None:
    for raw in text.split("\n")[:40]:
        line = raw.strip()
        mostly_words = sum(c.isalpha() or c == " " for c in line) >= 0.8 * len(line)
        if 12 <= len(line) <= 140 and mostly_words and not _SKIP_TITLE.match(line):
            return line
    return None


def _ocr_pages(path: Path, pages: list[int]) -> list[str]:
    if missing := [tool for tool in ("pdftoppm", "tesseract") if not shutil.which(tool)]:
        raise NoOcr(f"{path.name} has scanned pages; OCR needs {' and '.join(missing)} (Tesseract and Poppler)")
    lang = next((code for suffix, code in OCR_LANGS.items() if path.stem.endswith(suffix)), "eng")
    with tempfile.TemporaryDirectory() as tmp:

        def read(page: int) -> str:
            image = Path(tmp, f"p{page}")
            subprocess.run(
                [
                    "pdftoppm",
                    "-r",
                    "300",
                    "-gray",
                    "-png",
                    "-singlefile",
                    "-f",
                    str(page),
                    "-l",
                    str(page),
                    str(path),
                    str(image),
                ],
                check=True,
                capture_output=True,
                timeout=OCR_TIMEOUTS["pdftoppm"],
            )
            return subprocess.run(
                ["tesseract", f"{image}.png", "-", "-l", lang],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
                timeout=OCR_TIMEOUTS["tesseract"],
            ).stdout

        with ThreadPoolExecutor(OCR_WORKERS) as pool:
            return list(pool.map(read, pages))


def _largest_image(page) -> int:
    try:
        xobjects = (page.get("/Resources") or {}).get("/XObject") or {}
        sizes = [
            int(x.get("/Width", 0)) * int(x.get("/Height", 0))
            for x in (o.get_object() for o in xobjects.values())
            if x.get("/Subtype") == "/Image"
        ]
    except (AttributeError, TypeError, ValueError, PyPdfError):
        return 0
    return max(sizes, default=0)


def pdf_to_text(path: Path, ocr: bool = True) -> str | None:
    """Each page's text layer, or its OCR where the page is a scan and OCR reads more."""
    try:
        reader = PdfReader(str(path))
        pages = [(p.extract_text() or "") for p in reader.pages]
    except (OSError, PyPdfError):
        return None

    def chars(text: str) -> int:
        return sum(not c.isspace() for c in text)

    layer = [chars(page) for page in pages]
    thin = [i for i, n in enumerate(layer) if n < OCR_MAX_LAYER_CHARS] if ocr else []
    short = [i for i, n in enumerate(layer) if OCR_MAX_LAYER_CHARS <= n < OCR_MAX_SCAN_LAYER_CHARS] if ocr else []
    thin = sorted(thin + [i for i in short if _largest_image(reader.pages[i]) >= OCR_SCAN_PIXELS])
    for i, read in zip(thin, _ocr_pages(path, [i + 1 for i in thin]) if thin else [], strict=True):
        if chars(read) > (layer[i] if layer[i] < OCR_MAX_LAYER_CHARS else OCR_SCAN_GAIN * layer[i] - 1):
            pages[i] = read
    text = re.sub(r"[ \t]+", " ", "\n\n".join(pages))
    return re.sub(r"\n{3,}", "\n\n", text).strip() or None


def _html_to_text(doc: str) -> str:
    text = re.sub(
        r"<(script|style|head)\b.*?</\1>|<ix:header\b.*?</ix:header>|<(TYPE|SEQUENCE|FILENAME|DESCRIPTION)>[^<\n]*",
        "",
        doc,
        flags=re.I | re.S,
    )
    text = re.sub(r"<(br|/p|/div|/tr|/h\d|/li|/table)\b[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"</t[dh]>", " \t ", text, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_index(room: Path, out: Path, log: Callable[[str], None] = print) -> None:
    """Indexes every document under `room` into `out`, rebuilding it from scratch."""
    out.unlink(missing_ok=True)
    db = sqlite3.connect(out)
    db.executescript(SCHEMA)
    for folder in sorted(p for p in room.iterdir() if p.is_dir()):
        meta = folder / "_filing.json"
        types = (
            {d["document"]: d.get("type") for d in json.loads(meta.read_text()).get("documents", [])}
            if meta.is_file()
            else {}
        )
        for file in sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("_")):
            kind = KIND.get(file.suffix.lower().lstrip("."), "other")
            if kind == "pdf":
                try:
                    text = pdf_to_text(file)
                except NoOcr as e:
                    log(f"warning: {e}; its scanned pages are indexed without text")
                    text = pdf_to_text(file, ocr=False)
            elif kind in ("html", "text"):
                raw = file.read_text(errors="replace")
                text = _html_to_text(raw) if kind == "html" else raw
            else:
                text = None
            doc_id = db.execute(
                "INSERT INTO documents (path, name, kind, doc_type, title, text, text_length) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    f"{folder.name}/{file.name}",
                    file.name,
                    kind,
                    types.get(file.name),
                    text and _guess_title(text),
                    text,
                    len(text or ""),
                ),
            ).lastrowid
            if text:
                db.executemany(
                    "INSERT INTO chunks (text, doc_id, start) VALUES (?, ?, ?)",
                    ((text[i : i + CHUNK], doc_id, i) for i in range(0, len(text), CHUNK - OVERLAP)),
                )
        log(f"indexed {folder.name}")
    db.execute("INSERT INTO chunks(chunks) VALUES('optimize')")
    db.commit()


def _term(token: str) -> str:
    parts = re.findall(r"\w+", token)
    if not parts:
        return ""
    return f'"{" ".join(parts)}"' + ("*" if token.endswith("*") else "")


def to_fts_query(q: str) -> str:
    """Free text as a valid FTS5 query: quoted phrases, OR/AND/NOT between terms and prefix* are kept."""
    out: list[str] = []
    for token in re.findall(r'"[^"]+"|\S+', q):
        if _OP.match(token):
            if out and not _OP.match(out[-1]):
                out.append(token)
        elif token.startswith('"') and token.endswith('"') and len(token) > 2:
            terms = [t.replace('"', "") for t in map(_term, token[1:-1].split()) if t]
            if terms:
                out.append(f'"{" ".join(t.rstrip("*") for t in terms)}"' + ("*" if terms[-1].endswith("*") else ""))
        elif term := _term(token):
            out.append(term)
    while out and _OP.match(out[-1]):
        out.pop()
    return " ".join(out)


def _doc(db: sqlite3.Connection, path: str) -> sqlite3.Row:
    row = db.execute("SELECT id, kind, text_length FROM documents WHERE path = ?", (path.strip("/"),)).fetchone()
    if not row:
        raise NotFound(f"no document {path!r}; use the path exactly as list_documents shows it")
    return row


def list_documents(db: sqlite3.Connection, prefix: str | None = None) -> str:
    rows = db.execute("SELECT path, kind, doc_type, text_length, title FROM documents ORDER BY path").fetchall()
    out = []
    for r in rows:
        if prefix and not r["path"].startswith(prefix):
            continue
        size = f"{r['text_length']:,} chars" if r["text_length"] else f"{r['kind']}, no text"
        out.append(f"{r['path']}  [{r['doc_type'] or r['kind']}, {size}]  {r['title'] or ''}".rstrip())
    return "\n".join(out) or "No documents."


def search_documents(
    db: sqlite3.Connection, q: str, path: str | None = None, regex: bool = False, max_results: int = 20
) -> str:
    max_results = max(1, min(max_results, 100))
    only = _doc(db, path)["id"] if path else None
    hits = []
    if regex:
        try:
            pattern = _regex.compile(q, _regex.I)
        except _regex.error as e:
            raise ValueError(f"invalid regular expression: {e}") from e
        deadline = time.monotonic() + REGEX_SECONDS
        sql = "SELECT id, path, text FROM documents WHERE text IS NOT NULL" + (" AND id = ?" if only else "")
        try:
            for r in db.execute(sql, (only,) if only else ()):
                if time.monotonic() > deadline:
                    raise TimeoutError
                for m in pattern.finditer(r["text"], timeout=max(deadline - time.monotonic(), 0.001)):
                    s = r["text"][max(0, m.start() - 120) : m.end() + 120]
                    hits.append(f"{r['path']} @ {m.start()}\n    {' '.join(s.split())}")
                    if len(hits) >= max_results:
                        break
                if len(hits) >= max_results:
                    break
        except TimeoutError:
            raise ValueError(
                f"the regular expression ran for over {REGEX_SECONDS} s; simplify it or use full-text search"
            ) from None
    elif fts := to_fts_query(q):
        rows = db.execute(
            """SELECT d.id, d.path, c.start AS offset, snippet(chunks, 0, '«', '»', ' … ', 24) AS snippet
               FROM chunks c JOIN documents d ON d.id = c.doc_id
               WHERE chunks MATCH ? ORDER BY bm25(chunks) LIMIT ?""",
            (fts, 500 if only else max_results),
        )
        for h in rows:
            if only and h["id"] != only:
                continue
            hits.append(f"{h['path']} @ {h['offset']}\n    {' '.join(h['snippet'].split())}")
            if len(hits) >= max_results:
                break
    return "\n\n".join(hits) or "No matches."


def read_document(db: sqlite3.Connection, path: str, offset: int = 0, max_chars: int = DEFAULT_READ_CHARS) -> str:
    d = _doc(db, path)
    if not d["text_length"]:
        raise NotFound(f"{path} is a {d['kind']} with no extracted text")
    offset, max_chars = max(offset, 0), max(1, min(max_chars, MAX_READ_CHARS))
    (text,) = db.execute(
        "SELECT substr(text, ?, ?) FROM documents WHERE id = ?", (offset + 1, max_chars, d["id"])
    ).fetchone()
    end = offset + len(text)
    more = (
        f"\n[cut at {end:,} of {d['text_length']:,} characters: continue with offset={end}]"
        if offset + max_chars < d["text_length"]
        else ""
    )
    return f"[{path} · characters {offset:,}–{end:,} of {d['text_length']:,}]\n{text}{more}"
