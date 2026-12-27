"""Human- and AI-friendly compiler diagnostics (caret snippets + JSON error format)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .ast_nodes import Span


C_TYPE_HINTS: dict[str, str] = {
    "int": "i32",
    "float": "f32",
    "double": "f64",
    "char": "u8",
    "size_t": "u64",
    "uint32_t": "u32",
    "uint64_t": "u64",
    "int32_t": "i32",
    "int64_t": "i64",
    "NULL": "null",
}

UNKNOWN_NAME_RE = re.compile(r"unknown (?:identifier|type)\s+'([^']+)'")


def classify_error(err: Exception) -> tuple[str, str, Span | None]:
    cls = type(err).__name__
    kind_map = {
        "LexError": "lex",
        "ParseError": "parse",
        "ImportError_": "import",
        "TypeError_": "type",
        "CompileError": "backend",
    }
    kind = kind_map.get(cls, "error")
    msg = getattr(err, "msg", None) or str(err)
    span = getattr(err, "span", None)
    return kind, msg, span


def infer_hint(kind: str, msg: str) -> str | None:
    low = msg.lower()
    if kind == "type":
        m = UNKNOWN_NAME_RE.search(msg)
        if m and m.group(1) in C_TYPE_HINTS:
            return f"in Lane, use '{C_TYPE_HINTS[m.group(1)]}' instead of '{m.group(1)}'"
        if "cannot assign" in low and "immutable" in low:
            return "declare mutable bindings with 'var' instead of 'let'"
        if (
            "type mismatch" in low
            or "must match" in low
            or "incompatible type" in low
            or "cannot assign" in low
            or "return type mismatch" in low
            or "binary" in low
        ):
            return "use explicit cast(expr, T) or bitcast(expr, T) — Lane has no implicit conversions"
        if "const pointer" in low or "through *const" in low:
            return "remove 'const' from the pointer type (*T) if mutation is intended"
    elif kind == "parse":
        if "expected semi" in low or "expected ';'" in low:
            return "statements in Lane must terminate with ';'"
        if "expected colon" in low:
            return "explicit type annotations use 'let name: Type = expr;'"
    elif kind == "import":
        if "not found" in low:
            return "import paths are resolved relative to the importing .lane file"
    return None


def _lookup_source_line(span: Span | None, sources: dict[str, str] | None) -> str | None:
    if span is None or span.line < 1:
        return None
    text: str | None = None
    if sources:
        if span.file and span.file in sources:
            text = sources[span.file]
        elif len(sources) == 1:
            text = next(iter(sources.values()))
    if text is None and span.file:
        p = Path(span.file)
        if p.is_file():
            try:
                text = p.read_text(encoding="utf-8")
            except OSError:
                text = None
    if text is None:
        return None
    lines = text.splitlines()
    if 1 <= span.line <= len(lines):
        return lines[span.line - 1]
    return None


def build_diagnostic_dict(err: Exception, sources: dict[str, str] | None = None) -> dict[str, Any]:
    kind, msg, span = classify_error(err)
    src_line = _lookup_source_line(span, sources)
    hint = infer_hint(kind, msg)
    err_obj: dict[str, Any] = {
        "kind": kind,
        "message": msg,
        "file": span.file if span is not None and span.file else None,
        "line": span.line if span is not None else None,
        "col": span.col if span is not None else None,
        "source_line": src_line,
        "hint": hint,
    }
    return {"ok": False, "error": err_obj}


def format_diagnostic_text(err: Exception, sources: dict[str, str] | None = None) -> str:
    d = build_diagnostic_dict(err, sources)["error"]
    kind = d["kind"]
    msg = d["message"]
    out: list[str] = [f"error[{kind}]: {msg}"]
    if d["line"] is not None:
        loc_file = d["file"] or "<input>"
        out.append(f"  --> {loc_file}:{d['line']}:{d['col']}")
        if d["source_line"] is not None:
            lnum = str(d["line"])
            pad = " " * len(lnum)
            col = max(1, int(d["col"] or 1))
            src_line = d["source_line"]
            # Preserve leading tabs visually as single spaces for caret alignment
            display_line = src_line.replace("\t", " ")
            caret = " " * (col - 1) + "^"
            out.append(f"  {pad} |")
            out.append(f"  {lnum} | {display_line}")
            out.append(f"  {pad} | {caret}")
    if d["hint"]:
        out.append(f"  = hint: {d['hint']}")
    return "\n".join(out)


def format_diagnostic_json(err: Exception, sources: dict[str, str] | None = None) -> str:
    return json.dumps(build_diagnostic_dict(err, sources), indent=2)
