"""Multi-file module loader for Lane `import` statements."""

from __future__ import annotations

from pathlib import Path

from .ast_nodes import ConstDecl, ExternFnDecl, FnDecl, Program, Span, StructDecl, UnionDecl
from .parser import parse_source


class ImportError_(Exception):
    def __init__(self, msg: str, span: Span | None = None) -> None:
        prefix = f"{span}: " if span is not None else ""
        super().__init__(f"{prefix}import error: {msg}")
        self.msg = msg
        self.span = span


def load_program_from_file(
    entry_path: Path,
    sources_out: dict[str, str] | None = None,
) -> Program:
    """Recursively load entry_path and all transitively imported .lane modules."""
    visited: set[Path] = set()
    visiting: list[Path] = []
    merged_structs: list[StructDecl] = []
    merged_unions: list[UnionDecl] = []
    merged_consts: list[ConstDecl] = []
    merged_externs: list[ExternFnDecl] = []
    seen_extern_names: set[str] = set()
    merged_fns: list[FnDecl] = []

    def display_path(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(Path.cwd().resolve()))
        except ValueError:
            return str(p)

    def visit(path: Path, import_span: Span | None = None) -> None:
        resolved = path.resolve()
        if resolved in visiting:
            cycle = " -> ".join(p.name for p in visiting + [resolved])
            raise ImportError_(f"circular import detected: {cycle}", import_span)
        if resolved in visited:
            return
        if not resolved.exists():
            raise ImportError_(f"imported file not found: {path}", import_span)

        visiting.append(resolved)
        disp = display_path(resolved)
        source = resolved.read_text(encoding="utf-8")
        if sources_out is not None:
            sources_out[disp] = source
            sources_out[str(resolved)] = source
        prog = parse_source(source, filename=disp)

        for imp in prog.imports:
            target = resolved.parent / imp.path
            visit(target, imp.span)

        visiting.pop()
        visited.add(resolved)

        merged_structs.extend(prog.structs)
        merged_unions.extend(prog.unions)
        merged_consts.extend(prog.consts)
        for ex in prog.extern_fns:
            if ex.name not in seen_extern_names:
                seen_extern_names.add(ex.name)
                merged_externs.append(ex)
        merged_fns.extend(prog.fns)

    visit(entry_path)
    return Program(
        imports=[],
        structs=merged_structs,
        unions=merged_unions,
        consts=merged_consts,
        extern_fns=merged_externs,
        fns=merged_fns,
    )
