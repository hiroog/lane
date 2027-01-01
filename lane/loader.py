"""Multi-file module loader for Lane `import` statements, `std/` search path, and `@cfg` filtering."""

from __future__ import annotations

from pathlib import Path

from .ast_nodes import Attr, ConstDecl, EnumDecl, ExternFnDecl, FnDecl, Program, Span, StructDecl, UnionDecl
from .parser import ParseError, parse_source
from .types import GPU_TARGETS


STD_ROOT = Path(__file__).resolve().parent.parent / "std"

KNOWN_CFG_PREDICATES = {
    "windows",
    "linux",
    "macos",
    "darwin",
    "posix",
    "wasm",
    "x86_64",
    "aarch64",
    "arm64",
    "wasm32",
    "wasm64",
    "gpu",
    "nvptx",
    "amdgpu",
}


class ImportError_(Exception):
    def __init__(self, msg: str, span: Span | None = None) -> None:
        prefix = f"{span}: " if span is not None else ""
        super().__init__(f"{prefix}import error: {msg}")
        self.msg = msg
        self.span = span


def matches_cfg_predicate(pred: str, target_triple: str, span: Span | None = None) -> bool:
    if pred not in KNOWN_CFG_PREDICATES:
        known = ", ".join(sorted(KNOWN_CFG_PREDICATES))
        raise ParseError(f"unknown @cfg predicate '{pred}' (expected one of: {known})", span or Span(1, 1))
    tl = target_triple.lower()
    if pred == "windows":
        return "windows" in tl
    if pred == "linux":
        return "linux" in tl
    if pred in ("macos", "darwin"):
        return "darwin" in tl or "apple" in tl or "macos" in tl
    if pred == "posix":
        return "linux" in tl or "darwin" in tl or "apple" in tl or "freebsd" in tl or "unix" in tl
    if pred == "wasm":
        return tl.startswith("wasm")
    if pred == "x86_64":
        return tl.startswith(("x86_64", "amd64"))
    if pred in ("aarch64", "arm64"):
        return tl.startswith(("aarch64", "arm64"))
    if pred == "gpu":
        return tl.startswith(GPU_TARGETS)
    if pred == "nvptx":
        return tl.startswith("nvptx")
    if pred == "amdgpu":
        return tl.startswith("amdgcn")
    if pred == "wasm32":
        return tl.startswith("wasm32")
    if pred == "wasm64":
        return tl.startswith("wasm64")
    return False


def attrs_match_cfg(attrs: list[Attr], target_triple: str) -> bool:
    for a in attrs:
        if a.name == "cfg":
            if not matches_cfg_predicate(a.arg or "", target_triple, a.span):
                return False
    return True


def filter_program_cfg(prog: Program, target_triple: str) -> Program:
    return Program(
        imports=[d for d in prog.imports if attrs_match_cfg(d.attrs, target_triple)],
        structs=[d for d in prog.structs if attrs_match_cfg(d.attrs, target_triple)],
        unions=[d for d in prog.unions if attrs_match_cfg(d.attrs, target_triple)],
        enums=[d for d in prog.enums if attrs_match_cfg(d.attrs, target_triple)],
        consts=[d for d in prog.consts if attrs_match_cfg(d.attrs, target_triple)],
        extern_fns=[d for d in prog.extern_fns if attrs_match_cfg(d.attrs, target_triple)],
        fns=[d for d in prog.fns if attrs_match_cfg(d.attrs, target_triple)],
    )


def resolve_import_path(imp_path: str, current_dir: Path, search_dirs: list[Path] | None = None) -> Path:
    norm = imp_path.replace("\\", "/")
    if norm.startswith("std/"):
        rel = norm[4:]
        if not rel.endswith(".lane"):
            rel += ".lane"
        cand = STD_ROOT / rel
        if cand.exists():
            return cand
        return cand

    rel_target = current_dir / imp_path
    if rel_target.exists() or imp_path.endswith(".lane"):
        if rel_target.exists():
            return rel_target
    else:
        rel_with_ext = current_dir / (imp_path + ".lane")
        if rel_with_ext.exists():
            return rel_with_ext

    for sdir in search_dirs or []:
        cand = sdir / imp_path
        if cand.exists():
            return cand
        if not imp_path.endswith(".lane"):
            cand_ext = sdir / (imp_path + ".lane")
            if cand_ext.exists():
                return cand_ext

    return rel_target


def load_program_from_file(
    entry_path: Path,
    sources_out: dict[str, str] | None = None,
    target_triple: str | None = None,
    search_dirs: list[Path] | None = None,
) -> Program:
    """Recursively load entry_path and all transitively imported .lane modules."""
    from .codegen import host_target_triple

    eff_target = target_triple or host_target_triple()
    visited: set[Path] = set()
    visiting: list[Path] = []
    merged_structs: list[StructDecl] = []
    merged_unions: list[UnionDecl] = []
    merged_enums: list[EnumDecl] = []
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
        prog = filter_program_cfg(parse_source(source, filename=disp), eff_target)

        for imp in prog.imports:
            target = resolve_import_path(imp.path, resolved.parent, search_dirs=search_dirs)
            visit(target, imp.span)

        visiting.pop()
        visited.add(resolved)

        merged_structs.extend(prog.structs)
        merged_unions.extend(prog.unions)
        merged_enums.extend(prog.enums)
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
        enums=merged_enums,
        consts=merged_consts,
        extern_fns=merged_externs,
        fns=merged_fns,
    )
