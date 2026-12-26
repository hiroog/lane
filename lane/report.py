"""AI-friendly compiler feedback report generator (--report=json)."""

from __future__ import annotations

import re
from typing import Any

from .checker import CheckedProgram


FUNC_START_RE = re.compile(r"^([A-Za-z_.$][\w.$]*):\s*(?:#.*)?$")
SUB_RSP_RE = re.compile(r"\bsubq\s+\$(\d+),\s*%rsp\b")
SPILL_COMMENT_RE = re.compile(r"#\s*\d+-byte\s+(?:Folded\s+)?(?:Spill|Reload)", re.IGNORECASE)
SIMD_MNEMONIC_RE = re.compile(
    r"^(?:v?(?:mov[au]p[sd]|movnt[dp]s|movdqa|movdqu|movss|movsd|movmsk|broadcast|fmadd|fmsub|fnmadd|fnmsub|"
    r"addp[sd]|subp[sd]|mulp[sd]|divp[sd]|sqrtp[sd]|rsqrt|rcp|maxp[sd]|minp[sd]|shufp[sd]|perm|blend|gather|ptest|"
    r"padd|psub|pmul|pxor|por|pand|pshuf|cmpp[sd]|cmp[a-z]+p[sd]|xorps|xorpd|andps|orps|andnps|zeroupper|"
    r"p?compress|p?expand)|k(?:mov|and|or|xor|not|test|ortest)[bwdq]?$)"
)
FMA_MNEMONIC_RE = re.compile(r"^v?f(?:n)?m(?:add|sub)\d*p?[sd]$")
BRANCH_MNEMONIC_RE = re.compile(r"^j[a-z]+$")
CALL_MNEMONIC_RE = re.compile(r"^call[ql]?$")


def parse_x86_asm_functions(asm_text: str) -> dict[str, dict[str, Any]]:
    """Parse clang-generated AT&T x86_64 assembly into per-function performance metrics."""
    results: dict[str, dict[str, Any]] = {}
    current_fn: str | None = None
    in_text = False
    asm_lines: list[str] = []

    def finalize() -> None:
        nonlocal current_fn, asm_lines
        if current_fn is None:
            return
        inst_count = 0
        simd_count = 0
        fma_count = 0
        branch_count = 0
        call_count = 0
        spill_count = 0
        stack_bytes = 0

        for raw in asm_lines:
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("."):
                continue
            if SPILL_COMMENT_RE.search(line):
                spill_count += 1
            m_sub = SUB_RSP_RE.search(line)
            if m_sub:
                stack_bytes += int(m_sub.group(1))
            # Strip trailing comment to inspect mnemonic
            code_part = line.split("#", 1)[0].strip()
            if not code_part:
                continue
            mnemonic = code_part.split()[0].lower()
            inst_count += 1
            if SIMD_MNEMONIC_RE.match(mnemonic):
                simd_count += 1
            if FMA_MNEMONIC_RE.match(mnemonic):
                fma_count += 1
            if BRANCH_MNEMONIC_RE.match(mnemonic):
                branch_count += 1
            if CALL_MNEMONIC_RE.match(mnemonic):
                call_count += 1

        results[current_fn] = {
            "instruction_count": inst_count,
            "simd_instruction_count": simd_count,
            "simd_ratio": round(simd_count / inst_count, 3) if inst_count > 0 else 0.0,
            "fma_instruction_count": fma_count,
            "branch_count": branch_count,
            "call_count": call_count,
            "stack_frame_bytes": stack_bytes,
            "register_spills_and_reloads": spill_count,
            "assembly": [l.rstrip() for l in asm_lines if l.strip()],
        }
        current_fn = None
        asm_lines = []

    for raw in asm_text.splitlines():
        stripped = raw.strip()
        if stripped.startswith(".text") or (stripped.startswith(".section") and ".text" in stripped):
            in_text = True
            continue
        if stripped.startswith(".section") and ".text" not in stripped:
            finalize()
            in_text = False
            continue
        if not in_text:
            continue
        if (
            stripped.startswith((".size", ".Lfunc_end", ".seh_endproc", ".def"))
            or "# -- End function" in stripped
        ):
            finalize()
            continue
        if not raw.startswith(("\t", " ")):
            m = FUNC_START_RE.match(stripped)
            if m and not m.group(1).startswith("."):
                finalize()
                current_fn = m.group(1)
                asm_lines = []
                continue
        if current_fn is not None:
            if stripped.startswith((".cfi_", ".seh_", ".p2align", ".globl", ".type", ".def", ".scl", ".endef", ".cv_")):
                continue
            asm_lines.append(raw)

    finalize()
    return results


def build_report(
    checked: CheckedProgram,
    source_path: str,
    asm_text: str | None = None,
    timings_ms: dict[str, float] | None = None,
    backend_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    structs_out: list[dict[str, Any]] = []
    for st in checked.structs.values():
        structs_out.append(
            {
                "name": st.name,
                "size_bytes": st.total_size,
                "align_bytes": st.alignment,
                "total_padding_bytes": st.total_padding(),
                "tail_padding_bytes": st.tail_padding,
                "fields": [
                    {
                        "name": f.name,
                        "type": f.ty.pretty(),
                        "offset": f.offset,
                        "size_bytes": f.size,
                        "padding_before": f.padding_before,
                    }
                    for f in st.fields
                ],
            }
        )

    asm_metrics = parse_x86_asm_functions(asm_text) if asm_text is not None else {}

    fns_out: list[dict[str, Any]] = []
    for fn in checked.program.fns:
        sig = checked.fn_sigs[fn.name]
        entry: dict[str, Any] = {
            "name": sig.name,
            "calling_convention": sig.cc,
            "inline": sig.inline_mode or "default",
            "hotness": sig.hotness or "normal",
            "fastmath": sig.fastmath,
            "params": [
                {
                    "name": pname,
                    "type": pty.pretty(),
                    "noalias": (not pty.is_alias) if hasattr(pty, "is_alias") else False,
                }
                for pname, pty in sig.params
            ],
            "return_type": sig.ret.pretty(),
        }
        if sig.name in asm_metrics:
            entry["codegen"] = asm_metrics[sig.name]
        fns_out.append(entry)

    unions_out: list[dict[str, Any]] = []
    for ut in checked.unions.values():
        unions_out.append(
            {
                "name": ut.name,
                "size_bytes": ut.total_size,
                "align_bytes": ut.alignment,
                "fields": [
                    {
                        "name": f.name,
                        "type": f.ty.pretty(),
                        "offset": f.offset,
                        "size_bytes": f.size,
                    }
                    for f in ut.fields
                ],
            }
        )

    return {
        "compiler": "lane 0.5.0",
        "source": source_path,
        "backend": backend_info or {},
        "timings_ms": timings_ms or {},
        "structs": structs_out,
        "unions": unions_out,
        "functions": fns_out,
    }
