"""AI-friendly compiler feedback report generator (--report=json)."""

from __future__ import annotations

import re
from typing import Any

from .checker import CheckedProgram


FUNC_START_RE = re.compile(r"^([A-Za-z_.$][\w.$]*):\s*(?:(?:#|//).*)?$")
BB_LABEL_RE = re.compile(r"^(\.?LBB\d+_\d+):")
SUB_RSP_RE = re.compile(r"\bsubq\s+\$(\d+),\s*%rsp\b")
ARM64_SUB_SP_RE = re.compile(r"\bsub\s+sp,\s*sp,\s*#(\d+)\b")
SPILL_COMMENT_RE = re.compile(r"(?:#|//)\s*\d+-byte\s+(?:Folded\s+)?(?:Spill|Reload)", re.IGNORECASE)
SIMD_MNEMONIC_RE = re.compile(
    r"^(?:v?(?:mov[au]p[sd]|movnt[dp]s|movdqa|movdqu|movss|movsd|movsh|movmsk|broadcast|fmadd|fmsub|fnmadd|fnmsub|"
    r"dpbf16ps|addp[sdh]|subp[sdh]|mulp[sdh]|divp[sdh]|sqrtp[sdh]|rsqrt|rcp|maxp[sdh]|minp[sdh]|shufp[sd]|perm|blend|gather|scatter|ptest|"
    r"padd|psub|pmul|pxor|por|pand|pshuf|cmpp[sdh]|cmp[a-z]+p[sdh]|cvt[a-z0-9]+|xorps|xorpd|andps|orps|andnps|zeroupper|"
    r"p?compress|p?expand)|k(?:mov|and|or|xor|not|test|ortest)[bwdq]?$)"
)
FMA_MNEMONIC_RE = re.compile(r"^(?:v?f(?:n)?m(?:add|sub)\d*p?[sdh]|vdpbf16ps)$")
BRANCH_MNEMONIC_RE = re.compile(r"^j[a-z]+$")
CALL_MNEMONIC_RE = re.compile(r"^call[ql]?$")
X86_ZMM_RE = re.compile(r"%zmm(\d+)\b")
X86_YMM_RE = re.compile(r"%ymm(\d+)\b")
X86_XMM_RE = re.compile(r"%xmm(\d+)\b")
X86_K_RE = re.compile(r"%k([0-7])\b")
X86_MEM_OP_RE = re.compile(r"\([^)]*%[a-z0-9]+")

ARM64_VEC_REG_RE = re.compile(r"\b(?:v(\d+)\.[0-9]+[bhsd]|q(\d+))\b")
ARM64_MEM_MNEMONIC_RE = re.compile(r"^(?:ld|st)[a-z0-9]*$")
ARM64_SIMD_MNEMONIC_RE = re.compile(
    r"^(?:fmla|fmls|fmadd|fmsub|fnmadd|fnmsub|bfdot|bfmmla|fadd|fsub|fmul|fdiv|fsqrt|frsqrte|frsqrts|frecpe|frecps|"
    r"fabs|fneg|fmax|fmin|fmaxnm|fminnm|fcm[a-z]+|cm[a-z]+|bsl|bit|bif|dup|movi|mvni|uzp\d|zip\d|trn\d|"
    r"ext|tbl|tbx|ins|umov|smov|addv|smaxv|sminv|umaxv|uminv|fmaxv|fminv|fmaxnmv|fminnmv|fcvtz[su]|"
    r"[su]cvtf|bfcvt[a-z]*|cnt|ld[1-4]r?|st[1-4]|and|orr|eor|bic|orn|not|add|sub|mul|shl|sshr|ushr|shrn|mov|ldr|str|ldp|stp)$"
)
ARM64_FMA_MNEMONIC_RE = re.compile(r"^(?:fmla|fmls|fmadd|fmsub|fnmadd|fnmsub|bfdot|bfmmla)$")
ARM64_BRANCH_MNEMONIC_RE = re.compile(r"^(?:b(?:\.[a-z]+)?|cbz|cbnz|tbz|tbnz)$")
ARM64_CALL_MNEMONIC_RE = re.compile(r"^(?:bl|blr)$")

WASM_SIMD_MNEMONIC_RE = re.compile(r"^(?:v128|f32x4|f64x2|i32x4|i64x2|i16x8|i8x16)\.")
WASM_FMA_MNEMONIC_RE = re.compile(r"^f(?:32x4|64x2)\.relaxed_n?madd$")
WASM_BRANCH_MNEMONIC_RE = re.compile(r"^(?:br|br_if|br_table)$")
WASM_CALL_MNEMONIC_RE = re.compile(r"^(?:call|call_indirect|return_call|return_call_indirect)$")


def _analyze_natural_loops(
    label_pos: dict[str, int],
    back_edges: list[tuple[str, int, int]],
    line_stats: list[tuple[int, int, int, int, int, int, int]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Build per-loop codegen metrics from backward branch spans.

    line_stats[idx] = (is_inst, is_simd, is_fma, is_mem, is_branch, is_call, is_spill)
    Returns (loops_list, total_loop_spills, innermost_loop_spills).
    """
    if not back_edges:
        return [], 0, 0

    # Merge multiple back-edges sharing the same loop header label
    merged: dict[str, tuple[int, int]] = {}
    for hdr, h_idx, latch_idx in back_edges:
        if hdr in merged:
            prev_h, prev_l = merged[hdr]
            merged[hdr] = (min(prev_h, h_idx), max(prev_l, latch_idx))
        else:
            merged[hdr] = (h_idx, latch_idx)

    spans = [(hdr, h_idx, l_idx) for hdr, (h_idx, l_idx) in merged.items()]
    in_any_loop: set[int] = set()
    loops_out: list[dict[str, Any]] = []

    for hdr, h_idx, l_idx in spans:
        depth = 1
        for o_hdr, oh, ol in spans:
            if o_hdr != hdr and oh <= h_idx and ol >= l_idx:
                depth += 1
        inst_c = simd_c = fma_c = mem_c = br_c = call_c = sp_c = 0
        for idx in range(h_idx, min(l_idx + 1, len(line_stats))):
            in_any_loop.add(idx)
            a, b, c, d, e, f, g = line_stats[idx]
            inst_c += a
            simd_c += b
            fma_c += c
            mem_c += d
            br_c += e
            call_c += f
            sp_c += g
        loops_out.append(
            {
                "header": hdr,
                "depth": depth,
                "instruction_count": inst_c,
                "simd_instruction_count": simd_c,
                "fma_instruction_count": fma_c,
                "mem_instruction_count": mem_c,
                "branch_count": br_c,
                "call_count": call_c,
                "spills_and_reloads": sp_c,
            }
        )

    total_loop_spills = sum(line_stats[idx][6] for idx in in_any_loop)
    max_depth = max(lp["depth"] for lp in loops_out)
    innermost_loop_spills = max(
        (lp["spills_and_reloads"] for lp in loops_out if lp["depth"] == max_depth),
        default=0,
    )
    loops_out.sort(key=lambda lp: (-lp["depth"], label_pos.get(lp["header"], 0)))
    return loops_out, total_loop_spills, innermost_loop_spills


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
        mem_count = 0
        branch_count = 0
        call_count = 0
        spill_count = 0
        stack_bytes = 0
        zmm_regs: set[str] = set()
        ymm_regs: set[str] = set()
        xmm_regs: set[str] = set()
        k_regs: set[str] = set()

        label_pos: dict[str, int] = {}
        back_edges: list[tuple[str, int, int]] = []
        line_stats: list[tuple[int, int, int, int, int, int, int]] = []

        for idx, raw in enumerate(asm_lines):
            line = raw.strip()
            m_lbl = BB_LABEL_RE.match(line)
            if m_lbl:
                label_pos[m_lbl.group(1)] = idx
                line_stats.append((0, 0, 0, 0, 0, 0, 0))
                continue
            if not line or line.startswith("#") or line.startswith("."):
                line_stats.append((0, 0, 0, 0, 0, 0, 0))
                continue
            is_spill = 1 if SPILL_COMMENT_RE.search(line) else 0
            spill_count += is_spill
            m_sub = SUB_RSP_RE.search(line)
            if m_sub:
                stack_bytes += int(m_sub.group(1))
            # Strip trailing comment to inspect mnemonic & operands
            code_part = line.split("#", 1)[0].strip()
            if not code_part:
                line_stats.append((0, 0, 0, 0, 0, 0, is_spill))
                continue
            parts = code_part.split()
            mnemonic = parts[0].lower()
            inst_count += 1
            is_simd = 1 if SIMD_MNEMONIC_RE.match(mnemonic) else 0
            is_fma = 1 if FMA_MNEMONIC_RE.match(mnemonic) else 0
            is_br = 1 if BRANCH_MNEMONIC_RE.match(mnemonic) else 0
            is_call = 1 if CALL_MNEMONIC_RE.match(mnemonic) else 0
            is_mem = 1 if (not mnemonic.startswith("lea") and X86_MEM_OP_RE.search(code_part)) else 0

            simd_count += is_simd
            fma_count += is_fma
            mem_count += is_mem
            branch_count += is_br
            call_count += is_call

            zmm_regs.update(X86_ZMM_RE.findall(code_part))
            ymm_regs.update(X86_YMM_RE.findall(code_part))
            xmm_regs.update(X86_XMM_RE.findall(code_part))
            k_regs.update(X86_K_RE.findall(code_part))

            if is_br and len(parts) >= 2:
                tgt = parts[-1].rstrip(",")
                if tgt in label_pos and label_pos[tgt] <= idx:
                    back_edges.append((tgt, label_pos[tgt], idx))

            line_stats.append((1, is_simd, is_fma, is_mem, is_br, is_call, is_spill))

        loops_out, loop_spills, inner_spills = _analyze_natural_loops(label_pos, back_edges, line_stats)
        simd_alu = max(0, simd_count - fma_count)
        other_cnt = max(0, inst_count - fma_count - simd_alu - branch_count - call_count)

        results[current_fn] = {
            "instruction_count": inst_count,
            "simd_instruction_count": simd_count,
            "simd_ratio": round(simd_count / inst_count, 3) if inst_count > 0 else 0.0,
            "fma_instruction_count": fma_count,
            "mem_instruction_count": mem_count,
            "branch_count": branch_count,
            "call_count": call_count,
            "stack_frame_bytes": stack_bytes,
            "register_spills_and_reloads": spill_count,
            "loop_count": len(loops_out),
            "loop_spills_and_reloads": loop_spills,
            "innermost_loop_spills": inner_spills,
            "loops": loops_out,
            "registers": {
                "zmm": len(zmm_regs),
                "ymm": len(ymm_regs),
                "xmm": len(xmm_regs),
                "k_mask": len(k_regs),
            },
            "instruction_mix": {
                "fma": fma_count,
                "simd_alu": simd_alu,
                "mem": mem_count,
                "branch": branch_count,
                "call": call_count,
                "other": other_cnt,
            },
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


def parse_aarch64_asm_functions(asm_text: str) -> dict[str, dict[str, Any]]:
    """Parse clang-generated AArch64 (ARM64 NEON) assembly into per-function performance metrics."""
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
        mem_count = 0
        branch_count = 0
        call_count = 0
        spill_count = 0
        stack_bytes = 0
        vec_regs: set[str] = set()
        label_pos: dict[str, int] = {}
        back_edges: list[tuple[str, int, int]] = []
        line_stats: list[tuple[int, int, int, int, int, int, int]] = []

        for idx, raw in enumerate(asm_lines):
            line = raw.strip()
            m_lbl = BB_LABEL_RE.match(line)
            if m_lbl:
                label_pos[m_lbl.group(1)] = idx
                line_stats.append((0, 0, 0, 0, 0, 0, 0))
                continue
            if not line or line.startswith(("//", "#", ".")):
                line_stats.append((0, 0, 0, 0, 0, 0, 0))
                continue
            is_spill = 1 if SPILL_COMMENT_RE.search(line) else 0
            spill_count += is_spill
            code_part = line.split("//", 1)[0].strip()
            if not code_part:
                line_stats.append((0, 0, 0, 0, 0, 0, is_spill))
                continue
            m_sub = ARM64_SUB_SP_RE.search(code_part)
            if m_sub:
                stack_bytes += int(m_sub.group(1))
            parts = code_part.split()
            mnemonic = parts[0].lower()
            inst_count += 1
            v_matches = ARM64_VEC_REG_RE.findall(code_part)
            for a_reg, q_reg in v_matches:
                vec_regs.add(a_reg or q_reg)
            is_simd = 1 if (v_matches and ARM64_SIMD_MNEMONIC_RE.match(mnemonic)) else 0
            is_fma = 1 if ARM64_FMA_MNEMONIC_RE.match(mnemonic) else 0
            is_mem = 1 if ARM64_MEM_MNEMONIC_RE.match(mnemonic) else 0
            is_br = 1 if ARM64_BRANCH_MNEMONIC_RE.match(mnemonic) else 0
            is_call = 1 if ARM64_CALL_MNEMONIC_RE.match(mnemonic) else 0

            simd_count += is_simd
            fma_count += is_fma
            mem_count += is_mem
            branch_count += is_br
            call_count += is_call

            if is_br and len(parts) >= 2:
                tgt = parts[-1].strip(",")
                if tgt in label_pos and label_pos[tgt] <= idx:
                    back_edges.append((tgt, label_pos[tgt], idx))

            line_stats.append((1, is_simd, is_fma, is_mem, is_br, is_call, is_spill))

        loops_out, loop_spills, inner_spills = _analyze_natural_loops(label_pos, back_edges, line_stats)

        results[current_fn] = {
            "instruction_count": inst_count,
            "simd_instruction_count": simd_count,
            "simd_ratio": round(simd_count / inst_count, 3) if inst_count > 0 else 0.0,
            "fma_instruction_count": fma_count,
            "mem_instruction_count": mem_count,
            "branch_count": branch_count,
            "call_count": call_count,
            "stack_frame_bytes": stack_bytes,
            "register_spills_and_reloads": spill_count,
            "loop_count": len(loops_out),
            "loop_spills_and_reloads": loop_spills,
            "innermost_loop_spills": inner_spills,
            "loops": loops_out,
            "registers": {"vec": len(vec_regs)},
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
        if stripped.startswith((".size", ".Lfunc_end")) or "-- End function" in stripped:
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
            if stripped.startswith((".cfi_", ".p2align", ".globl", ".type")):
                continue
            asm_lines.append(raw)

    finalize()
    return results


def parse_wasm_asm_functions(asm_text: str) -> dict[str, dict[str, Any]]:
    """Parse clang-generated WebAssembly (SIMD128 / Relaxed SIMD) text assembly into metrics."""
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
        stack_bytes = 0

        for raw in asm_lines:
            line = raw.strip()
            if not line or line.startswith(("#", ".")):
                continue
            code_part = line.split("#", 1)[0].strip()
            if not code_part:
                continue
            mnemonic = code_part.split()[0].lower()
            if mnemonic in ("end_function", "end_block", "end_loop", "end_if", "block", "loop", "else"):
                continue
            inst_count += 1
            if WASM_SIMD_MNEMONIC_RE.match(mnemonic):
                simd_count += 1
            if WASM_FMA_MNEMONIC_RE.match(mnemonic):
                fma_count += 1
            if WASM_BRANCH_MNEMONIC_RE.match(mnemonic):
                branch_count += 1
            if WASM_CALL_MNEMONIC_RE.match(mnemonic):
                call_count += 1

        results[current_fn] = {
            "instruction_count": inst_count,
            "simd_instruction_count": simd_count,
            "simd_ratio": round(simd_count / inst_count, 3) if inst_count > 0 else 0.0,
            "fma_instruction_count": fma_count,
            "branch_count": branch_count,
            "call_count": call_count,
            "stack_frame_bytes": stack_bytes,
            "register_spills_and_reloads": 0,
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
        if stripped.startswith((".size", ".Lfunc_end")) or stripped == "end_function" or "-- End function" in stripped:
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
            if stripped.startswith((".functype", ".local", ".globl", ".type", ".p2align")):
                continue
            asm_lines.append(raw)

    finalize()
    return results


def parse_asm_functions(asm_text: str, target_triple: str = "") -> dict[str, dict[str, Any]]:
    tl = target_triple.lower()
    if tl.startswith(("aarch64", "arm64")):
        return parse_aarch64_asm_functions(asm_text)
    if tl.startswith("wasm"):
        return parse_wasm_asm_functions(asm_text)
    if tl.startswith("nvptx"):
        return {}  # PTX has virtual registers only, so the CPU metrics do not apply
    return parse_x86_asm_functions(asm_text)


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

    target_triple = str((backend_info or {}).get("target", ""))
    asm_metrics = parse_asm_functions(asm_text, target_triple) if asm_text is not None else {}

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

    enums_out: list[dict[str, Any]] = []
    for et in checked.enums.values():
        enums_out.append(
            {
                "name": et.name,
                "underlying_type": et.underlying.pretty(),
                "size_bytes": et.size(),
                "align_bytes": et.align(),
                "variants": [{"name": vn, "value": vv} for vn, vv in et.variants],
            }
        )

    return {
        "compiler": "lane 0.9.0",
        "source": source_path,
        "backend": backend_info or {},
        "timings_ms": timings_ms or {},
        "structs": structs_out,
        "unions": unions_out,
        "enums": enums_out,
        "functions": fns_out,
    }
