"""Command-line interface for Lane v0.1."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence

from .checker import Checker, TypeError_
from .codegen import CodeGen
from .lexer import LexError
from .loader import ImportError_, load_program_from_file
from .parser import ParseError, parse_source
from .report import build_report


class CompileError(Exception):
    pass


def compile_source(
    source: str,
    source_path: str = "<memory>",
    faithful_loops: bool = True,
    check_alias: bool = False,
) -> tuple[object, str, dict[str, float]]:
    t0 = time.perf_counter()
    prog = parse_source(source)
    t1 = time.perf_counter()
    checked = Checker(prog).check()
    t2 = time.perf_counter()
    ir = CodeGen(checked, faithful_loops=faithful_loops, check_alias=check_alias).generate()
    t3 = time.perf_counter()
    timings = {
        "parse_ms": round((t1 - t0) * 1000, 3),
        "check_ms": round((t2 - t1) * 1000, 3),
        "codegen_ms": round((t3 - t2) * 1000, 3),
    }
    return checked, ir, timings


def compile_file(
    src_path: Path,
    faithful_loops: bool = True,
    check_alias: bool = False,
) -> tuple[object, str, dict[str, float]]:
    t0 = time.perf_counter()
    prog = load_program_from_file(src_path)
    t1 = time.perf_counter()
    checked = Checker(prog).check()
    t2 = time.perf_counter()
    ir = CodeGen(checked, faithful_loops=faithful_loops, check_alias=check_alias).generate()
    t3 = time.perf_counter()
    timings = {
        "parse_ms": round((t1 - t0) * 1000, 3),
        "check_ms": round((t2 - t1) * 1000, 3),
        "codegen_ms": round((t3 - t2) * 1000, 3),
    }
    return checked, ir, timings


def invoke_clang(
    ir_text: str,
    output_path: Path,
    mode: str,  # "exe" | "obj" | "asm"
    opt: str = "O2",
    march: str = "native",
    link_libs: list[str] | None = None,
) -> float:
    t0 = time.perf_counter()
    cmd = ["clang", "-x", "ir", "-", f"-{opt}", f"-march={march}"]
    if mode == "asm":
        cmd += ["-S", "-o", str(output_path)]
    elif mode == "obj":
        cmd += ["-c", "-o", str(output_path)]
    elif mode == "exe":
        cmd += ["-o", str(output_path), "-lm", "-pthread"]
        for lib in link_libs or []:
            cmd.append(f"-l{lib}")
    else:
        raise ValueError(f"unknown clang mode {mode}")

    proc = subprocess.run(cmd, input=ir_text.encode("utf-8"), capture_output=True)
    t1 = time.perf_counter()
    if proc.returncode != 0:
        raise CompileError(f"clang backend failed:\n{proc.stderr.decode('utf-8', errors='replace')}")
    return round((t1 - t0) * 1000, 3)


def cmd_check(args: argparse.Namespace) -> int:
    src_path = Path(args.input)
    checked, ir, timings = compile_file(
        src_path,
        faithful_loops=not args.allow_backend_loop_opt,
        check_alias=args.check_alias,
    )
    if args.report == "json":
        rep = build_report(checked, str(src_path), timings_ms=timings, backend_info={"mode": "check"})
        print(json.dumps(rep, indent=2))
    else:
        print(f"OK: {src_path} ({len(checked.structs)} structs, {len(checked.program.fns)} fns)")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    src_path = Path(args.input)
    faithful = not args.allow_backend_loop_opt
    checked, ir, timings = compile_file(
        src_path,
        faithful_loops=faithful,
        check_alias=args.check_alias,
    )

    if args.emit_ir:
        out_path = Path(args.output) if args.output else src_path.with_suffix(".ll")
        out_path.write_text(ir, encoding="utf-8")
        if args.report == "json":
            rep = build_report(checked, str(src_path), timings_ms=timings, backend_info={"mode": "ir"})
            _emit_report(rep, args.report_file)
        return 0

    asm_text: str | None = None
    want_report = args.report == "json" or args.report_file is not None

    if args.emit_asm:
        out_path = Path(args.output) if args.output else src_path.with_suffix(".s")
        timings["backend_ms"] = invoke_clang(ir, out_path, mode="asm", opt=args.opt, march=args.march)
        if want_report:
            asm_text = out_path.read_text(encoding="utf-8")
    else:
        mode = "obj" if args.emit_obj else "exe"
        default_out = src_path.with_suffix(".o") if mode == "obj" else src_path.with_suffix("")
        out_path = Path(args.output) if args.output else default_out
        timings["backend_ms"] = invoke_clang(
            ir, out_path, mode=mode, opt=args.opt, march=args.march, link_libs=args.link
        )
        if want_report:
            with tempfile.TemporaryDirectory() as td:
                asm_path = Path(td) / "out.s"
                timings["report_asm_ms"] = invoke_clang(ir, asm_path, mode="asm", opt=args.opt, march=args.march)
                asm_text = asm_path.read_text(encoding="utf-8")

    if want_report:
        rep = build_report(
            checked,
            str(src_path),
            asm_text=asm_text,
            timings_ms=timings,
            backend_info={
                "backend": "llvm-ir+clang",
                "opt": args.opt,
                "march": args.march,
                "faithful_loops": faithful,
                "check_alias": args.check_alias,
            },
        )
        _emit_report(rep, args.report_file)

    return 0


def cmd_run(args: argparse.Namespace) -> int:
    src_path = Path(args.input)
    faithful = not args.allow_backend_loop_opt
    checked, ir, timings = compile_file(
        src_path,
        faithful_loops=faithful,
        check_alias=args.check_alias,
    )
    with tempfile.TemporaryDirectory() as td:
        exe_path = Path(td) / "lane_out"
        invoke_clang(ir, exe_path, mode="exe", opt=args.opt, march=args.march, link_libs=args.link)
        proc = subprocess.run([str(exe_path)] + (args.prog_args or []))
        return proc.returncode


def _emit_report(rep: dict, report_file: str | None) -> None:
    text = json.dumps(rep, indent=2)
    if report_file:
        Path(report_file).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lane", description="Lane v0.1 — AI-native performance language compiler")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("input", help="Path to .lane source file")
        sp.add_argument("--opt", default="O2", choices=["O0", "O1", "O2", "O3"], help="Clang backend optimization level (default: O2)")
        sp.add_argument("--march", default="native", help="Target CPU architecture for clang (default: native)")
        sp.add_argument(
            "--allow-backend-loop-opt",
            action="store_true",
            help="Allow LLVM to auto-vectorize/auto-unroll loops (disabled by default for faithful lowering)",
        )
        sp.add_argument(
            "--check-alias",
            action="store_true",
            help="Instrument functions with runtime overlap checks for default-noalias pointer parameters",
        )

    sp_check = sub.add_parser("check", help="Parse and typecheck a .lane file")
    add_common(sp_check)
    sp_check.add_argument("--report", choices=["json"], default=None)
    sp_check.set_defaults(func=cmd_check)

    sp_build = sub.add_parser("build", help="Compile a .lane file")
    add_common(sp_build)
    sp_build.add_argument("-o", "--output", default=None, help="Output file path")
    sp_build.add_argument("--emit-ir", action="store_true", help="Emit LLVM IR (.ll)")
    sp_build.add_argument("--emit-asm", action="store_true", help="Emit target assembly (.s)")
    sp_build.add_argument("--emit-obj", action="store_true", help="Emit object file (.o)")
    sp_build.add_argument("--report", choices=["json"], default=None, help="Print AI feedback report as JSON")
    sp_build.add_argument("--report-file", default=None, help="Write AI feedback JSON report to file")
    sp_build.add_argument("-l", "--link", action="append", default=[], help="Extra libraries to link")
    sp_build.set_defaults(func=cmd_build)

    sp_run = sub.add_parser("run", help="Compile and execute a .lane file")
    add_common(sp_run)
    sp_run.add_argument("-l", "--link", action="append", default=[], help="Extra libraries to link")
    sp_run.add_argument("prog_args", nargs="*", help="Arguments passed to the compiled program")
    sp_run.set_defaults(func=cmd_run)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (LexError, ParseError, ImportError_, TypeError_, CompileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
