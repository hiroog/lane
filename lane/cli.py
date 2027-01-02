"""Command-line interface for Lane v0.1."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from .checker import Checker, TypeError_
from .codegen import CodeGen, host_target_triple
from .diagnostics import format_diagnostic_json, format_diagnostic_text
from .lexer import LexError
from .loader import ImportError_, filter_program_cfg, load_program_from_file
from .parser import ParseError, parse_source
from .report import build_report
from .types import GPU_TARGETS


class CompileError(Exception):
    pass


def compile_source(
    source: str,
    source_path: str = "<memory>",
    faithful_loops: bool = True,
    check_alias: bool = False,
    target_triple: str | None = None,
    march: str | None = None,
) -> tuple[object, str, dict[str, float]]:
    eff_target = target_triple or host_target_triple()
    t0 = time.perf_counter()
    prog = filter_program_cfg(parse_source(source, filename=source_path), eff_target)
    t1 = time.perf_counter()
    checked = Checker(prog, eff_target).check()
    t2 = time.perf_counter()
    ir = CodeGen(
        checked,
        faithful_loops=faithful_loops,
        check_alias=check_alias,
        target_triple=eff_target,
        march=march,
    ).generate()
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
    target_triple: str | None = None,
    sources_out: dict[str, str] | None = None,
    search_dirs: list[Path] | None = None,
    march: str | None = None,
) -> tuple[object, str, dict[str, float]]:
    eff_target = target_triple or host_target_triple()
    t0 = time.perf_counter()
    prog = load_program_from_file(
        src_path,
        sources_out=sources_out,
        target_triple=eff_target,
        search_dirs=search_dirs,
    )
    t1 = time.perf_counter()
    checked = Checker(prog, eff_target).check()
    t2 = time.perf_counter()
    ir = CodeGen(
        checked,
        faithful_loops=faithful_loops,
        check_alias=check_alias,
        target_triple=eff_target,
        march=march,
    ).generate()
    t3 = time.perf_counter()
    timings = {
        "parse_ms": round((t1 - t0) * 1000, 3),
        "check_ms": round((t2 - t1) * 1000, 3),
        "codegen_ms": round((t3 - t2) * 1000, 3),
    }
    return checked, ir, timings


def is_gpu_target(target_triple: str | None) -> bool:
    return target_triple is not None and target_triple.lower().startswith(GPU_TARGETS)


def is_amd_gpu_target(target_triple: str | None) -> bool:
    return target_triple is not None and target_triple.lower().startswith("amdgcn")


def reject_unsupported_gpu_options(args: argparse.Namespace) -> None:
    if not is_gpu_target(args.target):
        return
    if args.check_alias:
        raise CompileError("--check-alias is not supported for GPU targets")
    if args.command == "run":
        raise CompileError("GPU code cannot be run directly; build it and load the output from a host program (std/gpu.lane)")
    if args.command == "build" and (args.emit_obj or args.emit_shared):
        raise CompileError("GPU targets support only their default output and --emit-ir")
    if args.command == "build" and args.emit_asm and is_amd_gpu_target(args.target):
        raise CompileError("AMD GPU code stays LLVM IR (.ll); the driver compiles it when the host program loads it")


@lru_cache(maxsize=1)
def find_clang() -> str:
    found = shutil.which("clang")
    if found:
        return found
    if platform.system() == "Windows":
        for candidate in (
            Path(r"C:\Program Files\LLVM\bin\clang.exe"),
            Path(r"C:\Program Files (x86)\LLVM\bin\clang.exe"),
        ):
            if candidate.is_file():
                return str(candidate)
    return "clang"


def windows_lib_arch(target_triple: str) -> str:
    """Name of the library directories of Visual Studio and the Windows Kits for this target."""
    return "arm64" if target_triple.lower().startswith(("aarch64", "arm64")) else "x64"


@lru_cache(maxsize=None)
def find_windows_msvc_lib_dirs(arch: str = "x64") -> tuple[str, ...]:
    """Auto-discover MSVC + Windows Kits lib directories so plain PowerShell works without vcvarsall."""
    if platform.system() != "Windows":
        return ()
    dirs: list[str] = []

    # 1. Visual Studio MSVC lib\<arch> (supports VS 2019 / 2022 / 18+ across Community/Pro/Enterprise/BuildTools)
    msvc_candidates: list[Path] = []
    for base in (Path(r"C:\Program Files\Microsoft Visual Studio"), Path(r"C:\Program Files (x86)\Microsoft Visual Studio")):
        if base.is_dir():
            # Without the ARM64 build tools, lib\arm64 exists but holds only the sanitizers
            msvc_candidates.extend(p.parent for p in base.glob(f"*/*/VC/Tools/MSVC/*/lib/{arch}/libcmt.lib"))
    if msvc_candidates:
        msvc_candidates.sort(key=lambda p: p.parts)
        dirs.append(str(msvc_candidates[-1]))

    # 2. Windows 10/11 SDK UCRT + UM lib\<arch>
    kits_base = Path(r"C:\Program Files (x86)\Windows Kits\10\Lib")
    if kits_base.is_dir():
        versions = sorted([p for p in kits_base.iterdir() if p.is_dir()], key=lambda p: p.name)
        if versions:
            latest = versions[-1]
            for sub in ("ucrt", "um"):
                p = latest / sub / arch
                if p.is_dir():
                    dirs.append(str(p))

    return tuple(dirs)


@lru_cache(maxsize=1)
def find_windows_msvc_include_dirs() -> tuple[str, ...]:
    """Auto-discover MSVC + Windows Kits include directories for compiling C harnesses without vcvarsall."""
    if platform.system() != "Windows":
        return ()
    dirs: list[str] = []

    msvc_candidates: list[Path] = []
    for base in (Path(r"C:\Program Files\Microsoft Visual Studio"), Path(r"C:\Program Files (x86)\Microsoft Visual Studio")):
        if base.is_dir():
            msvc_candidates.extend(base.glob("*/*/VC/Tools/MSVC/*/include"))
    if msvc_candidates:
        msvc_candidates.sort(key=lambda p: p.parts)
        dirs.append(str(msvc_candidates[-1]))

    kits_base = Path(r"C:\Program Files (x86)\Windows Kits\10\Include")
    if kits_base.is_dir():
        versions = sorted([p for p in kits_base.iterdir() if p.is_dir()], key=lambda p: p.name)
        if versions:
            latest = versions[-1]
            for sub in ("ucrt", "um", "shared"):
                p = latest / sub
                if p.is_dir():
                    dirs.append(str(p))

    return tuple(dirs)


def invoke_clang(
    ir_text: str,
    output_path: Path,
    mode: str,  # "exe" | "obj" | "asm" | "shared"
    opt: str = "O2",
    march: str | None = "native",
    target_triple: str | None = None,
    link_libs: list[str] | None = None,
) -> float:
    t0 = time.perf_counter()
    effective_target = target_triple or host_target_triple()
    target_lower = effective_target.lower()
    hint = ""
    is_wasm = target_lower.startswith("wasm")
    cmd = [find_clang(), "-x", "ir", "-", f"-{opt}", "-Wno-override-module"]
    if target_triple:
        cmd.append(f"--target={target_triple}")
    if is_wasm:
        cmd += ["-msimd128", "-mrelaxed-simd"]
    elif march and not (target_triple and march == "native"):
        cmd.append(f"-march={march}")
    if mode == "asm":
        cmd += ["-S", "-o", str(output_path)]
    elif mode == "obj":
        cmd += ["-c", "-o", str(output_path)]
    elif mode in ("exe", "shared"):
        is_windows_msvc = "windows-msvc" in target_lower or (
            platform.system() == "Windows" and not target_triple and "mingw" not in target_lower
        )
        if mode == "shared":
            cmd.append("-shared")
            if not is_windows_msvc and not is_wasm:
                cmd.append("-fPIC")
        cmd += ["-o", str(output_path)]
        if is_windows_msvc:
            arch = windows_lib_arch(target_lower)
            lib_dirs = find_windows_msvc_lib_dirs(arch)
            for lib_dir in lib_dirs:
                cmd.append(f"-Wl,/libpath:{lib_dir}")
            if not any("MSVC" in Path(d).parts for d in lib_dirs):
                hint = (
                    f"\nhint: the C++ libraries for {arch} Windows were not found; "
                    f"add the MSVC {arch} build tools in the Visual Studio Installer"
                )
            cmd += ["-llegacy_stdio_definitions"]
        elif not is_wasm:
            cmd += ["-lm", "-pthread"]
        for lib in link_libs or []:
            cmd.append(f"-l{lib}")
    else:
        raise ValueError(f"unknown clang mode {mode}")

    proc = subprocess.run(cmd, input=ir_text.encode("utf-8"), capture_output=True)
    t1 = time.perf_counter()
    if proc.returncode != 0:
        raise CompileError(f"clang backend failed:\n{proc.stderr.decode('utf-8', errors='replace')}{hint}")
    return round((t1 - t0) * 1000, 3)


def cmd_check(args: argparse.Namespace, sources: dict[str, str]) -> int:
    src_path = Path(args.input)
    march = None if (args.target and args.march == "native") else args.march
    checked, ir, timings = compile_file(
        src_path,
        faithful_loops=not args.allow_backend_loop_opt,
        check_alias=args.check_alias,
        target_triple=args.target,
        sources_out=sources,
        march=march,
    )
    if args.report == "json":
        rep = build_report(checked, str(src_path), timings_ms=timings, backend_info={"mode": "check"})
        print(json.dumps(rep, indent=2))
    else:
        print(f"OK: {src_path} ({len(checked.structs)} structs, {len(checked.program.fns)} fns)")
    return 0


def cmd_build(args: argparse.Namespace, sources: dict[str, str]) -> int:
    src_path = Path(args.input)
    faithful = not args.allow_backend_loop_opt
    march = None if (args.target and args.march == "native") else args.march
    checked, ir, timings = compile_file(
        src_path,
        faithful_loops=faithful,
        check_alias=args.check_alias,
        target_triple=args.target,
        sources_out=sources,
        march=march,
    )

    # The machine code differs between AMD GPUs, so the driver makes it from the IR when the program runs
    if args.emit_ir or is_amd_gpu_target(args.target):
        out_path = Path(args.output) if args.output else src_path.with_suffix(".ll")
        out_path.write_text(ir, encoding="utf-8")
        if args.report == "json":
            rep = build_report(checked, str(src_path), timings_ms=timings, backend_info={"mode": "ir"})
            _emit_report(rep, args.report_file)
        return 0

    asm_text: str | None = None
    want_report = args.report == "json" or args.report_file is not None
    march = None if (args.target and args.march == "native") else args.march

    gpu = is_gpu_target(args.target)
    if args.emit_asm or gpu:
        out_path = Path(args.output) if args.output else src_path.with_suffix(".ptx" if gpu else ".s")
        timings["backend_ms"] = invoke_clang(
            ir, out_path, mode="asm", opt=args.opt, march=march, target_triple=args.target
        )
        if want_report:
            asm_text = out_path.read_text(encoding="utf-8")
    else:
        if args.emit_shared:
            mode = "shared"
            sys_name = platform.system()
            sh_suffix = ".dll" if sys_name == "Windows" else (".dylib" if sys_name == "Darwin" else ".so")
            default_out = src_path.with_suffix(sh_suffix)
        elif args.emit_obj:
            mode = "obj"
            default_out = src_path.with_suffix(".o")
        else:
            mode = "exe"
            exe_suffix = ".exe" if platform.system() == "Windows" else ""
            default_out = src_path.with_suffix(exe_suffix)
        out_path = Path(args.output) if args.output else default_out
        timings["backend_ms"] = invoke_clang(
            ir, out_path, mode=mode, opt=args.opt, march=march, target_triple=args.target, link_libs=args.link
        )
        if want_report:
            with tempfile.TemporaryDirectory() as td:
                asm_path = Path(td) / "out.s"
                timings["report_asm_ms"] = invoke_clang(
                    ir, asm_path, mode="asm", opt=args.opt, march=march, target_triple=args.target
                )
                asm_text = asm_path.read_text(encoding="utf-8")

    if want_report:
        rep = build_report(
            checked,
            str(src_path),
            asm_text=asm_text,
            timings_ms=timings,
            backend_info={
                "backend": "llvm-ir+clang",
                "target": args.target or host_target_triple(),
                "opt": args.opt,
                "march": march or "default",
                "faithful_loops": faithful,
                "check_alias": args.check_alias,
            },
        )
        _emit_report(rep, args.report_file)

    return 0


def cmd_run(args: argparse.Namespace, sources: dict[str, str]) -> int:
    src_path = Path(args.input)
    faithful = not args.allow_backend_loop_opt
    march = None if (args.target and args.march == "native") else args.march
    checked, ir, timings = compile_file(
        src_path,
        faithful_loops=faithful,
        check_alias=args.check_alias,
        target_triple=args.target,
        sources_out=sources,
        march=march,
    )
    with tempfile.TemporaryDirectory() as td:
        exe_name = "lane_out.exe" if platform.system() == "Windows" else "lane_out"
        exe_path = Path(td) / exe_name
        invoke_clang(
            ir, exe_path, mode="exe", opt=args.opt, march=args.march, target_triple=args.target, link_libs=args.link
        )
        proc = subprocess.run([str(exe_path)] + (args.prog_args or []))
        return proc.returncode


def _emit_report(rep: dict, report_file: str | None) -> None:
    text = json.dumps(rep, indent=2)
    if report_file:
        Path(report_file).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lane", description="Lane v0.9 — AI-native performance language compiler")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("input", help="Path to .lane source file")
        sp.add_argument("--opt", default="O2", choices=["O0", "O1", "O2", "O3"], help="Clang backend optimization level (default: O2)")
        sp.add_argument("--march", default="native", help="Target CPU architecture for clang (default: native)")
        sp.add_argument("--target", default=None, help="Explicit LLVM target triple (e.g. x86_64-pc-windows-msvc, aarch64-unknown-linux-gnu)")
        sp.add_argument(
            "--allow-backend-loop-opt",
            action="store_true",
            help="Allow LLVM to auto-vectorize/auto-unroll loops (disabled by default for faithful lowering)",
        )
        sp.add_argument(
            "--check-alias",
            action="store_true",
            help="Instrument functions with runtime overlap checks for default-noalias pointer parameters (including accessed struct pointer fields)",
        )
        sp.add_argument(
            "--error-format",
            default="text",
            choices=["text", "json"],
            help="Diagnostic output format on compile error (default: text)",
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
    sp_build.add_argument("--emit-shared", action="store_true", help="Emit shared library (.dll / .so / .dylib) for FFI/Python")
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
    sources: dict[str, str] = {}
    try:
        reject_unsupported_gpu_options(args)
        return args.func(args, sources)
    except (LexError, ParseError, ImportError_, TypeError_, CompileError) as e:
        if getattr(args, "error_format", "text") == "json":
            print(format_diagnostic_json(e, sources), file=sys.stderr)
        else:
            print(format_diagnostic_text(e, sources), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
