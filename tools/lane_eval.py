#!/usr/bin/env python3
"""Cross-platform compiler-report + benchmark + verification evaluator for Lane AI optimization loops.

Supports:
  1. C-harness benchmarks:
       python tools/lane_eval.py examples/ray_bench/raycast.lane examples/ray_bench/bench.c
  2. 100% Pure-Lane executables:
       python tools/lane_eval.py examples/bvh_raytracer/realtime_win.lane -l user32 -l gdi32 --run-args "--bench"
  3. Baseline saving & before/after diffs (--save-baseline / --compare)
  4. Correctness & spill guards (--expect, --verify-ppm, --max-spills)
  5. Hot function assembly inspection (--asm <fn>) and experiment logging (--log <jsonl>)
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lane.cli import find_clang, find_windows_msvc_include_dirs, find_windows_msvc_lib_dirs  # noqa: E402


def _exe_suffix() -> str:
    return ".exe" if platform.system() == "Windows" else ""


def parse_bench_metrics(stdout: str, extra_regexes: list[str] | None = None) -> dict[str, float]:
    """Heuristically extract common numeric metrics (ms / FPS) from benchmark stdout plus custom regexes."""
    metrics: dict[str, float] = {}
    for line in stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        # Match labeled lines like: "  1280x720 1xAA (6b) :   6.54 ms ( 153.0 FPS)"
        m = re.match(r"^([^:|]+?)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms(?:\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*FPS\))?", s)
        if m:
            label = re.sub(r"\s+", " ", m.group(1).strip())
            metrics[f"{label} [ms]"] = float(m.group(2))
            if m.group(3) is not None:
                metrics[f"{label} [FPS]"] = float(m.group(3))
            continue
        # Match table-like lines with ms (e.g. "lane_ray_v8...  0.286 ms  29.37 G/s ...")
        m2 = re.match(r"^([A-Za-z0-9_.\-/]+)\s+([0-9]+(?:\.[0-9]+)?)\s*ms\b", s)
        if m2:
            metrics[f"{m2.group(1)} [ms]"] = float(m2.group(2))

    for spec in extra_regexes or []:
        if "=" not in spec:
            continue
        name, pat = spec.split("=", 1)
        m = re.search(pat, stdout, re.MULTILINE)
        if m:
            val_str = m.group(1) if m.lastindex else m.group(0)
            metrics[name.strip()] = float(val_str)

    return metrics


def _skip_ppm_header(data: bytes) -> memoryview:
    idx = 0
    newlines = 0
    while newlines < 3:
        nxt = data.index(b"\n", idx)
        line = data[idx:nxt].strip()
        idx = nxt + 1
        if line.startswith(b"#"):
            continue
        newlines += 1
    return memoryview(data)[idx:]


def compare_ppm(out_path: Path, ref_path: Path, max_mean_diff: float) -> dict[str, Any]:
    if not out_path.is_file():
        return {"ok": False, "error": f"output PPM not found: {out_path}"}
    if not ref_path.is_file():
        return {"ok": False, "error": f"reference PPM not found: {ref_path}"}
    a = _skip_ppm_header(out_path.read_bytes())
    b = _skip_ppm_header(ref_path.read_bytes())
    if len(a) != len(b):
        return {"ok": False, "error": f"PPM payload size mismatch: {len(a)} vs {len(b)}"}
    n = len(a)
    total_diff = 0
    max_diff = 0
    diff_pixels = 0
    for k in range(0, n, 3):
        d0 = abs(a[k] - b[k])
        d1 = abs(a[k + 1] - b[k + 1])
        d2 = abs(a[k + 2] - b[k + 2])
        m = d0 if d0 >= d1 else d1
        if d2 > m:
            m = d2
        if m > 0:
            diff_pixels += 1
            if m > max_diff:
                max_diff = m
        total_diff += d0 + d1 + d2
    mean_diff = total_diff / n if n else 0.0
    total_pixels = n // 3
    return {
        "ok": mean_diff <= max_mean_diff,
        "out": str(out_path),
        "ref": str(ref_path),
        "mean_abs_diff": round(mean_diff, 4),
        "max_mean_diff": max_mean_diff,
        "max_diff": max_diff,
        "diff_pixels": diff_pixels,
        "total_pixels": total_pixels,
        "diff_pct": round(100.0 * diff_pixels / total_pixels, 2) if total_pixels else 0.0,
    }


def _parse_ppm_spec(spec: str) -> tuple[Path, Path, float]:
    """Parse '<out_ppm>:<ref_ppm>:<max_mean_diff>' safely even with Windows drive letters (C:\\...)."""
    # Split from the right for max_mean_diff first
    rest, thresh_s = spec.rsplit(":", 1)
    max_diff = float(thresh_s)
    # Find the separator ':' that is NOT a Windows drive colon (single ASCII letter followed by ':\' or ':/')
    split_pos = -1
    for i, ch in enumerate(rest):
        if ch == ":":
            is_drive = (
                i >= 1
                and rest[i - 1].isalpha()
                and (i == 1 or rest[i - 2] in (":", " "))
                and i + 1 < len(rest)
                and rest[i + 1] in ("\\", "/")
            )
            if not is_drive:
                split_pos = i
                break
    if split_pos == -1:
        raise ValueError(f"Invalid --verify-ppm spec (expected out.ppm:ref.ppm:max_diff): {spec}")
    return Path(rest[:split_pos]), Path(rest[split_pos + 1 :]), max_diff


def evaluate(
    lane_file: Path,
    bench_c: Path | None = None,
    *,
    opt: str = "O2",
    c_opt: str = "O3",
    march: str | None = "native",
    link_libs: list[str] | None = None,
    run_args: list[str] | None = None,
    check_alias: bool = False,
    no_run: bool = False,
    expect_substrings: list[str] | None = None,
    verify_ppms: list[str] | None = None,
    max_spills: list[str] | None = None,
    max_loop_spills: list[str] | None = None,
    metric_regexes: list[str] | None = None,
    asm_funcs: list[str] | None = None,
) -> dict[str, Any]:
    is_win = platform.system() == "Windows"
    link_libs = list(link_libs or [])
    run_args = list(run_args or [])

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        rep_path = td_path / "report.json"
        exe_path = td_path / f"bench{_exe_suffix()}"

        # 1. Build with Lane compiler (`python -m lane build ...`)
        lane_cmd: list[str] = [
            sys.executable,
            "-m",
            "lane",
            "build",
            str(lane_file),
            f"--opt={opt}",
            "--report-file",
            str(rep_path),
        ]
        if march:
            lane_cmd.append(f"--march={march}")
        if check_alias:
            lane_cmd.append("--check-alias")

        if bench_c is not None:
            obj_path = td_path / ("kernel.obj" if is_win else "kernel.o")
            lane_cmd.extend(["--emit-obj", "-o", str(obj_path)])
        else:
            lane_cmd.extend(["-o", str(exe_path)])
            for lib in link_libs:
                lane_cmd.extend(["-l", lib])

        p_lane = subprocess.run(lane_cmd, capture_output=True, text=True, cwd=str(ROOT))
        if p_lane.returncode != 0:
            return {"ok": False, "stage": "lane_build", "error": p_lane.stderr or p_lane.stdout}

        report = json.loads(rep_path.read_text(encoding="utf-8"))

        # 2. Link with C benchmark harness (when bench_c is provided)
        if bench_c is not None:
            clang = find_clang()
            cc_cmd: list[str] = [clang, f"-{c_opt}"]
            if march:
                cc_cmd.append(f"-march={march}")
            cc_cmd.extend([str(bench_c), str(obj_path), "-o", str(exe_path)])
            if is_win:
                cc_cmd.append("-Wno-override-module")
                for inc_dir in find_windows_msvc_include_dirs():
                    cc_cmd.extend(["-isystem", inc_dir])
                for lib_dir in find_windows_msvc_lib_dirs():
                    cc_cmd.append(f"-Wl,/libpath:{lib_dir}")
                cc_cmd.append("-llegacy_stdio_definitions")
            else:
                cc_cmd.append("-lm")
            for lib in link_libs:
                cc_cmd.append(f"-l{lib}")

            p_cc = subprocess.run(cc_cmd, capture_output=True, text=True)
            if p_cc.returncode != 0:
                return {"ok": False, "stage": "clang_link", "error": p_cc.stderr or p_cc.stdout}

        # 3. Execute benchmark
        bench_stdout = ""
        bench_stderr = ""
        wall_ms: float | None = None
        if not no_run:
            t0 = time.perf_counter()
            p_run = subprocess.run([str(exe_path), *run_args], capture_output=True, text=True)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            bench_stdout = p_run.stdout
            bench_stderr = p_run.stderr
            if p_run.returncode != 0:
                return {
                    "ok": False,
                    "stage": "run",
                    "returncode": p_run.returncode,
                    "error": bench_stderr or f"exited with code {p_run.returncode}",
                    "stdout": bench_stdout,
                }

        # 4. Collect function metrics & optional assembly
        fn_summary: list[dict[str, Any]] = []
        fn_map: dict[str, dict[str, Any]] = {}
        asm_out: dict[str, list[str]] = {}
        wanted_asm = set(asm_funcs or [])

        for fn in report.get("functions", []):
            cg = fn.get("codegen") or {}
            regs = cg.get("registers") or {}
            entry = {
                "name": fn["name"],
                "fastmath": bool(fn.get("fastmath", False)),
                "inst": cg.get("instruction_count", 0),
                "simd": cg.get("simd_instruction_count", 0),
                "simd_ratio": cg.get("simd_ratio", 0.0),
                "fma": cg.get("fma_instruction_count", 0),
                "mem": cg.get("mem_instruction_count", 0),
                "branches": cg.get("branch_count", 0),
                "calls": cg.get("call_count", 0),
                "stack_bytes": cg.get("stack_frame_bytes", 0),
                "spills": cg.get("register_spills_and_reloads", 0),
                "loop_count": cg.get("loop_count", 0),
                "loop_spills": cg.get("loop_spills_and_reloads", 0),
                "inner_loop_spills": cg.get("innermost_loop_spills", 0),
                "zmm": regs.get("zmm", 0),
                "ymm": regs.get("ymm", 0),
                "loops": cg.get("loops", []),
            }
            fn_summary.append(entry)
            fn_map[fn["name"]] = entry
            if fn["name"] in wanted_asm:
                asm_out[fn["name"]] = list(cg.get("assembly", []))

        # 5. Parse metrics & run verification guards
        parsed_metrics = parse_bench_metrics(bench_stdout, metric_regexes)
        verify_checks: list[dict[str, Any]] = []
        verify_ok = True

        for sub in expect_substrings or []:
            present = sub in bench_stdout
            verify_checks.append({"kind": "expect", "pattern": sub, "ok": present})
            if not present:
                verify_ok = False

        for spec in verify_ppms or []:
            try:
                out_p, ref_p, max_d = _parse_ppm_spec(spec)
                res_ppm = compare_ppm(out_p, ref_p, max_d)
            except Exception as exc:
                res_ppm = {"ok": False, "error": str(exc)}
            res_ppm["kind"] = "ppm"
            verify_checks.append(res_ppm)
            if not res_ppm["ok"]:
                verify_ok = False

        for spec in max_spills or []:
            if "=" not in spec:
                verify_checks.append({"kind": "max_spills", "spec": spec, "ok": False, "error": "expected fn=N"})
                verify_ok = False
                continue
            fn_name, limit_s = spec.split("=", 1)
            limit = int(limit_s)
            fn_info = fn_map.get(fn_name.strip())
            if fn_info is None:
                verify_checks.append({"kind": "max_spills", "fn": fn_name, "ok": False, "error": "function not found"})
                verify_ok = False
            else:
                actual = fn_info["spills"]
                ok_sp = actual <= limit
                verify_checks.append({"kind": "max_spills", "fn": fn_name, "actual": actual, "limit": limit, "ok": ok_sp})
                if not ok_sp:
                    verify_ok = False

        for spec in max_loop_spills or []:
            if "=" not in spec:
                verify_checks.append({"kind": "max_loop_spills", "spec": spec, "ok": False, "error": "expected fn=N"})
                verify_ok = False
                continue
            fn_name, limit_s = spec.split("=", 1)
            limit = int(limit_s)
            fn_info = fn_map.get(fn_name.strip())
            if fn_info is None:
                verify_checks.append({"kind": "max_loop_spills", "fn": fn_name, "ok": False, "error": "function not found"})
                verify_ok = False
            else:
                actual = fn_info["inner_loop_spills"]
                ok_sp = actual <= limit
                verify_checks.append({"kind": "max_loop_spills", "fn": fn_name, "actual": actual, "limit": limit, "ok": ok_sp})
                if not ok_sp:
                    verify_ok = False

        result: dict[str, Any] = {
            "ok": verify_ok,
            "stage": "done" if verify_ok else "verify",
            "lane_file": str(lane_file),
            "bench_c": str(bench_c) if bench_c is not None else None,
            "platform": platform.system(),
            "timings_ms": report.get("timings_ms", {}),
            "wall_ms": wall_ms,
            "metrics": parsed_metrics,
            "functions": fn_summary,
            "verify": verify_checks,
            "bench_stdout": bench_stdout,
        }
        if asm_out:
            result["asm"] = asm_out
        return result


def compute_diff(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compute metric and per-function codegen deltas between baseline and current evaluation."""
    metric_diffs: list[dict[str, Any]] = []
    b_met = baseline.get("metrics", {})
    c_met = current.get("metrics", {})
    for key in sorted(set(b_met.keys()) | set(c_met.keys())):
        if key in b_met and key in c_met:
            bv = float(b_met[key])
            cv = float(c_met[key])
            delta = cv - bv
            pct = (delta / bv * 100.0) if bv != 0.0 else 0.0
            is_ms = key.endswith("[ms]")
            speedup = (bv / cv) if (is_ms and cv > 0.0) else ((cv / bv) if (not is_ms and bv > 0.0) else 1.0)
            metric_diffs.append(
                {
                    "name": key,
                    "before": bv,
                    "after": cv,
                    "delta": round(delta, 4),
                    "pct": round(pct, 2),
                    "speedup": round(speedup, 3),
                }
            )

    b_fns = {f["name"]: f for f in baseline.get("functions", [])}
    c_fns = {f["name"]: f for f in current.get("functions", [])}
    fn_diffs: list[dict[str, Any]] = []
    for name in sorted(set(b_fns.keys()) | set(c_fns.keys())):
        bf = b_fns.get(name)
        cf = c_fns.get(name)
        if bf and cf:
            d_inst = cf["inst"] - bf["inst"]
            d_simd = cf["simd"] - bf["simd"]
            d_spills = cf["spills"] - bf["spills"]
            d_stack = cf["stack_bytes"] - bf["stack_bytes"]
            if d_inst != 0 or d_simd != 0 or d_spills != 0 or d_stack != 0:
                fn_diffs.append(
                    {
                        "name": name,
                        "status": "changed",
                        "inst_before": bf["inst"],
                        "inst_after": cf["inst"],
                        "d_inst": d_inst,
                        "spills_before": bf["spills"],
                        "spills_after": cf["spills"],
                        "d_spills": d_spills,
                        "stack_before": bf["stack_bytes"],
                        "stack_after": cf["stack_bytes"],
                        "d_stack": d_stack,
                    }
                )
        elif cf and not bf:
            fn_diffs.append({"name": name, "status": "added", "inst_after": cf["inst"], "spills_after": cf["spills"]})
        elif bf and not cf:
            fn_diffs.append({"name": name, "status": "removed", "inst_before": bf["inst"], "spills_before": bf["spills"]})

    return {"metrics": metric_diffs, "functions": fn_diffs}


def append_log(log_path: Path, label: str, res: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "label": label,
        "ok": res["ok"],
        "lane_file": res.get("lane_file"),
        "wall_ms": res.get("wall_ms"),
        "metrics": res.get("metrics", {}),
        "verify": res.get("verify", []),
        "top_functions": sorted(res.get("functions", []), key=lambda f: f["inst"], reverse=True)[:8],
    }
    if "diff" in res:
        record["diff_metrics"] = res["diff"].get("metrics", [])
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compile, report, benchmark, verify, and diff a Lane program or kernel (Windows & POSIX)."
    )
    ap.add_argument("lane_file", type=Path, help="Entry .lane source file")
    ap.add_argument("bench_c", type=Path, nargs="?", default=None, help="Optional C benchmark harness")
    ap.add_argument("--opt", default="O2", choices=["O0", "O1", "O2", "O3"], help="Lane LLVM opt level (default: O2)")
    ap.add_argument("--c-opt", default="O3", choices=["O0", "O1", "O2", "O3"], help="C harness opt level (default: O3)")
    ap.add_argument("--march", default="native", help="Target CPU architecture (default: native)")
    ap.add_argument("-l", "--link-lib", action="append", default=[], help="Extra library to link (repeatable)")
    ap.add_argument("--run-args", default="", help="Arguments passed to the benchmark binary (shell-split)")
    ap.add_argument("--check-alias", action="store_true", help="Enable runtime noalias violation checks")
    ap.add_argument("--no-run", action="store_true", help="Compile & report only; do not execute")
    ap.add_argument("--expect", action="append", default=[], help="Require substring in stdout (repeatable)")
    ap.add_argument("--verify-ppm", action="append", default=[], help="Verify PPM output: out.ppm:ref.ppm:max_mean_diff")
    ap.add_argument("--max-spills", action="append", default=[], help="Require spills <= N: fn_name=N (repeatable)")
    ap.add_argument("--max-loop-spills", action="append", default=[], help="Require innermost loop spills <= N: fn_name=N (repeatable)")
    ap.add_argument("--metric-regex", action="append", default=[], help="Custom numeric metric: name=regex (repeatable)")
    ap.add_argument("--fn", action="append", default=[], help="Only display listed function(s) in report table")
    ap.add_argument("--top", type=int, default=0, help="Show only top N functions sorted by instruction count")
    ap.add_argument("--asm", action="append", default=[], help="Display generated assembly for function(s)")
    ap.add_argument("--save-baseline", type=Path, default=None, help="Save evaluation JSON as a baseline file")
    ap.add_argument("--compare", type=Path, default=None, help="Compare against a saved baseline JSON file")
    ap.add_argument("--log", type=Path, default=None, help="Append compact experiment record to JSONL file")
    ap.add_argument("--label", default="", help="Experiment label used with --log")
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    extra_run_args: list[str] = []
    if "--" in raw_argv:
        split_i = raw_argv.index("--")
        extra_run_args = raw_argv[split_i + 1 :]
        raw_argv = raw_argv[:split_i]

    args = ap.parse_args(raw_argv)

    run_args = (shlex.split(args.run_args) if args.run_args else []) + extra_run_args
    res = evaluate(
        args.lane_file,
        args.bench_c,
        opt=args.opt,
        c_opt=args.c_opt,
        march=args.march,
        link_libs=args.link_lib,
        run_args=run_args,
        check_alias=args.check_alias,
        no_run=args.no_run,
        expect_substrings=args.expect,
        verify_ppms=args.verify_ppm,
        max_spills=args.max_spills,
        max_loop_spills=args.max_loop_spills,
        metric_regexes=args.metric_regex,
        asm_funcs=args.asm,
    )

    if args.compare is not None and res.get("stage") in ("done", "verify"):
        if args.compare.is_file():
            baseline = json.loads(args.compare.read_text(encoding="utf-8"))
            res["diff"] = compute_diff(baseline, res)
        else:
            res["compare_warning"] = f"baseline file not found: {args.compare}"

    if args.save_baseline is not None and res.get("stage") in ("done", "verify"):
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if args.log is not None and res.get("stage") in ("done", "verify"):
        append_log(args.log, args.label or args.lane_file.stem, res)

    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if res.get("stage") not in ("done", "verify"):
        print(f"FAILED at {res['stage']}:\n{res.get('error', '')}", file=sys.stderr)
        if res.get("stdout"):
            print(res["stdout"], file=sys.stderr)
        return 1

    if res.get("bench_stdout"):
        print(res["bench_stdout"].rstrip())

    # Compiler metrics table
    fns = list(res["functions"])
    if args.fn:
        wanted = set(args.fn)
        fns = [f for f in fns if f["name"] in wanted]
    if args.top > 0:
        fns = sorted(fns, key=lambda f: f["inst"], reverse=True)[: args.top]

    print("\n=== Lane Compiler Metrics (--report=json) ===")
    for f in fns:
        fm_tag = " [FM]" if f["fastmath"] else ""
        loop_tag = f" (inloop={f['inner_loop_spills']})" if f.get("loop_count", 0) > 0 else ""
        vec_tag = f" | zmm={f['zmm']:2d}" if f.get("zmm", 0) > 0 else (f" | ymm={f['ymm']:2d}" if f.get("ymm", 0) > 0 else "")
        print(
            f"  {f['name'] + fm_tag:34s} | inst={f['inst']:4d} | simd={f['simd']:3d} ({f['simd_ratio']*100:4.1f}%) "
            f"| fma={f['fma']:2d} | br={f['branches']:2d} | stack={f['stack_bytes']:4d}B "
            f"| spills={f['spills']:3d}{loop_tag}{vec_tag}"
        )

    # Verification results
    if res["verify"]:
        print("\n=== Verification Guards ===")
        for chk in res["verify"]:
            status = "PASS" if chk["ok"] else "FAIL"
            if chk["kind"] == "expect":
                print(f"  [{status}] expect substring: {chk['pattern']!r}")
            elif chk["kind"] == "ppm":
                if "error" in chk:
                    print(f"  [{status}] ppm diff: {chk['error']}")
                else:
                    print(
                        f"  [{status}] ppm diff: mean={chk['mean_abs_diff']:.4f}/255 (limit {chk['max_mean_diff']}) "
                        f"max={chk['max_diff']} diff_px={chk['diff_pixels']}/{chk['total_pixels']} ({chk['diff_pct']}%)"
                    )
            elif chk["kind"] == "max_spills":
                if "error" in chk:
                    print(f"  [{status}] max_spills: {chk['error']}")
                else:
                    print(f"  [{status}] max_spills({chk['fn']}): {chk['actual']} <= {chk['limit']}")
            elif chk["kind"] == "max_loop_spills":
                if "error" in chk:
                    print(f"  [{status}] max_loop_spills: {chk['error']}")
                else:
                    print(f"  [{status}] max_loop_spills({chk['fn']}): {chk['actual']} <= {chk['limit']}")

    # Baseline diff
    if "diff" in res:
        diff = res["diff"]
        print(f"\n=== Diff vs Baseline ({args.compare}) ===")
        for m in diff["metrics"]:
            print(
                f"  {m['name']:36s} | {m['before']:8.3f} -> {m['after']:8.3f} "
                f"({m['pct']:+6.2f}%, {m['speedup']:.2f}x)"
            )
        if diff["functions"]:
            print("  --- Codegen Deltas ---")
            for fd in diff["functions"]:
                if fd["status"] == "changed":
                    print(
                        f"  {fd['name']:34s} | inst {fd['inst_before']}->{fd['inst_after']} ({fd['d_inst']:+d}) "
                        f"| spills {fd['spills_before']}->{fd['spills_after']} ({fd['d_spills']:+d}) "
                        f"| stack {fd['stack_before']}->{fd['stack_after']}B ({fd['d_stack']:+d})"
                    )
                elif fd["status"] == "added":
                    print(f"  {fd['name']:34s} | [ADDED] inst={fd['inst_after']} spills={fd['spills_after']}")
                else:
                    print(f"  {fd['name']:34s} | [REMOVED] inst={fd['inst_before']} spills={fd['spills_before']}")

    # Optional assembly dump
    for fn_name, lines in res.get("asm", {}).items():
        print(f"\n=== Assembly: {fn_name} ({len(lines)} lines) ===")
        for line in lines:
            marker = "  <-- SPILL/RELOAD" if ("Spill" in line or "Reload" in line) else ""
            print(f"{line}{marker}")

    if not res["ok"]:
        print("\nEVALUATION FAILED: one or more verification guards failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
