#!/usr/bin/env python3
"""Reusable compiler-report + benchmark evaluator for Lane AI optimization loops."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANE_BIN = ROOT / "bin" / "lane"


def evaluate(lane_file: Path, bench_c: Path, opt: str = "O2", c_opt: str = "O3") -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        obj_path = td_path / "kernel.o"
        rep_path = td_path / "report.json"
        exe_path = td_path / "bench"

        # 1. Compile .lane with --report-file
        p_lane = subprocess.run(
            [
                str(LANE_BIN),
                "build",
                str(lane_file),
                "--emit-obj",
                f"--opt={opt}",
                "-o",
                str(obj_path),
                "--report-file",
                str(rep_path),
            ],
            capture_output=True,
            text=True,
        )
        if p_lane.returncode != 0:
            return {"ok": False, "stage": "lane_build", "error": p_lane.stderr}

        report = json.loads(rep_path.read_text(encoding="utf-8"))

        # 2. Link with C benchmark harness
        p_cc = subprocess.run(
            ["clang", f"-{c_opt}", "-march=native", str(bench_c), str(obj_path), "-lm", "-o", str(exe_path)],
            capture_output=True,
            text=True,
        )
        if p_cc.returncode != 0:
            return {"ok": False, "stage": "clang_link", "error": p_cc.stderr}

        # 3. Execute benchmark
        p_run = subprocess.run([str(exe_path)], capture_output=True, text=True)
        if p_run.returncode != 0:
            return {"ok": False, "stage": "run", "error": p_run.stderr, "stdout": p_run.stdout}

        fn_summary = []
        for fn in report.get("functions", []):
            cg = fn.get("codegen", {})
            fn_summary.append(
                {
                    "name": fn["name"],
                    "inst": cg.get("instruction_count", 0),
                    "simd": cg.get("simd_instruction_count", 0),
                    "simd_ratio": cg.get("simd_ratio", 0.0),
                    "fma": cg.get("fma_instruction_count", 0),
                    "branches": cg.get("branch_count", 0),
                    "stack_bytes": cg.get("stack_frame_bytes", 0),
                    "spills": cg.get("register_spills_and_reloads", 0),
                }
            )

        return {
            "ok": True,
            "timings_ms": report.get("timings_ms", {}),
            "functions": fn_summary,
            "bench_stdout": p_run.stdout,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile, report, and benchmark a Lane kernel against a C harness.")
    ap.add_argument("lane_file", type=Path)
    ap.add_argument("bench_c", type=Path)
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    args = ap.parse_args()

    res = evaluate(args.lane_file, args.bench_c)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if not res["ok"]:
        print(f"FAILED at {res['stage']}:\n{res['error']}", file=sys.stderr)
        return 1

    print(res["bench_stdout"].rstrip())
    print("\n=== Lane Compiler Metrics (--report=json) ===")
    for f in res["functions"]:
        print(
            f"  {f['name']:26s} | inst={f['inst']:3d} | simd={f['simd']:3d} ({f['simd_ratio']*100:4.1f}%) "
            f"| fma={f['fma']:2d} | br={f['branches']:2d} | stack={f['stack_bytes']:3d}B | spills={f['spills']:2d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
