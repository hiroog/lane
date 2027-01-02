"""End-to-end test suite for Lane v0.1 compiler."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lane.checker import TypeError_
from lane.cli import compile_source, find_windows_msvc_lib_dirs, invoke_clang
from lane.codegen import host_supports_avx512bf16, host_target_triple
from lane.parser import ParseError
from lane.report import build_report


ROOT = Path(__file__).resolve().parent.parent
LANE_CMD = [sys.executable, "-m", "lane"]


class LaneCompilerTests(unittest.TestCase):
    def _run_lane(self, *args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        py_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{py_path}" if py_path else str(ROOT)
        return subprocess.run(
            [*LANE_CMD, *args],
            capture_output=True,
            text=True,
            check=check,
            env=env,
        )

    def _compile_and_run(self, src: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "test.lane"
            exe_path = Path(td) / ("test_bin.exe" if os.name == "nt" else "test_bin")
            src_path.write_text(src, encoding="utf-8")
            _, ir, _ = compile_source(src, str(src_path))
            invoke_clang(ir, exe_path, mode="exe", opt="O2", march="native")
            return subprocess.run([str(exe_path)], capture_output=True, text=True, check=True)

    def test_no_implicit_conversions(self) -> None:
        src = """
        fn bad(a: i32, b: i64) -> i64 {
            return a + b;
        }
        """
        with self.assertRaises(TypeError_) as ctx:
            compile_source(src)
        self.assertIn("no implicit conversions", str(ctx.exception))

    def test_const_pointer_write_rejected(self) -> None:
        src = """
        fn bad(p: *const f32) -> void {
            *p = 1.0;
        }
        """
        with self.assertRaises(TypeError_) as ctx:
            compile_source(src)
        self.assertIn("const pointer", str(ctx.exception))

    def test_const_pointer_store_aligned_rejected(self) -> None:
        src = """
        fn bad(p: *const f32) -> void {
            let v: f32x4 = splat(f32x4, 1.0);
            store_aligned(p, v);
        }
        """
        with self.assertRaises(TypeError_):
            compile_source(src)

    def test_immutable_let_assign_rejected(self) -> None:
        src = """
        fn bad() -> i32 {
            let x: i32 = 1;
            x = 2;
            return x;
        }
        """
        with self.assertRaises(TypeError_):
            compile_source(src)

    def test_default_noalias_and_explicit_alias_in_ir(self) -> None:
        src = """
        fn kernel(dst: *f32, src: *const f32, overlap: *alias f32) -> void {
            *dst = *src + *overlap;
        }
        """
        _, ir, _ = compile_source(src)
        self.assertIn("ptr noalias %arg.dst", ir)
        self.assertIn("ptr noalias readonly %arg.src", ir)
        self.assertIn("ptr %arg.overlap", ir)
        self.assertNotIn("ptr noalias %arg.overlap", ir)

    def test_faithful_loop_metadata_and_wrap_integer(self) -> None:
        src = """
        fn sum(n: i32) -> i32 {
            var acc: i32 = 0;
            var i: i32 = 0;
            loop {
                if @unlikely(i >= n) { break; }
                acc = acc + i;
                i = add_nsw(i, 1);
            }
            return acc;
        }
        """
        _, ir, _ = compile_source(src, faithful_loops=True)
        self.assertIn("!llvm.loop !1", ir)
        self.assertIn("llvm.loop.vectorize.enable", ir)
        self.assertIn("llvm.loop.unroll.disable", ir)
        # Regular + has no nsw; explicit add_nsw has nsw
        self.assertIn(" = add i32 ", ir)
        self.assertIn(" = add nsw i32 ", ir)

    def test_struct_layout_padding_and_constants(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, a: u64, b: u64, c: u64, d: u64) -> i32;

        struct align(64) ParticleMeta {
            active: u8,
            id: u32,
            mass: f64,
        }

        fn main() -> i32 {
            let sz: u64 = sizeof(ParticleMeta);
            let al: u64 = alignof(ParticleMeta);
            let off_id: u64 = offsetof(ParticleMeta, id);
            let off_mass: u64 = offsetof(ParticleMeta, mass);
            printf("%llu %llu %llu %llu\\n", sz, al, off_id, off_mass);
            return 0;
        }
        """
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "64 64 4 8")

        checked, _, _ = compile_source(src)
        rep = build_report(checked, "test.lane")
        st = rep["structs"][0]
        self.assertEqual(st["size_bytes"], 64)
        self.assertEqual(st["align_bytes"], 64)
        self.assertEqual(st["fields"][1]["padding_before"], 3)
        self.assertEqual(st["tail_padding_bytes"], 48)
        self.assertEqual(st["total_padding_bytes"], 51)

    def test_simd_f32x8_fma_select_and_musttail_e2e(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, ...) -> i32;

        @inline(never)
        fn tail_sum(n: i32, acc: i32) -> i32 {
            if n <= 0 {
                return acc;
            }
            musttail return tail_sum(n - 1, acc + n);
        }

        @inline(never)
        fn simd_step(px: *f32, vx: *const f32, dt: f32) -> void {
            let dt8: f32x8 = splat(f32x8, dt);
            let p: f32x8 = load_unaligned(f32x8, px);
            let v: f32x8 = load_unaligned(f32x8, vx);
            store_unaligned(px, fma(v, dt8, p));
        }

        fn main() -> i32 {
            var pos: [f32; 8];
            var vel: [f32; 8];
            var i: u64 = 0;
            loop {
                if i >= 8 { break; }
                pos[i] = cast(i, f32);
                vel[i] = 2.0;
                i = i + 1;
            }
            simd_step(&pos[0], &vel[0], 0.5);
            let picked: f32 = select(pos[3] > 3.5, pos[3], 0.0);
            let ts: i32 = tail_sum(10, 0);
            printf("%.1f %d\\n", cast(picked, f64), ts);
            return 0;
        }
        """
        res = self._compile_and_run(src)
        # pos[3] was 3.0 + 2.0 * 0.5 = 4.0; tail_sum(10) = 55
        self.assertEqual(res.stdout.strip(), "4.0 55")

    def test_cli_build_and_json_report(self) -> None:
        src = """
        @inline(never)
        fn integrate_x(px: *f32, vx: *const f32, count: u64, dt: f32) -> void {
            let dt8: f32x8 = splat(f32x8, dt);
            var i: u64 = 0;
            loop {
                if @unlikely(i >= count) { break; }
                let p: f32x8 = load_aligned(f32x8, ptr_add(px, i));
                let v: f32x8 = load_aligned(f32x8, ptr_add(vx, i));
                store_aligned(ptr_add(px, i), fma(v, dt8, p));
                i = i + 8;
            }
        }
        """
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "kernel.lane"
            obj_path = Path(td) / "kernel.o"
            src_path.write_text(src, encoding="utf-8")
            proc = self._run_lane("build", str(src_path), "--emit-obj", "-o", str(obj_path), "--report=json", check=True)
            self.assertTrue(obj_path.exists())
            rep = json.loads(proc.stdout)
            fn_rep = rep["functions"][0]
            self.assertEqual(fn_rep["name"], "integrate_x")
            self.assertGreater(fn_rep["codegen"]["simd_instruction_count"], 0)
            self.assertGreater(fn_rep["codegen"]["fma_instruction_count"], 0)
            self.assertEqual(fn_rep["codegen"]["register_spills_and_reloads"], 0)

    def test_v02_simd_masks_select_bitmask_any_all_shuffle_abs(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, ...) -> i32;

        @inline(never)
        fn test_masks(arr: *f32) -> u32 {
            let v: f32x8 = load_unaligned(f32x8, arr);
            let zero: f32x8 = splat(f32x8, 0.0);
            let neg: mask8 = v < zero;
            let clamped: f32x8 = select(neg, zero, abs(v));
            store_unaligned(arr, clamped);
            return bitmask(neg);
        }

        fn main() -> i32 {
            var data: [f32; 8];
            data[0] = -3.0;
            data[1] = 2.0;
            data[2] = -1.0;
            data[3] = 4.0;
            data[4] = 0.0;
            data[5] = -5.0;
            data[6] = 6.0;
            data[7] = 7.0;

            let v_orig: f32x8 = load_unaligned(f32x8, &data[0]);
            let zero: f32x8 = splat(f32x8, 0.0);
            let neg: mask8 = v_orig < zero;
            let has_neg: i32 = select(any(neg), 1, 0);
            let all_neg: i32 = select(all(neg), 1, 0);
            let bm: u32 = test_masks(&data[0]);

            // Reverse first 4 lanes via shuffle
            var a4: [f32; 4];
            a4[0] = 10.0; a4[1] = 20.0; a4[2] = 30.0; a4[3] = 40.0;
            let va: f32x4 = load_unaligned(f32x4, &a4[0]);
            let rev: f32x4 = shuffle(va, va, 3, 2, 1, 0);
            store_unaligned(&a4[0], rev);

            // bm should have bits 0, 2, 5 set => 1 + 4 + 32 = 37
            printf("%u %d %d %.1f %.1f\\n", bm, has_neg, all_neg, cast(data[0] + data[1] + data[5], f64), cast(a4[0], f64));
            return 0;
        }
        """
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "37 1 0 2.0 40.0")

    def test_shuffle_result_width_follows_index_count_in_both_compilers(self) -> None:
        exe_ext = ".exe" if os.name == "nt" else ""
        good_src = """
        extern "C" fn printf(fmt: *const u8, ...) -> i32;

        fn main() -> i32 {
            var a: [f32; 16];
            var i: u64 = 0;
            while i < 16 { a[i] = cast(i, f32); i += 1; }
            let x: f32x16 = load_unaligned(f32x16, &a[0]);
            let quarter: f32x4 = shuffle(x, x, 0, 1, 2, 19);
            let half: f32x8 = shuffle(x, x, 8, 9, 10, 11, 12, 13, 14, 15);
            let wide: f32x8 = shuffle(quarter, quarter, 3, 2, 1, 0, 4, 5, 6, 7);
            let same: f32x4 = shuffle(quarter, quarter, 3, 2, 1, 0);
            printf("%.0f %.0f %.0f %.0f %.0f %.0f\\n",
                cast(hsum(quarter), f64), cast(extract(quarter, 3), f64), cast(hsum(half), f64),
                cast(extract(wide, 0), f64), cast(extract(wide, 7), f64), cast(extract(same, 0), f64));
            printf("%.0f\\n", cast(hsum(shuffle(x, x, 4, 5, 6, 7)), f64));
            return 0;
        }
        """
        # shuffle arguments -> (message from the Python compiler, message from lanec)
        width = ("not a supported vector type", "does not match a supported vector type")
        index = ("lane index must be integer literal", "lane index must be an integer literal")
        bad_calls = {
            "x, x, 0, 1, 2": width,
            "x, x, 0, 1": width,
            "x, x, " + ", ".join(["0"] * 32): width,
            "x, x, 0, 1, 2, 32": index,
            "x, x, 0, 1, 2, n": index,
            "x, y, 0, 1, 2, 3": ("two identical vector types",) * 2,
            "x, x": ("shuffle expects (vecA, vecB, lane_idx...)",) * 2,
        }

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lanec = td_path / f"lanec{exe_ext}"
            p0 = self._run_lane("build", str(ROOT / "lanec" / "main.lane"), "-o", str(lanec))
            self.assertEqual(p0.returncode, 0, msg=p0.stdout + p0.stderr)

            def run_lanec(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run([str(lanec), *args], capture_output=True, text=True, cwd=str(ROOT))

            src = td_path / "shuffle.lane"
            exe = td_path / f"shuffle{exe_ext}"
            for which, (name, run) in enumerate((("python", self._run_lane), ("lanec", run_lanec))):
                with self.subTest(compiler=name):
                    src.write_text(good_src, encoding="utf-8")
                    p = run("build", str(src), "-o", str(exe))
                    self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                    p = subprocess.run([str(exe)], capture_output=True, text=True)
                    self.assertEqual(p.stdout.split(), ["6", "3", "92", "3", "3", "3", "22"])
                for args, messages in bad_calls.items():
                    with self.subTest(compiler=name, args=args):
                        src.write_text(
                            f"fn f(x: f32x16, y: f32x8, n: i32) -> void {{ let r: f32x4 = shuffle({args}); }}",
                            encoding="utf-8",
                        )
                        p = run("check", str(src))
                        self.assertEqual(p.returncode, 1, msg=p.stdout + p.stderr)
                        self.assertIn(messages[which], p.stdout + p.stderr)

    def test_v03_switch_dispatch_and_duplicate_case_rejected(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, a: i32, b: i32, c: i32, d: i32) -> i32;

        @inline(never)
        fn classify(x: i32) -> i32 {
            var out: i32 = 0;
            switch x {
                case -1: { out = 100; }
                case 0: { out = 10; }
                case 1, 2: { out = 20; }
                default: { out = 999; }
            }
            return out;
        }

        fn main() -> i32 {
            printf("%d %d %d %d\\n", classify(-1), classify(0), classify(2), classify(42));
            return 0;
        }
        """
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "100 10 20 999")

        bad_src = """
        fn bad(x: i32) -> i32 {
            switch x {
                case 1: { return 1; }
                case 1: { return 2; }
                default: { return 0; }
            }
        }
        """
        with self.assertRaises(TypeError_):
            compile_source(bad_src)

    def test_v03_fn_pointers_and_musttail_dispatch_table(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, a: i64, b: i32) -> i32;

        fn add_i32(a: i32, b: i32) -> i32 { return a + b; }
        fn mul_i32(a: i32, b: i32) -> i32 { return a * b; }

        fn apply(op: fn(i32, i32) -> i32, x: i32, y: i32) -> i32 {
            return op(x, y);
        }

        // Bytecode VM using indirect musttail dispatch table!
        // Opcodes: 0=HALT, 1=ADD(imm), 2=MUL(imm)
        struct Vm {
            code: *const u8,
            table: *const fn(*Vm, u64, i64) -> i64,
        }

        @inline(never)
        fn op_halt(vm: *Vm, pc: u64, acc: i64) -> i64 {
            return acc;
        }

        @inline(never)
        fn op_add(vm: *Vm, pc: u64, acc: i64) -> i64 {
            let imm: i64 = cast(vm.code[pc + 1], i64);
            let next_pc: u64 = pc + 2;
            let next_op: u64 = cast(vm.code[next_pc], u64);
            musttail return vm.table[next_op](vm, next_pc, acc + imm);
        }

        @inline(never)
        fn op_mul(vm: *Vm, pc: u64, acc: i64) -> i64 {
            let imm: i64 = cast(vm.code[pc + 1], i64);
            let next_pc: u64 = pc + 2;
            let next_op: u64 = cast(vm.code[next_pc], u64);
            musttail return vm.table[next_op](vm, next_pc, acc * imm);
        }

        fn main() -> i32 {
            var tbl: [fn(*Vm, u64, i64) -> i64; 3];
            tbl[0] = op_halt;
            tbl[1] = op_add;
            tbl[2] = op_mul;

            // Program: ((0 + 5) * 4) + 7 = 27
            var prog: [u8; 7];
            prog[0] = 1; prog[1] = 5;
            prog[2] = 2; prog[3] = 4;
            prog[4] = 1; prog[5] = 7;
            prog[6] = 0;

            var vm: Vm = Vm { code: &prog[0], table: &tbl[0] };
            let first_op: u64 = cast(prog[0], u64);
            let vm_res: i64 = tbl[first_op](&vm, 0, 0);
            let fn_res: i32 = apply(add_i32, 10, apply(mul_i32, 3, 4));
            printf("%lld %d\\n", vm_res, fn_res);
            return 0;
        }
        """
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "27 22")

    def test_v03_multifile_import_diamond_and_cycle_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "common.lane").write_text(
                "struct Vec2 { x: f32, y: f32 }\n"
                "fn dot2(a: Vec2, b: Vec2) -> f32 { return a.x * b.x + a.y * b.y; }\n",
                encoding="utf-8",
            )
            (d / "a.lane").write_text(
                'import "common.lane";\n'
                "fn make_a() -> Vec2 { return Vec2 { x: 3.0, y: 4.0 }; }\n",
                encoding="utf-8",
            )
            (d / "b.lane").write_text(
                'import "common.lane";\n'
                "fn make_b() -> Vec2 { return Vec2 { x: 2.0, y: 5.0 }; }\n",
                encoding="utf-8",
            )
            (d / "main.lane").write_text(
                'import "a.lane";\n'
                'import "b.lane";\n'
                'extern "C" fn printf(fmt: *const u8, ...) -> i32;\n'
                "fn main() -> i32 {\n"
                "    let r: f32 = dot2(make_a(), make_b());\n"
                '    printf("%.1f\\n", cast(r, f64));\n'
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            proc = self._run_lane("run", str(d / "main.lane"), check=True)
            # 3*2 + 4*5 = 26.0
            self.assertEqual(proc.stdout.strip(), "26.0")

            # Cycle detection
            (d / "c1.lane").write_text('import "c2.lane";\n', encoding="utf-8")
            (d / "c2.lane").write_text('import "c1.lane";\n', encoding="utf-8")
            bad = self._run_lane("check", str(d / "c1.lane"))
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("circular import", bad.stderr)

    def test_v03_check_alias_catches_overlap_and_allows_valid_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. Valid calls: distinct ptrs, explicit *alias, and two *const ptrs
            ok_file = d / "ok.lane"
            ok_file.write_text(
                """
                @inline(never)
                fn add_noalias(dst: *f32, src: *const f32) -> void {
                    *dst = *dst + *src;
                }
                @inline(never)
                fn add_alias(dst: *alias f32, src: *const alias f32) -> void {
                    *dst = *dst + *src;
                }
                @inline(never)
                fn read_both(a: *const f32, b: *const f32) -> f32 {
                    return *a + *b;
                }
                fn main() -> i32 {
                    var x: f32 = 1.0;
                    var y: f32 = 2.0;
                    add_noalias(&x, &y);
                    add_alias(&x, &x);
                    let r: f32 = read_both(&x, &x);
                    if r > 11.0 { return 0; }
                    return 1;
                }
                """,
                encoding="utf-8",
            )
            ok_proc = self._run_lane("run", "--check-alias", str(ok_file))
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)

            # 2. Invalid call: passing &x twice to default-noalias (mutable + const)
            bad_file = d / "bad.lane"
            bad_file.write_text(
                """
                @inline(never)
                fn add_noalias(dst: *f32, src: *const f32) -> void {
                    *dst = *dst + *src;
                }
                fn main() -> i32 {
                    var x: f32 = 1.0;
                    add_noalias(&x, &x);
                    return 0;
                }
                """,
                encoding="utf-8",
            )
            bad_proc = self._run_lane("run", "--check-alias", str(bad_file))
            self.assertNotEqual(bad_proc.returncode, 0)
            diag = bad_proc.stdout + bad_proc.stderr
            self.assertIn("lane alias check failed in fn 'add_noalias'", diag)
            self.assertIn("'dst' and 'src' overlap", diag)

    def test_v03_ctz_and_popcnt(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, a: u32, b: u32) -> i32;
        fn main() -> i32 {
            let x: u32 = 0x58; // binary 0101_1000 -> ctz=3, popcnt=3
            printf("%u %u\\n", ctz(x), popcnt(x));
            return 0;
        }
        """
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "3 3")

    def test_v03_variadic_extern_printf(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, ...) -> i32;
        fn main() -> i32 {
            let a: f32 = 1.5;
            let b: f64 = 2.25;
            let n: i32 = 7;
            printf("%.2f %.2f %d\\n", a, b, n);
            return 0;
        }
        """
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "1.50 2.25 7")

    def test_v04_atomics_fence_and_multithreaded_pthread(self) -> None:
        if os.name == "nt":
            src = """
            extern "C" fn CreateThread(
                attr: *const u8,
                stack_size: u64,
                start: fn(*u8) -> u32,
                arg: *u8,
                flags: u32,
                tid_out: *u32,
            ) -> *u8;
            extern "C" fn WaitForSingleObject(handle: *u8, ms: u32) -> u32;
            extern "C" fn CloseHandle(handle: *u8) -> i32;
            extern "C" fn printf(fmt: *const u8, ...) -> i32;

            struct align(64) Shared {
                add_counter: u64,
                cas_counter: u64,
                flag: u32,
            }

            fn worker(arg: *u8) -> u32 {
                let sh: *Shared = cast(arg, *Shared);
                var i: u64 = 0;
                loop {
                    if i >= 10000 { break; }
                    atomic_add(&sh.add_counter, 1, relaxed);
                    loop {
                        let cur: u64 = atomic_load(&sh.cas_counter, relaxed);
                        if atomic_cas(&sh.cas_counter, cur, cur + 1, acq_rel) {
                            break;
                        }
                    }
                    i = i + 1;
                }
                fence(release);
                atomic_store(&sh.flag, 1, release);
                return 0;
            }

            fn main() -> i32 {
                var sh: Shared = Shared { add_counter: 0, cas_counter: 0, flag: 0 };
                var handles: [*u8; 4];
                let null_c: *const u8 = cast(0, *const u8);
                let null_u32: *u32 = cast(0, *u32);
                var t: u64 = 0;
                loop {
                    if t >= 4 { break; }
                    handles[t] = CreateThread(null_c, 0, worker, cast(&sh, *u8), 0, null_u32);
                    t = t + 1;
                }
                t = 0;
                loop {
                    if t >= 4 { break; }
                    WaitForSingleObject(handles[t], 4294967295);
                    CloseHandle(handles[t]);
                    t = t + 1;
                }
                fence(acquire);
                let old_xchg: u32 = atomic_xchg(&sh.flag, 2, seq_cst);
                let a: u64 = atomic_load(&sh.add_counter, seq_cst);
                let c: u64 = atomic_load(&sh.cas_counter, seq_cst);
                let prev_sub: u64 = atomic_sub(&sh.add_counter, 100, relaxed);
                printf("%llu %llu %u %llu %llu\\n", a, c, old_xchg, prev_sub, atomic_load(&sh.add_counter, relaxed));
                return 0;
            }
            """
        else:
            src = """
            extern "C" fn pthread_create(
                thread: *u64,
                attr: *const u8,
                start: fn(*u8) -> *u8,
                arg: *u8,
            ) -> i32;
            extern "C" fn pthread_join(thread: u64, retval: *u8) -> i32;
            extern "C" fn printf(fmt: *const u8, ...) -> i32;

            struct align(64) Shared {
                add_counter: u64,
                cas_counter: u64,
                flag: u32,
            }

            fn worker(arg: *u8) -> *u8 {
                let sh: *Shared = cast(arg, *Shared);
                var i: u64 = 0;
                loop {
                    if i >= 10000 { break; }
                    atomic_add(&sh.add_counter, 1, relaxed);
                    // Lock-free CAS increment loop
                    loop {
                        let cur: u64 = atomic_load(&sh.cas_counter, relaxed);
                        if atomic_cas(&sh.cas_counter, cur, cur + 1, acq_rel) {
                            break;
                        }
                    }
                    i = i + 1;
                }
                fence(release);
                atomic_store(&sh.flag, 1, release);
                return cast(0, *u8);
            }

            fn main() -> i32 {
                var sh: Shared = Shared { add_counter: 0, cas_counter: 0, flag: 0 };
                var tids: [u64; 4];
                let null_ptr: *const u8 = cast(0, *const u8);
                var t: u64 = 0;
                loop {
                    if t >= 4 { break; }
                    pthread_create(&tids[t], null_ptr, worker, cast(&sh, *u8));
                    t = t + 1;
                }
                t = 0;
                loop {
                    if t >= 4 { break; }
                    pthread_join(tids[t], cast(0, *u8));
                    t = t + 1;
                }
                fence(acquire);
                let old_xchg: u32 = atomic_xchg(&sh.flag, 2, seq_cst);
                let a: u64 = atomic_load(&sh.add_counter, seq_cst);
                let c: u64 = atomic_load(&sh.cas_counter, seq_cst);
                let prev_sub: u64 = atomic_sub(&sh.add_counter, 100, relaxed);
                printf("%llu %llu %u %llu %llu\\n", a, c, old_xchg, prev_sub, atomic_load(&sh.add_counter, relaxed));
                return 0;
            }
            """
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "40000 40000 1 40000 39900")

        # Const pointer atomic write must be rejected
        bad = """
        fn bad(p: *const u64) -> void {
            atomic_add(p, 1, relaxed);
        }
        """
        with self.assertRaises(TypeError_):
            compile_source(bad)

    def test_v04_avx512_f32x16_execution_and_cross_target_asm(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, ...) -> i32;

        @inline(never)
        fn step16(px: *f32, vx: *const f32, dt: f32) -> u32 {
            let dt16: f32x16 = splat(f32x16, dt);
            let zero16: f32x16 = splat(f32x16, 0.0);
            let p: f32x16 = load_unaligned(f32x16, px);
            let v: f32x16 = load_unaligned(f32x16, vx);
            let np: f32x16 = fma(v, dt16, p);
            let neg: mask16 = np < zero16;
            store_unaligned(px, select(neg, zero16, np));
            return bitmask(neg);
        }

        fn main() -> i32 {
            var pos: [f32; 16];
            var vel: [f32; 16];
            var i: u64 = 0;
            loop {
                if i >= 16 { break; }
                pos[i] = cast(i, f32) - 3.0;
                vel[i] = 1.0;
                i = i + 1;
            }
            // After +1.0*0.5: indices 0,1,2 are still negative (-2.5, -1.5, -0.5) => bitmask = 0b111 = 7
            let bm: u32 = step16(&pos[0], &vel[0], 0.5);
            printf("%u %.1f %.1f\\n", bm, pos[0], pos[15]);
            return 0;
        }
        """
        # 1. Portable native execution (works even on AVX2 CPUs via 2x256-bit legalization)
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "7 0.0 12.5")

        # 2. Verify true 512-bit AVX-512 codegen (%zmm + %k opmask) with --march=znver4
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "avx512.lane"
            asm_path = Path(td) / "avx512.s"
            src_path.write_text(src, encoding="utf-8")
            proc = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--march=znver4",
                "-o",
                str(asm_path),
                "--report=json",
                check=True,
            )
            asm_text = asm_path.read_text(encoding="utf-8")
            self.assertIn("%zmm", asm_text)
            self.assertIn("%k", asm_text)
            rep = json.loads(proc.stdout)
            step_fn = [f for f in rep["functions"] if f["name"] == "step16"][0]
            self.assertGreater(step_fn["codegen"]["fma_instruction_count"], 0)
            self.assertEqual(step_fn["codegen"]["register_spills_and_reloads"], 0)

            # 3. Verify Windows MSVC cross-target IR & check-alias uses puts (not POSIX write)
            win_ir_path = Path(td) / "win.ll"
            self._run_lane(
                "build",
                str(src_path),
                "--emit-ir",
                "--check-alias",
                "--target=x86_64-pc-windows-msvc",
                "-o",
                str(win_ir_path),
                check=True,
            )
            win_ir = win_ir_path.read_text(encoding="utf-8")
            self.assertIn('target triple = "x86_64-pc-windows-msvc"', win_ir)
            self.assertIn("@puts(", win_ir)

    def test_v05_simd_vector_cast_e2e(self) -> None:
        src = """
fn main() -> i32 {
    var fin: [f32; 16];
    var i: u64 = 0;
    loop {
        if i >= 16 { break; }
        fin[i] = cast(i, f32) - 4.75;
        i = i + 1;
    }
    let vf: f32x16 = load_unaligned(f32x16, &fin[0]);
    let vi: i32x16 = cast(vf, i32x16);
    let vf2: f32x16 = cast(vi, f32x16);
    let fl: i32x16 = select(vf < vf2, vi - splat(i32x16, 1), vi);
    var out: [i32; 16];
    store_unaligned(&out[0], fl);
    // floor(-4.75) = -5, floor(-3.75) = -4, ..., floor(10.25) = 10 -> sum = (-5+10)*16/2 = 40
    var sum: i32 = 0;
    i = 0;
    loop {
        if i >= 16 { break; }
        sum = sum + out[i];
        i = i + 1;
    }
    return select(sum == 40, 0, 1);
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "vcast.lane"
            src_path.write_text(src, encoding="utf-8")
            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_v05_compress_store_e2e_and_vpcompressd_asm(self) -> None:
        src = """
@inline(never)
fn compact_even_u32x16(src: *const u32, dst: *u32) -> u64 {
    let v: u32x16 = load_unaligned(u32x16, src);
    let m: mask16 = (v & splat(u32x16, 1)) == splat(u32x16, 0);
    compress_store(dst, v, m);
    return cast(popcnt(bitmask(m)), u64);
}

fn main() -> i32 {
    var inp: [u32; 16];
    var out: [u32; 16];
    var i: u64 = 0;
    loop {
        if i >= 16 { break; }
        inp[i] = cast(i * 3, u32);
        out[i] = 999;
        i = i + 1;
    }
    let cnt: u64 = compact_even_u32x16(&inp[0], &out[0]);
    if cnt != 8 { return 1; }
    // Even indices: 0, 2, 4, ..., 14 -> values 0, 6, 12, ..., 42
    i = 0;
    loop {
        if i >= 8 { break; }
        if out[i] != cast(i * 6, u32) { return 2; }
        i = i + 1;
    }
    // Verify sentinel untouched past compacted output
    if out[8] != 999 { return 3; }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "cstore.lane"
            asm_path = Path(td) / "cstore.s"
            src_path.write_text(src, encoding="utf-8")

            # 1. End-to-end execution
            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            # 2. Verify AVX-512 hardware vpcompressd generation
            rep_proc = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--march=znver4",
                "-o",
                str(asm_path),
                "--report=json",
                check=True,
            )
            asm_text = asm_path.read_text(encoding="utf-8")
            self.assertIn("vpcompressd", asm_text)
            rep = json.loads(rep_proc.stdout)
            fn_m = [f for f in rep["functions"] if f["name"] == "compact_even_u32x16"][0]
            self.assertEqual(fn_m["codegen"]["register_spills_and_reloads"], 0)

    def test_v05_fastmath_directive_and_vrsqrt_asm(self) -> None:
        src = """
@inline(never)
fn strict_rsqrt16(inp: *const f32, out: *f32) -> void {
    let v: f32x16 = load_unaligned(f32x16, inp);
    let r: f32x16 = splat(f32x16, 1.0) / sqrt(v);
    store_unaligned(out, r);
}

@fastmath
@inline(never)
fn fast_rsqrt16(inp: *const f32, out: *f32) -> void {
    let v: f32x16 = load_unaligned(f32x16, inp);
    let r: f32x16 = splat(f32x16, 1.0) / sqrt(v);
    store_unaligned(out, r);
}

fn main() -> i32 {
    var a: [f32; 16];
    var b: [f32; 16];
    var c: [f32; 16];
    var i: u64 = 0;
    loop {
        if i >= 16 { break; }
        a[i] = cast(i + 1, f32) * 4.0;
        i = i + 1;
    }
    strict_rsqrt16(&a[0], &b[0]);
    fast_rsqrt16(&a[0], &c[0]);
    i = 0;
    loop {
        if i >= 16 { break; }
        let err: f32 = abs(b[i] - c[i]);
        if err > 1.0e-5 { return 1; }
        i = i + 1;
    }
    return 0;
}
"""
        _, ir, _ = compile_source(src)
        # Strict function must NOT have fast flags; fastmath function MUST have fast flags & #0
        strict_sec = ir.split("define void @strict_rsqrt16")[1].split("define void @fast_rsqrt16")[0]
        fast_sec = ir.split("define void @fast_rsqrt16")[1].split("define i32 @main")[0]
        self.assertNotIn("fdiv fast", strict_sec)
        self.assertIn("fdiv fast", fast_sec)
        self.assertIn("call fast <16 x float> @llvm.sqrt.v16f32", fast_sec)

        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "fm.lane"
            asm_path = Path(td) / "fm.s"
            src_path.write_text(src, encoding="utf-8")

            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            rep_proc = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--march=znver4",
                "-o",
                str(asm_path),
                "--report=json",
                check=True,
            )
            asm_text = asm_path.read_text(encoding="utf-8")
            self.assertIn("vrsqrt14ps", asm_text)
            rep = json.loads(rep_proc.stdout)
            strict_f = [f for f in rep["functions"] if f["name"] == "strict_rsqrt16"][0]
            fast_f = [f for f in rep["functions"] if f["name"] == "fast_rsqrt16"][0]
            self.assertFalse(strict_f["fastmath"])
            self.assertTrue(fast_f["fastmath"])

    def test_v05_union_layout_memory_sharing_and_json_report(self) -> None:
        src = """
extern "C" fn printf(fmt: *const u8, ...) -> i32;

union FloatBits {
    f: f32,
    u: u32,
}

union align(32) SimdBag {
    v: f32x8,
    lanes: [f32; 8],
    raw: [u32; 8],
}

struct Tagged {
    tag: u8,
    val: FloatBits,
}

fn make_fb(x: f32) -> FloatBits {
    return FloatBits { f: x };
}

fn main() -> i32 {
    var fb: FloatBits = FloatBits { f: 1.0 };
    let bits1: u32 = fb.u; // IEEE-754 1.0f = 0x3F800000 = 1065353216
    fb.u = 1073741824;     // 0x40000000 = 2.0f
    let f2: f32 = fb.f;
    let rval_bits: u32 = make_fb(-2.0).u; // 0xC0000000 = 3221225472

    var bag: SimdBag;
    bag.v = splat(f32x8, 3.5);
    let lane3: f32 = bag.lanes[3];

    var tg: Tagged = Tagged { tag: 1, val: FloatBits { f: 4.5 } };
    printf("%u %.1f %u %.1f %.1f %llu %llu %llu\\n",
           bits1, f2, rval_bits, lane3, tg.val.f,
           sizeof(FloatBits), sizeof(SimdBag), offsetof(SimdBag, raw));
    return 0;
}
"""
        res = self._compile_and_run(src)
        self.assertEqual(res.stdout.strip(), "1065353216 2.0 3221225472 3.5 4.5 4 32 0")

        checked, _, _ = compile_source(src)
        rep = build_report(checked, "union_test.lane")
        self.assertEqual(len(rep["unions"]), 2)
        u_map = {u["name"]: u for u in rep["unions"]}
        self.assertEqual(u_map["FloatBits"]["size_bytes"], 4)
        self.assertEqual(u_map["SimdBag"]["size_bytes"], 32)
        self.assertEqual(u_map["SimdBag"]["align_bytes"], 32)

        # Union literal with != 1 field must be rejected
        bad = """
union U { a: i32, b: f32 }
fn main() -> i32 {
    let x: U = U { a: 1, b: 2.0 };
    return 0;
}
"""
        with self.assertRaises(TypeError_):
            compile_source(bad)

    def test_v05_multitarget_aarch64_neon_and_wasm_simd128(self) -> None:
        src = """
@fastmath
@inline(never)
fn portable_kernel4(px: *f32, vx: *const f32, out: *f32, count: u64, dt: f32) -> u64 {
    let dt4: f32x4 = splat(f32x4, dt);
    let zero4: f32x4 = splat(f32x4, 0.0);
    let one4: f32x4 = splat(f32x4, 1.0);
    var out_cnt: u64 = 0;
    var i: u64 = 0;
    loop {
        if @unlikely(i >= count) { break; }
        let p: f32x4 = load_aligned(f32x4, ptr_add(px, i));
        let v: f32x4 = load_aligned(f32x4, ptr_add(vx, i));
        let np: f32x4 = fma(v, dt4, p);
        let pos: mask4 = np > zero4;
        let norm: f32x4 = select(pos, one4 / sqrt(max(np, one4)), zero4);
        store_aligned(ptr_add(px, i), norm);
        compress_store(ptr_add(out, out_cnt), norm, pos);
        out_cnt = out_cnt + cast(popcnt(bitmask(pos)), u64);
        i = i + 4;
    }
    return out_cnt;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "portable.lane"
            src_path.write_text(src, encoding="utf-8")

            # 1. ARM64 NEON (aarch64-unknown-linux-gnu)
            arm_s = Path(td) / "portable_arm64.s"
            arm_proc = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--target=aarch64-unknown-linux-gnu",
                "-o",
                str(arm_s),
                "--report=json",
                check=True,
            )
            arm_asm = arm_s.read_text(encoding="utf-8")
            self.assertIn("fmla", arm_asm)
            self.assertTrue("bsl" in arm_asm or "bit" in arm_asm or "bif" in arm_asm)
            arm_rep = json.loads(arm_proc.stdout)
            arm_fn = [f for f in arm_rep["functions"] if f["name"] == "portable_kernel4"][0]
            self.assertGreater(arm_fn["codegen"]["simd_instruction_count"], 5)
            self.assertGreater(arm_fn["codegen"]["fma_instruction_count"], 0)

            # 2. WebAssembly SIMD128 + Relaxed SIMD (wasm32-unknown-unknown)
            wasm_s = Path(td) / "portable_wasm.s"
            wasm_proc = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--target=wasm32-unknown-unknown",
                "-o",
                str(wasm_s),
                "--report=json",
                check=True,
            )
            wasm_asm = wasm_s.read_text(encoding="utf-8")
            self.assertIn("v128.load", wasm_asm)
            self.assertIn("v128.store", wasm_asm)
            self.assertIn("f32x4.sqrt", wasm_asm)
            self.assertIn("i32x4.bitmask", wasm_asm)
            wasm_rep = json.loads(wasm_proc.stdout)
            wasm_fn = [f for f in wasm_rep["functions"] if f["name"] == "portable_kernel4"][0]
            self.assertGreater(wasm_fn["codegen"]["simd_instruction_count"], 5)

            # 3. x86_64 AVX-512 (x86_64-unknown-linux-gnu + znver4)
            x86_s = Path(td) / "portable_x86.s"
            x86_proc = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--target=x86_64-unknown-linux-gnu",
                "--march=znver4",
                "-o",
                str(x86_s),
                "--report=json",
                check=True,
            )
            x86_asm = x86_s.read_text(encoding="utf-8")
            self.assertIn("vcompressps", x86_asm)
            x86_rep = json.loads(x86_proc.stdout)
            x86_fn = [f for f in x86_rep["functions"] if f["name"] == "portable_kernel4"][0]
            self.assertGreater(x86_fn["codegen"]["simd_instruction_count"], 5)
            self.assertGreater(x86_fn["codegen"]["fma_instruction_count"], 0)

    def test_lane_eval_pure_lane_baseline_diff_guards_and_ppm(self) -> None:
        src = """
extern "C" fn printf(fmt: *const u8, ...) -> i32;

@inline(never)
fn scale_add4(a: *const f32, b: *const f32, out: *f32) -> void {
    let va: f32x4 = load_unaligned(f32x4, a);
    let vb: f32x4 = load_unaligned(f32x4, b);
    store_unaligned(out, fma(va, splat(f32x4, 2.0), vb));
}

fn main(argc: i32, argv: **u8) -> i32 {
    var a: [f32; 4];
    var b: [f32; 4];
    var o: [f32; 4];
    a[0] = 1.0; a[1] = 2.0; a[2] = 3.0; a[3] = 4.0;
    b[0] = 0.5; b[1] = 0.5; b[2] = 0.5; b[3] = 0.5;
    scale_add4(&a[0], &b[0], &o[0]);
    if argc > 1 {
        printf("  Kernel pass : 1.25 ms ( 800.0 FPS)\\n");
        printf("sum=%.1f status=EXACT\\n", cast(o[0] + o[1] + o[2] + o[3], f64));
    }
    return 0;
}
"""
        eval_script = ROOT / "tools" / "lane_eval.py"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_path = td_p / "eval_demo.lane"
            base_path = td_p / "base.json"
            log_path = td_p / "history.jsonl"
            ref_ppm = td_p / "ref.ppm"
            out_ppm = td_p / "out.ppm"
            bad_ppm = td_p / "bad.ppm"
            src_path.write_text(src, encoding="utf-8")
            ref_ppm.write_bytes(b"P6\n2 1\n255\n\x10\x20\x30\x40\x50\x60")
            out_ppm.write_bytes(b"P6\n2 1\n255\n\x10\x20\x30\x41\x50\x60")
            bad_ppm.write_bytes(b"P6\n2 1\n255\n\xff\xff\xff\x00\x00\x00")

            # 1. Pure-Lane eval with --save-baseline, --expect, --max-spills, --verify-ppm, --asm, --log, --json
            p1 = subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    str(src_path),
                    "--expect",
                    "status=EXACT",
                    "--max-spills",
                    "scale_add4=0",
                    "--verify-ppm",
                    f"{out_ppm}:{ref_ppm}:1.0",
                    "--asm",
                    "scale_add4",
                    "--save-baseline",
                    str(base_path),
                    "--log",
                    str(log_path),
                    "--label",
                    "v1",
                    "--json",
                    "--",
                    "--bench",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            res1 = json.loads(p1.stdout)
            self.assertTrue(res1["ok"])
            self.assertAlmostEqual(res1["metrics"]["Kernel pass [ms]"], 1.25, places=3)
            self.assertAlmostEqual(res1["metrics"]["Kernel pass [FPS]"], 800.0, places=2)
            self.assertIn("scale_add4", res1["asm"])
            self.assertTrue(base_path.is_file())
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 1)

            # 2. Compare against saved baseline
            p2 = subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    str(src_path),
                    "--compare",
                    str(base_path),
                    "--json",
                    "--",
                    "--bench",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            res2 = json.loads(p2.stdout)
            self.assertTrue(res2["ok"])
            self.assertIn("diff", res2)
            self.assertGreaterEqual(len(res2["diff"]["metrics"]), 2)

            # 3. Verify PPM regression guard fails when diff exceeds threshold
            p3 = subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    str(src_path),
                    "--verify-ppm",
                    f"{bad_ppm}:{ref_ppm}:1.0",
                    "--json",
                    "--",
                    "--bench",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p3.returncode, 0)
            res3 = json.loads(p3.stdout)
            self.assertFalse(res3["ok"])
            self.assertEqual(res3["stage"], "verify")

    def test_lane_eval_c_harness_cross_platform(self) -> None:
        lane_src = """
@inline(never)
fn lane_dot4(a: *const f32, b: *const f32) -> f32 {
    let va: f32x4 = load_unaligned(f32x4, a);
    let vb: f32x4 = load_unaligned(f32x4, b);
    var p: [f32; 4];
    store_unaligned(&p[0], va * vb);
    return (p[0] + p[1]) + (p[2] + p[3]);
}
"""
        c_src = """
#include <stdio.h>
extern float lane_dot4(const float *a, const float *b);
int main(void) {
    float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    float d = lane_dot4(a, b);
    printf("dot=%.1f exact=%s\\n", d, (d == 300.0f) ? "OK" : "FAIL");
    return (d == 300.0f) ? 0 : 1;
}
"""
        eval_script = ROOT / "tools" / "lane_eval.py"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            l_path = td_p / "dot4.lane"
            c_path = td_p / "bench.c"
            l_path.write_text(lane_src, encoding="utf-8")
            c_path.write_text(c_src, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    str(l_path),
                    str(c_path),
                    "--expect",
                    "exact=OK",
                    "--max-spills",
                    "lane_dot4=0",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            res = json.loads(proc.stdout)
            self.assertTrue(res["ok"])
            self.assertIn("dot=300.0", res["bench_stdout"])

    def test_v06_consts_literals_null_while_and_compound_assign(self) -> None:
        src = """
const MASK_LOW: u32 = 0b1111_0000 & 0xFF;
const SCALE: f32 = 2.0 + 0.5;
const WEIGHTS: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
const BITS4: u32x4 = [0x1, 0x2, 0x4, 0x8];
const NULL_PTR: *const u8 = null;

fn ptr_is_null(p: *const u8) -> bool {
    return p == null;
}

fn main() -> i32 {
    if MASK_LOW != 240 { return 1; }
    if !ptr_is_null(NULL_PTR) { return 2; }
    if !ptr_is_null(null) { return 3; }

    var acc: f32 = 0.0;
    var i: u64 = 0;
    while @likely i < 4 {
        acc += WEIGHTS[i] * SCALE;
        i += 1;
    }
    // (1+2+3+4) * 2.5 = 25.0
    if abs(acc - 25.0) > 1.0e-5 { return 4; }

    // Array & vector literals + compound bitwise/shift ops
    var arr: [u32; 4] = [10, 20, 30, 40];
    var idx: u64 = 0;
    arr[idx] += 5;      // 15
    arr[1] -= 3;        // 17
    arr[2] *= 2;        // 60
    arr[3] >>= 2;       // 10
    if arr[0] != 15 || arr[1] != 17 || arr[2] != 60 || arr[3] != 10 { return 5; }

    var v: u32x4 = BITS4;
    v |= [0b10000, 0b10000, 0b10000, 0b10000];
    if hsum(v) != (17 + 18 + 20 + 24) { return 6; }

    // Taking const pointer to const array works
    let wp: *const f32 = &WEIGHTS[0];
    if abs(wp[3] - 4.0) > 1.0e-5 { return 7; }
    return 0;
}
"""
        _, ir, _ = compile_source(src)
        # Verify while loop emits Faithful Lowering loop metadata
        self.assertIn("!llvm.loop !1", ir)
        self.assertIn("@.const.WEIGHTS = private unnamed_addr constant [4 x float]", ir)

        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "v06_core.lane"
            src_path.write_text(src, encoding="utf-8")
            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_v06_const_mutation_rejected(self) -> None:
        src = """
const X: i32 = 42;
fn main() -> i32 {
    X = 10;
    return 0;
}
"""
        with self.assertRaises(TypeError_):
            compile_source(src)

    def test_v06_simd_reductions_extract_insert_and_rsqrt_approx(self) -> None:
        src = """
@inline(never)
fn approx_rsqrt16(inp: *const f32, out: *f32) -> void {
    let v: f32x16 = load_unaligned(f32x16, inp);
    store_unaligned(out, rsqrt_approx(v));
}

@inline(never)
fn approx_rcp16(inp: *const f32, out: *f32) -> void {
    let v: f32x16 = load_unaligned(f32x16, inp);
    store_unaligned(out, rcp_approx(v));
}

@inline(never)
fn test_red_ext_ins() -> i32 {
    var vf: f32x4 = [3.0, -1.5, 7.25, 2.0];
    if abs(hsum(vf) - 10.75) > 1.0e-5 { return 1; }
    if abs(hmin(vf) - (-1.5)) > 1.0e-5 { return 2; }
    if abs(hmax(vf) - 7.25) > 1.0e-5 { return 3; }

    vf = insert(vf, 1, 10.0);
    if abs(extract(vf, 1) - 10.0) > 1.0e-5 { return 4; }
    if abs(hmax(vf) - 10.0) > 1.0e-5 { return 5; }

    let vi: i32x4 = [-5, 12, -20, 8];
    if hsum(vi) != -5 { return 6; }
    if hmin(vi) != -20 { return 7; }
    if hmax(vi) != 12 { return 8; }

    let m: mask4 = vi > splat(i32x4, 0);
    if extract(m, 0) || !extract(m, 1) || extract(m, 2) || !extract(m, 3) { return 9; }
    let m2: mask4 = insert(m, 0, true);
    if !extract(m2, 0) { return 10; }
    return 0;
}

fn main() -> i32 {
    let rc: i32 = test_red_ext_ins();
    if rc != 0 { return rc; }

    var inp: [f32; 16];
    var out_rsq: [f32; 16];
    var out_rcp: [f32; 16];
    var i: u64 = 0;
    while i < 16 {
        inp[i] = cast(i + 1, f32) * 4.0;
        i += 1;
    }
    approx_rsqrt16(&inp[0], &out_rsq[0]);
    approx_rcp16(&inp[0], &out_rcp[0]);

    i = 0;
    while i < 16 {
        let exact_rsq: f32 = 1.0 / sqrt(inp[i]);
        let exact_rcp: f32 = 1.0 / inp[i];
        // 12-14 bit hardware approximation error is well under 1e-3
        if abs(out_rsq[i] - exact_rsq) > 1.0e-3 { return 20; }
        if abs(out_rcp[i] - exact_rcp) > 1.0e-3 { return 21; }
        i += 1;
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "v06_simd.lane"
            asm_x86 = Path(td) / "v06_x86.s"
            asm_arm = Path(td) / "v06_arm.s"
            src_path.write_text(src, encoding="utf-8")

            # 1. End-to-end execution
            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            # 2. Verify single-instruction vrsqrt14ps & vrcp14ps (NO NR steps!) on AVX-512
            rep_x86 = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--march=znver4",
                "-o",
                str(asm_x86),
                "--report=json",
                check=True,
            )
            x86_text = asm_x86.read_text(encoding="utf-8")
            self.assertIn("vrsqrt14ps", x86_text)
            self.assertIn("vrcp14ps", x86_text)
            rx = json.loads(rep_x86.stdout)
            rsq_fn = [f for f in rx["functions"] if f["name"] == "approx_rsqrt16"][0]
            # Single load + vrsqrt14ps + store + vzeroupper + ret = <= 6 instructions (proves NO Newton-Raphson!)
            self.assertLessEqual(rsq_fn["codegen"]["instruction_count"], 6)

            # 3. Verify portable ARM64 NEON lowering (frsqrte / frecpe)
            self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--target=aarch64-unknown-linux-gnu",
                "-o",
                str(asm_arm),
                check=True,
            )
            arm_text = asm_arm.read_text(encoding="utf-8")
            self.assertIn("frsqrte", arm_text)
            self.assertIn("frecpe", arm_text)

    def test_v07_rich_caret_diagnostics_multifile_and_json_errors(self) -> None:
        helper_src = """
fn bad_math(x: f32) -> f32 {
    let y: i32 = 5;
    return x + y;
}
"""
        main_src = """
import "helper.lane";
fn main() -> i32 {
    return cast(bad_math(1.0), i32);
}
"""
        c_hint_src = """
fn main() -> i32 {
    let x: float = 1.0;
    return cast(x, i32);
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            (td_path / "helper.lane").write_text(helper_src, encoding="utf-8")
            main_path = td_path / "main.lane"
            main_path.write_text(main_src, encoding="utf-8")

            # 1. Text caret diagnostic pinpoints imported file + line + source snippet + hint
            p_txt = self._run_lane("check", str(main_path))
            self.assertNotEqual(p_txt.returncode, 0)
            self.assertIn("error[type]:", p_txt.stderr)
            self.assertIn("helper.lane:4:", p_txt.stderr)
            self.assertIn("return x + y;", p_txt.stderr)
            self.assertIn("^", p_txt.stderr)
            self.assertIn("= hint:", p_txt.stderr)

            # 2. Structured JSON diagnostic for AI tooling
            p_json = self._run_lane("check", "--error-format=json", str(main_path))
            self.assertNotEqual(p_json.returncode, 0)
            payload = json.loads(p_json.stderr)
            self.assertFalse(payload["ok"])
            err = payload["error"]
            self.assertEqual(err["kind"], "type")
            self.assertIn("helper.lane", err["file"])
            self.assertEqual(err["line"], 4)
            self.assertIn("return x + y;", err["source_line"])
            self.assertIsNotNone(err["hint"])

            # 3. C-type hint suggests Lane 'f32' for 'float'
            ch_path = td_path / "c_hint.lane"
            ch_path.write_text(c_hint_src, encoding="utf-8")
            p_ch = self._run_lane("check", str(ch_path))
            self.assertNotEqual(p_ch.returncode, 0)
            self.assertIn("use 'f32' instead of 'float'", p_ch.stderr)

    def test_v07_check_alias_v2_indirect_struct_pointer_fields(self) -> None:
        # 1. Indirect depth-1 & depth-2 struct-pointer aliasing caught when transitively accessed
        bad_src = """
struct Counter { val: u64 }
struct Job { counter: *Counter, phase: u32 }
struct Task { job: *Job, unused: *Job }

fn worker(j: *Job) -> void {
    j.phase = 2;
    j.counter.val += 1;
}

fn dispatch(t: *Task) -> void {
    worker(t.job);
}

// Mirrors real bug: t.job aliases j, and dispatch transitively reads Task.job!
@inline(never)
fn bad_overlap(t: *Task, j: *Job) -> void {
    j.phase = 1;
    dispatch(t);
}

fn main() -> i32 {
    var c: Counter = Counter { val: 0 };
    var j: Job = Job { counter: &c, phase: 0 };
    var t: Task = Task { job: &j, unused: &j };
    bad_overlap(&t, &j);
    return 0;
}
"""
        # 2. Depth-2 indirect overlap (t.job.counter == c)
        bad_depth2_src = """
struct Counter { val: u64 }
struct Job { counter: *Counter, phase: u32 }
struct Task { job: *Job }

fn touch(t: *Task, c: *Counter) -> void {
    c.val += 1;
    t.job.counter.val += 2;
}

fn main() -> i32 {
    var c: Counter = Counter { val: 0 };
    var j: Job = Job { counter: &c, phase: 0 };
    var t: Task = Task { job: &j };
    touch(&t, &c);
    return 0;
}
"""
        # 3. Safe cases: unused field does NOT false-positive, null pointers don't crash, *alias opts out
        ok_src = """
struct Counter { val: u64 }
struct Job { counter: *Counter, phase: u32 }
struct Task { job: *Job, unused: *Job }

@inline(never)
fn touch_only_phase(t: *Task, j: *Job) -> void {
    // Only touches j.phase; never accesses Task.unused or Task.job -> zero false positive!
    if t != null {
        j.phase += 1;
    }
}

@inline(never)
fn explicit_alias_ok(t: *alias Task, j: *alias Job) -> void {
    if t != null && t.job != null {
        t.job.phase += 1;
    }
    j.phase += 1;
}

fn main() -> i32 {
    var c: Counter = Counter { val: 0 };
    var j: Job = Job { counter: &c, phase: 0 };
    var t: Task = Task { job: &j, unused: &j };
    touch_only_phase(&t, &j);
    touch_only_phase(null, &j);
    var t_null: Task = Task { job: null, unused: null };
    explicit_alias_ok(&t_null, &j);
    explicit_alias_ok(&t, &j);
    if j.phase != 4 { return 1; }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            p_bad = td_path / "bad_d1.lane"
            p_bad.write_text(bad_src, encoding="utf-8")
            r_bad = self._run_lane("run", "--check-alias", str(p_bad))
            self.assertNotEqual(r_bad.returncode, 0)
            combined = r_bad.stdout + r_bad.stderr
            self.assertIn("indirect noalias 't.job'", combined)

            p_d2 = td_path / "bad_d2.lane"
            p_d2.write_text(bad_depth2_src, encoding="utf-8")
            r_d2 = self._run_lane("run", "--check-alias", str(p_d2))
            self.assertNotEqual(r_d2.returncode, 0)
            combined2 = r_d2.stdout + r_d2.stderr
            self.assertIn("indirect noalias 't.job.counter'", combined2)

            p_ok = td_path / "ok_alias.lane"
            p_ok.write_text(ok_src, encoding="utf-8")
            r_ok = self._run_lane("run", "--check-alias", str(p_ok))
            self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)

    def test_v07_report_loop_metrics_registers_and_lane_eval_guard(self) -> None:
        src = """
@hot
@fastmath
@inline(never)
fn saxpy16(a: f32, x: *const f32, y: *f32, n: u64) -> void {
    let va: f32x16 = splat(f32x16, a);
    var i: u64 = 0;
    while i < n {
        let vx: f32x16 = load_aligned(f32x16, ptr_add(x, i));
        let vy: f32x16 = load_aligned(f32x16, ptr_add(y, i));
        store_aligned(ptr_add(y, i), fma(va, vx, vy));
        i += 16;
    }
}

fn main() -> i32 {
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "saxpy16.lane"
            asm_path = Path(td) / "saxpy16.s"
            src_path.write_text(src, encoding="utf-8")

            rep_proc = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--march=znver4",
                "-o",
                str(asm_path),
                "--report=json",
                check=True,
            )
            rep = json.loads(rep_proc.stdout)
            self.assertTrue(rep["compiler"].startswith("lane 0."))
            fn_m = [f for f in rep["functions"] if f["name"] == "saxpy16"][0]
            cg = fn_m["codegen"]
            self.assertGreaterEqual(cg["loop_count"], 1)
            self.assertEqual(cg["innermost_loop_spills"], 0)
            self.assertEqual(cg["loop_spills_and_reloads"], 0)
            self.assertGreaterEqual(cg["registers"]["zmm"], 2)
            self.assertGreaterEqual(cg["instruction_mix"]["fma"], 1)
            self.assertGreaterEqual(len(cg["loops"]), 1)
            self.assertGreaterEqual(cg["loops"][0]["fma_instruction_count"], 1)

            # Verify tools/lane_eval.py --max-loop-spills guard passes cleanly
            eval_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "lane_eval.py"),
                    str(src_path),
                    "--no-run",
                    "--march=znver4",
                    "--fn",
                    "saxpy16",
                    "--max-loop-spills",
                    "saxpy16=0",
                ],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(eval_proc.returncode, 0, msg=eval_proc.stdout + eval_proc.stderr)
            self.assertIn("[PASS] max_loop_spills(saxpy16): 0 <= 0", eval_proc.stdout)
            self.assertIn("inloop=0", eval_proc.stdout)
            self.assertIn("zmm=", eval_proc.stdout)

    def test_v08_char_literals_enum_switch_const_and_casts(self) -> None:
        src = """
enum TokenKind: u16 {
    Eof = 0,
    Ident,
    Number = 10,
    Plus,
}

enum Status: i8 {
    Ok = 0,
    Err = -1,
}

const DEFAULT_TOK: TokenKind = TokenKind.Ident;
const TAG_CHARS: [u8; 4] = ['L', 'a', 'n', 'e'];

struct Tok {
    kind: TokenKind,
    ch: u8,
}

fn classify_char(c: u8) -> TokenKind {
    switch c {
        case '\\0': { return TokenKind.Eof; }
        case '+': { return TokenKind.Plus; }
        case '0', '1', '2', '3', '4', '5', '6', '7', '8', '9': { return TokenKind.Number; }
        default: { return TokenKind.Ident; }
    }
}

fn token_weight(k: TokenKind) -> i32 {
    switch k {
        case TokenKind.Eof: { return 0; }
        case TokenKind.Ident: { return 1; }
        case TokenKind.Number, TokenKind.Plus: { return cast(k, i32); }
    }
    return -99;
}

fn main() -> i32 {
    if sizeof(TokenKind) != 2 { return 1; }
    if sizeof(Status) != 1 { return 2; }
    if DEFAULT_TOK != TokenKind.Ident { return 3; }
    if TAG_CHARS[0] != 'L' || TAG_CHARS[3] != 'e' { return 4; }
    if '\\n' != 10 || '\\t' != 9 || '\\'' != 39 || '\\\\' != 92 { return 5; }

    let t: Tok = Tok { kind: classify_char('7'), ch: '7' };
    if t.kind != TokenKind.Number { return 6; }
    if token_weight(t.kind) != 10 { return 7; }
    if token_weight(classify_char('+')) != 11 { return 8; }
    if token_weight(classify_char('\\0')) != 0 { return 9; }

    let st: Status = Status.Err;
    if !(st < Status.Ok) { return 10; }
    if cast(st, i32) != -1 { return 11; }
    let roundtrip: TokenKind = cast(cast(11, u16), TokenKind);
    if roundtrip != TokenKind.Plus { return 12; }
    return 0;
}
"""
        bad_switch = """
enum A: u32 { X = 0 }
enum B: u32 { Y = 0 }
fn main() -> i32 {
    let a: A = A.X;
    switch a {
        case B.Y: { return 1; }
    }
    return 0;
}
"""
        with self.assertRaises(TypeError_):
            compile_source(bad_switch)

        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "v08_enum.lane"
            src_path.write_text(src, encoding="utf-8")
            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

            chk = self._run_lane("check", "--report=json", str(src_path), check=True)
            rep = json.loads(chk.stdout)
            self.assertTrue(rep["compiler"].startswith("lane 0."))
            enum_names = {e["name"]: e for e in rep["enums"]}
            self.assertIn("TokenKind", enum_names)
            self.assertEqual(enum_names["TokenKind"]["size_bytes"], 2)

    def test_v08_cfg_target_conditional_compilation(self) -> None:
        src = """
@cfg(windows)
const OS_TAG: i32 = 100;

@cfg(posix)
const OS_TAG: i32 = 200;

@cfg(x86_64)
fn arch_tag() -> i32 { return 64; }

@cfg(aarch64)
fn arch_tag() -> i32 { return 86; }

fn main() -> i32 {
    return OS_TAG + arch_tag();
}
"""
        _, ir_win, _ = compile_source(src, target_triple="x86_64-pc-windows-msvc")
        self.assertIn("add i32 100, %call", ir_win)
        self.assertIn("ret i32 64", ir_win)

        _, ir_arm_lin, _ = compile_source(src, target_triple="aarch64-unknown-linux-gnu")
        self.assertIn("add i32 200, %call", ir_arm_lin)
        self.assertIn("ret i32 86", ir_arm_lin)

        with self.assertRaises(ParseError):
            compile_source("@cfg(not_a_real_os)\nfn main() -> i32 { return 0; }\n")

    def test_v08_std_modules_mem_io_time_rand_and_multicore_threadpool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out_file = (td_path / "std_test_out.txt").as_posix()
            src = f"""
import "std/mem.lane";
import "std/io.lane";
import "std/time.lane";
import "std/rand";
import "std/thread.lane";

struct align(64) SumCtx {{
    acc: u64,
    next_task: u64,
    total_tasks: u64,
}}

fn sum_worker(raw: *u8, wid: u64) -> void {{
    let ctx: *SumCtx = cast(raw, *SumCtx);
    loop {{
        let idx: u64 = atomic_add(&ctx.next_task, 1, relaxed);
        if idx >= ctx.total_tasks {{ break; }}
        atomic_add(&ctx.acc, idx + 1, relaxed);
    }}
}}

fn main() -> i32 {{
    // 1. std/mem: Arena + ByteBuf
    var arena: Arena = arena_create(4096);
    let p1: *u64 = cast(arena_alloc(&arena, 8, 8), *u64);
    let p2: *u64 = cast(arena_alloc(&arena, 8, 64), *u64);
    if p1 == null || p2 == null {{ return 1; }}
    if (cast(p2, uptr) & 63) != 0 {{ return 2; }}
    *p1 = 123; *p2 = 456;
    if *p1 + *p2 != 579 {{ return 3; }}
    arena_destroy(&arena);

    var bb: ByteBuf = bytebuf_create(16);
    bytebuf_append_cstr(&bb, "Lane=");
    bytebuf_append_i64(&bb, -42);
    bytebuf_push(&bb, ',');
    bytebuf_append_u64(&bb, 2026);

    // 2. std/io: write + read round-trip
    if !io_write_file("{out_file}", bb.data, bb.len) {{ return 4; }}
    var read_len: u64 = 0;
    let rbuf: *u8 = io_read_file("{out_file}", &read_len);
    if rbuf == null || read_len != bb.len {{ return 5; }}
    if !mem_eq(rbuf, "Lane=-42,2026", 13) {{ return 6; }}
    free_bytes(rbuf);
    bytebuf_destroy(&bb);

    // 3. std/time + std/rand
    let t0: f64 = time_now_ms();
    var rng: u32 = 0x1234_5678;
    let rf: f32 = rand_f32(&rng);
    if rf < 0.0 || rf >= 1.0 {{ return 7; }}

    // 4. std/thread: cross-platform persistent ThreadPool across 4 threads (2 dispatches!)
    if thread_cpu_count() < 1 {{ return 8; }}
    var pool: ThreadPool = thread_pool_create(4);
    var ctx: SumCtx = SumCtx {{ acc: 0, next_task: 0, total_tasks: 1000 }};
    thread_pool_run(&pool, sum_worker, cast(&ctx, *u8));
    // Sum 1..1000 = 500500
    if ctx.acc != 500500 {{ return 9; }}
    ctx.acc = 0;
    ctx.next_task = 0;
    thread_pool_run(&pool, sum_worker, cast(&ctx, *u8));
    if ctx.acc != 500500 {{ return 10; }}
    thread_pool_destroy(&pool);

    let t1: f64 = time_now_ms();
    if t1 < t0 {{ return 11; }}
    return 0;
}}
"""
            src_path = td_path / "test_std.lane"
            src_path.write_text(src, encoding="utf-8")
            # Run WITH --check-alias to verify all std modules are alias-clean too!
            proc = self._run_lane("run", "--check-alias", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_v09_f16_and_f16x32_avx512_fp16_execution_and_asm(self) -> None:
        src = """
@fastmath
@inline(never)
fn fma_f16x32(a: *const f16, b: *const f16, c: *f16) -> void {
    let va: f16x32 = load_unaligned(f16x32, a);
    let vb: f16x32 = load_unaligned(f16x32, b);
    let vc: f16x32 = load_unaligned(f16x32, c);
    store_unaligned(c, fma(va, vb, vc));
}

@inline(never)
fn widen_and_sum(src: *const f16) -> f32 {
    let h: f16x16 = load_unaligned(f16x16, src);
    let f: f32x16 = cast(h, f32x16);
    return hsum(f);
}

fn main() -> i32 {
    if sizeof(f16) != 2 { return 1; }
    if sizeof(f16x32) != 64 { return 2; }
    let s1: f16 = 1.5;
    let s2: f16 = 2.0;
    let s3: f16 = s1 * s2 + 0.5;
    if abs(cast(s3, f32) - 3.5) > 1.0e-3 { return 3; }

    var a: [f16; 32];
    var b: [f16; 32];
    var c: [f16; 32];
    var i: u64 = 0;
    while i < 32 {
        a[i] = cast(cast(i + 1, f32) * 0.5, f16);
        b[i] = 2.0;
        c[i] = 1.0;
        i += 1;
    }
    fma_f16x32(&a[0], &b[0], &c[0]);
    i = 0;
    while i < 32 {
        let got: f32 = cast(c[i], f32);
        let exp: f32 = cast(i + 1, f32) + 1.0;
        if abs(got - exp) > 1.0e-2 { return 4; }
        i += 1;
    }
    // Sum of c[0..15] = 2 + 3 + ... + 17 = 152
    let wsum: f32 = widen_and_sum(&c[0]);
    if abs(wsum - 152.0) > 1.0e-2 { return 5; }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "fp16.lane"
            asm_path = Path(td) / "fp16.s"
            src_path.write_text(src, encoding="utf-8")

            # 1. End-to-end execution
            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

            # 2. Verify hardware AVX-512 FP16 instructions on sapphirerapids (supported by Clang 18/19/23)
            rep_proc = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--march=sapphirerapids",
                "-o",
                str(asm_path),
                "--report=json",
                check=True,
            )
            asm_text = asm_path.read_text(encoding="utf-8")
            self.assertIn("vfmadd", asm_text)
            self.assertIn("ph", asm_text)
            self.assertIn("vcvtph2ps", asm_text)
            rep = json.loads(rep_proc.stdout)
            self.assertEqual(rep["compiler"], "lane 0.9.0")
            fn_m = [f for f in rep["functions"] if f["name"] == "fma_f16x32"][0]
            self.assertGreaterEqual(fn_m["codegen"]["fma_instruction_count"], 1)

    def test_v09_gather_scatter_execution_and_avx512_asm(self) -> None:
        src = """
@inline(never)
fn gather_scatter_16(
    src: *const f32,
    dst: *f32,
    idx_in: *const i32,
    idx_out: *const i32,
) -> f32 {
    let gi: i32x16 = load_unaligned(i32x16, idx_in);
    let si: i32x16 = load_unaligned(i32x16, idx_out);
    let m: mask16 = gi >= splat(i32x16, 0);
    let fallback: f32x16 = splat(f32x16, -1.0);
    let vals: f32x16 = gather(f32x16, src, gi, m, fallback);
    let doubled: f32x16 = vals * splat(f32x16, 2.0);
    scatter(dst, si, doubled, m);
    return hsum(vals);
}

fn main() -> i32 {
    var src: [f32; 32];
    var dst: [f32; 32];
    var idx_in: [i32; 16];
    var idx_out: [i32; 16];
    var i: u64 = 0;
    while i < 32 {
        src[i] = cast(i + 1, f32);
        dst[i] = 999.0;
        i += 1;
    }
    i = 0;
    while i < 16 {
        // Mask out odd lanes via negative index (-1)
        if (i & 1) == 0 {
            idx_in[i] = cast(i * 2, i32);
            idx_out[i] = cast(31 - i * 2, i32);
        } else {
            idx_in[i] = -1;
            idx_out[i] = 0;
        }
        i += 1;
    }
    let s: f32 = gather_scatter_16(&src[0], &dst[0], &idx_in[0], &idx_out[0]);
    // 8 active lanes read src[0,4,8,12,16,20,24,28] = 1+5+9+13+17+21+25+29 = 120; 8 masked lanes = -8 -> 112
    if abs(s - 112.0) > 1.0e-4 { return 1; }
    // Masked-off index 0 must stay 999.0!
    if abs(dst[0] - 999.0) > 1.0e-4 { return 2; }
    // Active lane 0 wrote src[0]*2 = 2.0 into dst[31]
    if abs(dst[31] - 2.0) > 1.0e-4 { return 3; }
    // Active lane 14 wrote src[28]*2 = 58.0 into dst[3]
    if abs(dst[3] - 58.0) > 1.0e-4 { return 4; }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "gs16.lane"
            asm_path = Path(td) / "gs16.s"
            src_path.write_text(src, encoding="utf-8")

            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

            self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--march=znver4",
                "-o",
                str(asm_path),
                check=True,
            )
            asm_text = asm_path.read_text(encoding="utf-8")
            self.assertIn("vgatherdps", asm_text)
            self.assertIn("vscatterdps", asm_text)

    def test_v09_bit_ops_clz_bswap_bitreverse_rotl_rotr(self) -> None:
        src = """
fn main() -> i32 {
    let a: u32 = 0x0010_0000;
    if clz(a) != 11 { return 1; }
    if clz(cast(0, u32)) != 32 { return 2; }

    let b16: u16 = 0x1234;
    if bswap(b16) != 0x3412 { return 3; }
    let b32: u32 = 0x1234_5678;
    if bswap(b32) != 0x7856_3412 { return 4; }
    let b64: u64 = 0x0102_0304_0506_0708;
    if bswap(b64) != 0x0807_0605_0403_0201 { return 5; }

    let br: u8 = bitreverse(cast(0b1011_0000, u8));
    if br != 0b0000_1101 { return 6; }

    let r1: u32 = rotl(cast(0x8000_0001, u32), 1);
    if r1 != 0x0000_0003 { return 7; }
    let r2: u32 = rotr(cast(0x0000_0003, u32), 1);
    if r2 != 0x8000_0001 { return 8; }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "bitops.lane"
            src_path.write_text(src, encoding="utf-8")
            proc = self._run_lane("run", str(src_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_v09_export_shared_library_and_python_ctypes_call(self) -> None:
        import ctypes
        import platform as _plat

        src = """
@export
@fastmath
@inline(never)
fn lane_saxpy_sum(a: f32, x: *const f32, y: *f32, n: u64) -> f32 {
    let va: f32x16 = splat(f32x16, a);
    var acc: f32x16 = splat(f32x16, 0.0);
    var i: u64 = 0;
    while i + 16 <= n {
        let vx: f32x16 = load_unaligned(f32x16, ptr_add(x, i));
        let vy: f32x16 = load_unaligned(f32x16, ptr_add(y, i));
        let r: f32x16 = fma(va, vx, vy);
        store_unaligned(ptr_add(y, i), r);
        acc += r;
        i += 16;
    }
    var sum: f32 = hsum(acc);
    while i < n {
        let r: f32 = fma(a, x[i], y[i]);
        y[i] = r;
        sum += r;
        i += 1;
    }
    return sum;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_path = td_path / "kernel_lib.lane"
            suffix = ".dll" if _plat.system() == "Windows" else ".so"
            lib_path = td_path / f"kernel_lib{suffix}"
            src_path.write_text(src, encoding="utf-8")

            build_proc = self._run_lane("build", "--emit-shared", str(src_path), "-o", str(lib_path))
            self.assertEqual(build_proc.returncode, 0, msg=build_proc.stdout + build_proc.stderr)
            self.assertTrue(lib_path.is_file())

            lib = ctypes.CDLL(str(lib_path))
            fn = lib.lane_saxpy_sum
            fn.argtypes = [ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_uint64]
            fn.restype = ctypes.c_float

            n = 35
            x = (ctypes.c_float * n)(*[float(i + 1) for i in range(n)])
            y = (ctypes.c_float * n)(*[10.0 for _ in range(n)])
            got_sum = fn(2.0, x, y, n)
            # Expected y[i] = 2*(i+1) + 10; sum = 2*(35*36/2) + 350 = 1260 + 350 = 1610.0
            self.assertAlmostEqual(got_sum, 1610.0, places=3)
            self.assertAlmostEqual(y[0], 12.0, places=4)
            self.assertAlmostEqual(y[34], 80.0, places=4)
            # Release DLL handle on Windows before TemporaryDirectory cleanup
            if _plat.system() == "Windows":
                ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))

    def test_v091_bf16_and_dot_bf16_zen5_arm64_and_fallback(self) -> None:
        src = """
@inline(never)
fn bf16_dot16(acc: *f32, a: *const bf16, b: *const bf16) -> void {
    let vacc: f32x16 = load_unaligned(f32x16, acc);
    let va: bf16x32 = load_unaligned(bf16x32, a);
    let vb: bf16x32 = load_unaligned(bf16x32, b);
    store_unaligned(acc, dot_bf16(vacc, va, vb));
}

@inline(never)
fn bf16_dot4(acc: *f32, a: *const bf16, b: *const bf16) -> void {
    let vacc: f32x4 = load_unaligned(f32x4, acc);
    let va: bf16x8 = load_unaligned(bf16x8, a);
    let vb: bf16x8 = load_unaligned(bf16x8, b);
    store_unaligned(acc, dot_bf16(vacc, va, vb));
}

@inline(never)
fn pack_f32x16_to_bf16(src: *const f32, dst: *bf16) -> void {
    let v: f32x16 = load_unaligned(f32x16, src);
    store_unaligned(dst, cast(v, bf16x16));
}

fn main() -> i32 {
    if sizeof(bf16) != 2 { return 1; }
    if sizeof(bf16x32) != 64 { return 2; }

    // Scalar bf16 + bf16 <-> f16 <-> f32 conversions
    let x: bf16 = 1.5;
    let h: f16 = cast(x, f16);
    let y: bf16 = cast(h, bf16);
    if abs(cast(y, f32) - 1.5) > 1.0e-3 { return 3; }

    var a_f32: [f32; 32];
    var a_bf: [bf16; 32];
    var b_bf: [bf16; 32];
    var acc: [f32; 16];
    var i: u64 = 0;
    while i < 32 {
        a_f32[i] = cast((i % 8) + 1, f32);
        b_bf[i] = 2.0;
        i += 1;
    }
    pack_f32x16_to_bf16(&a_f32[0], &a_bf[0]);
    pack_f32x16_to_bf16(&a_f32[16], &a_bf[16]);

    i = 0;
    while i < 16 {
        acc[i] = 10.0;
        i += 1;
    }
    bf16_dot16(&acc[0], &a_bf[0], &b_bf[0]);

    // Lane k accumulates acc[k] + a[2k]*2 + a[2k+1]*2
    i = 0;
    while i < 16 {
        let exp: f32 = 10.0 + a_f32[i * 2] * 2.0 + a_f32[i * 2 + 1] * 2.0;
        if abs(acc[i] - exp) > 1.0e-2 { return 4; }
        i += 1;
    }

    var acc4: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    bf16_dot4(&acc4[0], &a_bf[0], &b_bf[0]);
    // Lane 0: 1 + 1*2 + 2*2 = 7
    if abs(acc4[0] - 7.0) > 1.0e-2 { return 5; }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_path = td_path / "bf16_dot.lane"
            asm_zen = td_path / "bf16_zen.s"
            asm_arm = td_path / "bf16_arm.s"
            src_path.write_text(src, encoding="utf-8")

            # 1. Native Zen 5 hardware execution
            p_nat = self._run_lane("run", str(src_path))
            self.assertEqual(p_nat.returncode, 0, msg=p_nat.stdout + p_nat.stderr)

            # 2. Portable fallback execution (--march=x86-64, no AVX512-BF16!)
            p_fb = self._run_lane("run", "--march=x86-64", str(src_path))
            self.assertEqual(p_fb.returncode, 0, msg=p_fb.stdout + p_fb.stderr)

            # 3. Verify Zen 4/5 hardware vdpbf16ps + vcvtneps2bf16 in asm & report
            rep_zen = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--march=znver4",
                "-o",
                str(asm_zen),
                "--report=json",
                check=True,
            )
            zen_text = asm_zen.read_text(encoding="utf-8")
            self.assertIn("vdpbf16ps", zen_text)
            self.assertIn("vcvtneps2bf16", zen_text)
            rz = json.loads(rep_zen.stdout)
            fn_z = [f for f in rz["functions"] if f["name"] == "bf16_dot16"][0]
            self.assertGreaterEqual(fn_z["codegen"]["fma_instruction_count"], 1)

            # 4. Verify ARM64 NEON hardware bfdot in cross-compiled asm & report
            rep_arm = self._run_lane(
                "build",
                str(src_path),
                "--emit-asm",
                "--target=aarch64-unknown-linux-gnu",
                "-o",
                str(asm_arm),
                "--report=json",
                check=True,
            )
            arm_text = asm_arm.read_text(encoding="utf-8")
            self.assertIn("bfdot", arm_text)
            ra = json.loads(rep_arm.stdout)
            fn_a = [f for f in ra["functions"] if f["name"] == "bf16_dot4"][0]
            self.assertGreaterEqual(fn_a["codegen"]["fma_instruction_count"], 1)

    I8_DOT_SRC = """
@inline(never)
fn dot4(acc: *i32, a: *const i8, b: *const i8) -> void {
    store_unaligned(acc, dot_i8(load_unaligned(i32x4, acc), load_unaligned(i8x16, a), load_unaligned(i8x16, b)));
}

@inline(never)
fn mm4(acc: *i32, a: *const i8, b: *const i8) -> void {
    store_unaligned(acc, matmul_i8(load_unaligned(i32x4, acc), load_unaligned(i8x16, a), load_unaligned(i8x16, b)));
}

fn main() -> i32 {
    var a: [i8; 16];
    var b: [i8; 16];
    var d: [i32; 4];
    var m: [i32; 4];
    var i: u64 = 0;
    while i < 16 {
        a[i] = cast(cast(i * 37, i32) - 128, i8);
        b[i] = cast(127 - cast(i * 51, i32), i8);
        i += 1;
    }
    a[3] = -128; b[3] = -128;
    i = 0;
    while i < 4 { d[i] = cast(i, i32) - 2; m[i] = 1000; i += 1; }
    dot4(&d[0], &a[0], &b[0]);
    mm4(&m[0], &a[0], &b[0]);
    i = 0;
    while i < 4 {
        var want_d: i32 = cast(i, i32) - 2;
        var want_m: i32 = 1000;
        var k: u64 = 0;
        while k < 4 { want_d += cast(a[i * 4 + k], i32) * cast(b[i * 4 + k], i32); k += 1; }
        k = 0;
        while k < 8 { want_m += cast(a[(i / 2) * 8 + k], i32) * cast(b[(i % 2) * 8 + k], i32); k += 1; }
        if d[i] != want_d { return 1; }
        if m[i] != want_m { return 2; }
        i += 1;
    }
    var t: [i8; 16];
    var q: [u8; 16];
    i = 0;
    while i < 16 { t[i] = cast(cast(i * 17, i32) - 128, i8); q[i] = cast(i * 29 + 5, u8); i += 1; }
    store_unaligned(&t[0], lookup16(load_unaligned(i8x16, &t[0]), load_unaligned(u8x16, &q[0])));
    i = 0;
    while i < 16 {
        if cast(t[i], i32) != cast(((i * 29 + 5) & 15) * 17, i32) - 128 { return 30 + cast(i, i32); }
        i += 1;
    }
    return 0;
}
"""

    # Every conversion from bf16. On ARM64 none may use fpext from bfloat: many uses of it crash the backend of LLVM 18
    BF16_WIDEN_SRC = """
@inline(never) fn to_f32(p: *const bf16) -> f32 { return cast(*p, f32); }
@inline(never) fn to_f64(p: *const bf16) -> f64 { return cast(*p, f64); }
@inline(never) fn to_f16(p: *const bf16) -> f16 { return cast(*p, f16); }
@inline(never) fn to_i32(p: *const bf16) -> i32 { return cast(*p, i32); }
@inline(never) fn to_f32x16(p: *const bf16) -> f32x16 { return cast(load_unaligned(bf16x16, p), f32x16); }

fn main() -> i32 {
    var bits: [u16; 16];
    var i: u64 = 0;
    while i < 16 { bits[i] = 0xC090; i += 1; } // -4.5
    let p: *const bf16 = cast(&bits[0], *const bf16);
    if to_f32(p) != -4.5 { return 1; }
    if to_f64(p) != -4.5 { return 2; }
    if cast(to_f16(p), f32) != -4.5 { return 3; }
    if to_i32(p) != -4 { return 4; }
    if hsum(to_f32x16(p)) != -72.0 { return 5; }
    return 0;
}
"""

    def test_bf16_widening(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "bf16_widen.lane"
            ll_arm = Path(td) / "bf16_arm.ll"
            src_path.write_text(self.BF16_WIDEN_SRC, encoding="utf-8")
            p = self._run_lane("run", str(src_path))
            self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
            self._run_lane("build", str(src_path), "--emit-ir", "--target=aarch64-unknown-linux-gnu", "-o", str(ll_arm), check=True)
            self.assertNotRegex(ll_arm.read_text(encoding="utf-8"), r"fpext [^\n]*bfloat")

    def test_dot_i8_and_matmul_i8(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "i8_dot.lane"
            asm_arm = Path(td) / "i8_arm.s"
            src_path.write_text(self.I8_DOT_SRC, encoding="utf-8")
            for march in ("native", "x86-64"):
                if march != "native" and not host_target_triple().startswith("x86_64"):
                    continue
                p = self._run_lane("run", f"--march={march}", str(src_path))
                self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
            self._run_lane("build", str(src_path), "--emit-asm", "--target=aarch64-unknown-linux-gnu", "-o", str(asm_arm), check=True)
            arm_text = asm_arm.read_text(encoding="utf-8")
            self.assertIn("sdot", arm_text)
            self.assertIn("smmla", arm_text)
            self.assertIn("tbl", arm_text)
            bad = Path(td) / "bad.lane"
            bad.write_text(
                "fn f(a: i32x4, b: u8x16) -> i32x4 { return dot_i8(a, b, b); }\nfn main() -> i32 { return 0; }\n", encoding="utf-8"
            )
            p_bad = self._run_lane("check", str(bad))
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertIn("dot_i8 expects", p_bad.stdout + p_bad.stderr)

    def test_v10_self_hosted_lanec_stage1_stage2_stage3_fixed_point_bootstrap(self) -> None:
        import hashlib
        import platform as _plat

        exe_ext = ".exe" if _plat.system() == "Windows" else ""
        lanec_main = ROOT / "lanec" / "main.lane"
        std_dir = ROOT / "std"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lanec1 = td_path / f"lanec1{exe_ext}"
            lanec2_ll = td_path / "lanec2.ll"
            lanec2 = td_path / f"lanec2{exe_ext}"
            lanec3_ll = td_path / "lanec3.ll"

            # Stage 0 (Python) -> Stage 1 (native lanec1, built WITH --check-alias!)
            p0 = self._run_lane("build", "--check-alias", str(lanec_main), "-o", str(lanec1))
            self.assertEqual(p0.returncode, 0, msg=p0.stdout + p0.stderr)

            # Stage 1 (lanec1) compiles itself -> lanec2.ll
            p1 = subprocess.run(
                [str(lanec1), str(lanec_main), "-o", str(lanec2_ll), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stdout + p1.stderr)
            self.assertTrue(lanec2_ll.is_file())

            # Link lanec2.ll -> native lanec2
            ir2_text = lanec2_ll.read_text(encoding="utf-8")
            invoke_clang(ir2_text, lanec2, mode="exe", opt="O2", march="native")

            # Stage 2 (lanec2) compiles itself -> lanec3.ll
            p2 = subprocess.run(
                [str(lanec2), str(lanec_main), "-o", str(lanec3_ll), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stdout + p2.stderr)
            self.assertTrue(lanec3_ll.is_file())

            # Fixed-point proof: Stage 2 IR == Stage 3 IR bit-for-bit!
            b2 = lanec2_ll.read_bytes()
            b3 = lanec3_ll.read_bytes()
            self.assertGreater(len(b2), 100_000)
            self.assertEqual(
                hashlib.sha256(b2).hexdigest(),
                hashlib.sha256(b3).hexdigest(),
                msg="Stage 2 and Stage 3 IR must be bit-for-bit identical!",
            )

            # Also verify Stage 2 lanec2 compiles & executes an independent user program
            sample = td_path / "sample.lane"
            sample.write_text(
                """
enum Op: u16 { Add = 1, Mul = 2 }
struct Pair { a: i64, b: i64 }
fn eval_op(op: Op, p: Pair) -> i64 {
    switch op {
        case Op.Add: { return p.a + p.b; }
        case Op.Mul: { return p.a * p.b; }
    }
    return 0;
}
fn main() -> i32 {
    var acc: i64 = 0;
    var i: i64 = 1;
    while i <= 5 {
        acc += eval_op(Op.Mul, Pair { a: i, b: i });
        i += 1;
    }
    // 1 + 4 + 9 + 16 + 25 = 55; + eval_op(Add, 10, 20) = 85
    acc += eval_op(Op.Add, Pair { a: 10, b: 20 });
    return select(acc == 85, 0, 1);
}
""",
                encoding="utf-8",
            )
            sample_ll = td_path / "sample.ll"
            sample_exe = td_path / f"sample{exe_ext}"
            ps = subprocess.run(
                [str(lanec2), str(sample), "-o", str(sample_ll), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(ps.returncode, 0, msg=ps.stdout + ps.stderr)
            invoke_clang(sample_ll.read_text(encoding="utf-8"), sample_exe, mode="exe", opt="O2", march="native")
            pr = subprocess.run([str(sample_exe)], capture_output=True, text=True)
            self.assertEqual(pr.returncode, 0, msg=pr.stdout + pr.stderr)

            # `--march native` must pick hardware BF16 exactly when the host has it (like the Python compiler)
            bf_src = td_path / "bf16_native.lane"
            bf_src.write_text(
                """
fn main() -> i32 {
    let acc: f32x16 = splat(f32x16, 0.0);
    let v: bf16x32 = splat(bf16x32, cast(1.5, bf16));
    return select(hsum(dot_bf16(acc, v, v)) == 72.0, 0, 1);
}
""",
                encoding="utf-8",
            )
            bf_ll = td_path / "bf16_native.ll"
            host_triple = host_target_triple()
            is_x86 = host_triple.startswith(("x86_64", "amd64"))
            for extra, want_hw in (
                (["--march", "native"], is_x86 and host_supports_avx512bf16()),
                (["--march", "native", "--target", host_triple], False),
                (["--march", "znver5"], is_x86),
            ):
                pb = subprocess.run(
                    [str(lanec2), str(bf_src), "-o", str(bf_ll), "--std-dir", str(std_dir), *extra],
                    capture_output=True,
                    text=True,
                    cwd=str(ROOT),
                )
                self.assertEqual(pb.returncode, 0, msg=pb.stdout + pb.stderr)
                has_hw = "avx512bf16.dpbf16ps" in bf_ll.read_text(encoding="utf-8")
                self.assertEqual(has_hw, want_hw, msg=f"{extra}")
            pn = subprocess.run(
                [str(lanec2), "run", str(bf_src), "--march", "native", "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(pn.returncode, 0, msg=pn.stdout + pn.stderr)

            i8_src = td_path / "i8_dot.lane"
            i8_src.write_text(self.I8_DOT_SRC, encoding="utf-8")
            pi = subprocess.run(
                [str(lanec2), "run", str(i8_src), "--std-dir", str(std_dir)], capture_output=True, text=True, cwd=str(ROOT)
            )
            self.assertEqual(pi.returncode, 0, msg=pi.stdout + pi.stderr)
            bf_src = td_path / "bf16_widen.lane"
            bf_ll = td_path / "bf16_widen_arm.ll"
            bf_src.write_text(self.BF16_WIDEN_SRC, encoding="utf-8")
            pb = subprocess.run(
                [str(lanec2), "run", str(bf_src), "--std-dir", str(std_dir)], capture_output=True, text=True, cwd=str(ROOT)
            )
            self.assertEqual(pb.returncode, 0, msg=pb.stdout + pb.stderr)
            subprocess.run(
                [str(lanec2), str(bf_src), "-o", str(bf_ll), "--std-dir", str(std_dir), "--target", "aarch64-unknown-linux-gnu"],
                check=True, capture_output=True, cwd=str(ROOT),
            )
            self.assertNotRegex(bf_ll.read_text(encoding="utf-8"), r"fpext [^\n]*bfloat")

    def test_v11_lanec_stage2_compiles_simd_union_atomics_gather_bf16_and_threadpool(self) -> None:
        """Stage 2 self-hosted lanec2 compiles & executes full v0.9.1 feature set + std/thread."""
        import platform as _plat

        exe_ext = ".exe" if _plat.system() == "Windows" else ""
        lanec_main = ROOT / "lanec" / "main.lane"
        std_dir = ROOT / "std"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lanec1 = td_path / f"lanec1{exe_ext}"
            lanec2_ll = td_path / "lanec2.ll"
            lanec2 = td_path / f"lanec2{exe_ext}"

            p0 = self._run_lane("build", "--check-alias", str(lanec_main), "-o", str(lanec1))
            self.assertEqual(p0.returncode, 0, msg=p0.stdout + p0.stderr)
            p1 = subprocess.run(
                [str(lanec1), str(lanec_main), "-o", str(lanec2_ll), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stdout + p1.stderr)
            invoke_clang(lanec2_ll.read_text(encoding="utf-8"), lanec2, mode="exe", opt="O2", march="native")

            full_src = td_path / "v11_full.lane"
            full_src.write_text(
                """
import "std/thread.lane";

const LUT: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
const SCALE4: f32x4 = [2.0, 2.0, 2.0, 2.0];

union Bits32 {
    f: f32,
    u: u32,
}

struct ParCtx {
    counter: i64,
}

fn worker_fn(ctx: *u8, wid: u64) -> void {
    let pc: *alias ParCtx = cast(ctx, *alias ParCtx);
    let _old: i64 = atomic_add(&pc.counter, cast(wid + 1, i64), seq_cst);
}

@cc(fast)
fn tail_sum(n: i64, acc: i64) -> i64 {
    if @unlikely(n <= 0) { return acc; }
    musttail return tail_sum(n - 1, acc + n);
}

fn add_one(x: i64) -> i64 { return x + 1; }

@fastmath
fn simd_kernel(out_sum: *f32) -> i32 {
    // 1. const array + const vec + f32x4 fma + hsum + rsqrt_approx
    let v0: f32x4 = load_unaligned(f32x4, &LUT[0]);
    let v1: f32x4 = fma(v0, SCALE4, splat(f32x4, 1.0)); // [3, 5, 7, 9]
    let s1: f32 = hsum(v1); // 24.0
    if abs(s1 - 24.0) > 0.01 { return 10; }

    let rsq: f32x4 = rsqrt_approx(splat(f32x4, 4.0)); // ~0.5
    if abs(extract(rsq, 0) - 0.5) > 0.01 { return 11; }

    // 2. f32x8 gather / scatter / compress_store / mask / bitmask
    var tbl: [f32; 8] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let idx: i32x8 = [7, 5, 3, 1, 0, 2, 4, 6];
    let active: mask8 = idx > splat(i32x8, 2); // lanes 0,1,2,6,7 -> [80,60,40,50,70]
    if !any(active) || all(active) { return 12; }
    if popcnt(bitmask(active)) != 5 { return 13; }

    let g: f32x8 = gather(f32x8, &tbl[0], idx, active, splat(f32x8, 0.0));
    if abs(hsum(g) - 300.0) > 0.01 { return 14; }

    var comp: [f32; 8];
    compress_store(&comp[0], g, active);
    if abs(comp[0] - 80.0) > 0.01 || abs(comp[4] - 70.0) > 0.01 { return 15; }

    var dst: [f32; 8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    scatter(&dst[0], idx, splat(f32x8, 9.0), active);
    if abs(dst[7] - 9.0) > 0.01 || abs(dst[0]) > 0.01 { return 16; }

    // 3. f16 + bf16 + runtime cast(f32x8, bf16x8) + dot_bf16
    let h: f16 = cast(3.5, f16);
    if abs(cast(h, f32) - 3.5) > 0.01 { return 17; }
    let a_f32: f32x8 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let a_bf: bf16x8 = cast(a_f32, bf16x8);
    let b_bf: bf16x8 = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let d4: f32x4 = dot_bf16(splat(f32x4, 0.0), a_bf, b_bf);
    // lane0=1*2+2*1=4, lane1=3+4=7, lane2=5+6=11, lane3=7+8=15 => sum=37
    if abs(hsum(d4) - 37.0) > 0.05 { return 18; }

    *out_sum = s1 + hsum(d4);
    return 0;
}

fn main() -> i32 {
    // 1. SIMD + gather/scatter + compress_store + f16/bf16/dot_bf16
    var sm: f32 = 0.0;
    let rc: i32 = simd_kernel(&sm);
    if rc != 0 { return rc; }

    // 2. Union punning
    var b: Bits32 = Bits32 { f: 1.0 };
    if b.u != 0x3F800000 { return 20; }

    // 3. Bit ops
    if clz(cast(1, u32)) != 31 { return 21; }
    if ctz(cast(16, u32)) != 4 { return 22; }
    if bswap(cast(0x12345678, u32)) != 0x78563412 { return 23; }
    if rotl(cast(0x80000001, u32), 1) != 3 { return 24; }
    if rotr(cast(3, u32), 1) != 0x80000001 { return 25; }

    // 4. Atomics + fence (both explicit and default ordering)
    var av: i64 = 10;
    let _p1: i64 = atomic_add(&av, 5, seq_cst);
    let _p2: i64 = atomic_sub(&av, 3);
    let _p3: bool = atomic_cas(&av, 12, 42, seq_cst);
    if !_p3 { return 26; }
    fence(seq_cst);
    if atomic_load(&av, acquire) != 42 { return 26; }

    // 5. musttail + indirect call
    if tail_sum(100, 0) != 5050 { return 27; }
    let fp: fn(i64) -> i64 = add_one;
    if fp(41) != 42 { return 28; }

    // 6. Multi-threaded std/thread ThreadPool
    var pc: ParCtx = ParCtx { counter: 0 };
    var pool: ThreadPool = thread_pool_create(4);
    thread_pool_run(&pool, worker_fn, cast(&pc, *alias u8));
    thread_pool_destroy(&pool);
    // 1 + 2 + 3 + 4 = 10
    if pc.counter != 10 { return 29; }

    return 0;
}
""",
                encoding="utf-8",
            )
            full_ll = td_path / "v11_full.ll"
            full_exe = td_path / f"v11_full{exe_ext}"
            pf = subprocess.run(
                [str(lanec2), str(full_src), "-o", str(full_ll), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(pf.returncode, 0, msg=pf.stdout + pf.stderr)
            link_libs = ["pthread"] if _plat.system() != "Windows" else None
            invoke_clang(full_ll.read_text(encoding="utf-8"), full_exe, mode="exe", opt="O2", march="native", link_libs=link_libs)
            pr = subprocess.run([str(full_exe)], capture_output=True, text=True)
            self.assertEqual(pr.returncode, 0, msg=f"exit={pr.returncode} out={pr.stdout} err={pr.stderr}")

            # Also verify --march znver5 emits hardware vdpbf16ps intrinsic from Stage 2 lanec2!
            bf_ll = td_path / "v11_znver5.ll"
            pbf = subprocess.run(
                [str(lanec2), str(full_src), "--march", "znver5", "-o", str(bf_ll), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(pbf.returncode, 0, msg=pbf.stdout + pbf.stderr)
            self.assertIn("@llvm.x86.avx512bf16.dpbf16ps.128", bf_ll.read_text(encoding="utf-8"))

    def test_v12_standalone_lanec_zero_python_build_run_check_and_shared_lib(self) -> None:
        """Standalone lanec v1.2 drives clang directly: build self, check, --emit-shared, --emit-asm, and run -- args."""
        import ctypes
        import platform as _plat

        is_win = _plat.system() == "Windows"
        exe_ext = ".exe" if is_win else ""
        dll_ext = ".dll" if is_win else ".so"
        lanec_main = ROOT / "lanec" / "main.lane"
        std_dir = ROOT / "std"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lanec1 = td_path / f"lanec1{exe_ext}"
            lanec2 = td_path / f"lanec2{exe_ext}"

            # Stage 0 -> Stage 1 (with --check-alias!)
            p0 = self._run_lane("build", "--check-alias", str(lanec_main), "-o", str(lanec1))
            self.assertEqual(p0.returncode, 0, msg=p0.stdout + p0.stderr)

            # Stage 1 -> Stage 2 directly via `lanec1 build` (ZERO Python!)
            p1 = subprocess.run(
                [str(lanec1), "build", str(lanec_main), "-o", str(lanec2), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stdout + p1.stderr)
            self.assertTrue(lanec2.is_file())

            # 1. `lanec2 run` with forwarded `--` args & non-zero/zero exit codes
            cli_src = td_path / "echo_args.lane"
            cli_src.write_text(
                """
extern "C" fn printf(fmt: *const u8, ...) -> i32;
fn main(argc: i32, argv: **u8) -> i32 {
    printf("argc=%d %s %s\\n", argc, argv[1], argv[2]);
    return select(argc == 3, 0, 7);
}
""",
                encoding="utf-8",
            )
            pchk = subprocess.run(
                [str(lanec2), "check", str(cli_src), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(pchk.returncode, 0, msg=pchk.stdout + pchk.stderr)
            self.assertIn("lanec: OK", pchk.stdout)

            prun = subprocess.run(
                [str(lanec2), "run", str(cli_src), "--std-dir", str(std_dir), "--", "hello", "lane"],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(prun.returncode, 0, msg=prun.stdout + prun.stderr)
            self.assertEqual(prun.stdout.strip(), "argc=3 hello lane")

            # 2. `lanec2 build --emit-shared` -> native DLL / .so called via ctypes
            lib_src = td_path / "mylib.lane"
            lib_src.write_text(
                """
@export
fn fast_dot4(a: *const f32, b: *const f32) -> f32 {
    let va: f32x4 = load_unaligned(f32x4, a);
    let vb: f32x4 = load_unaligned(f32x4, b);
    return hsum(va * vb);
}
""",
                encoding="utf-8",
            )
            lib_out = td_path / f"mylib{dll_ext}"
            psh = subprocess.run(
                [str(lanec2), "build", str(lib_src), "--emit-shared", "-o", str(lib_out), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(psh.returncode, 0, msg=psh.stdout + psh.stderr)
            self.assertTrue(lib_out.is_file())

            cdll = ctypes.CDLL(str(lib_out))
            cdll.fast_dot4.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
            cdll.fast_dot4.restype = ctypes.c_float
            a_arr = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
            b_arr = (ctypes.c_float * 4)(10.0, 20.0, 30.0, 40.0)
            self.assertAlmostEqual(cdll.fast_dot4(a_arr, b_arr), 300.0, places=3)

            # Release DLL handle on Windows before TemporaryDirectory cleanup
            if is_win:
                import _ctypes
                _ctypes.FreeLibrary(cdll._handle)

            # 3. `lanec2 build --emit-asm`
            asm_out = td_path / "mylib.s"
            pasm = subprocess.run(
                [str(lanec2), "build", str(lib_src), "--emit-asm", "-o", str(asm_out), "--std-dir", str(std_dir)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(pasm.returncode, 0, msg=pasm.stdout + pasm.stderr)
            self.assertIn("fast_dot4", asm_out.read_text(encoding="utf-8"))


    GPU_TARGET = "nvptx64-nvidia-cuda"
    GPU_KERNEL = """
extern "C" fn host_only(x: f32) -> f32;
fn unused_helper(x: f32) -> f32 { return host_only(x); }
fn scale(x: f32) -> f32 { return x * 2.0; }

@cfg(gpu)
@kernel
fn double_all(dst: *f32, src: *const f32, n: u32) -> void {
    let i: u32 = gpu_global_id(0);
    if i < n { dst[i] = scale(src[i]) + cast(gpu_local_id(1) + gpu_group_id(2), f32); }
}
"""

    def test_gpu_kernel_ir_and_errors(self) -> None:
        _, ir, _ = compile_source(self.GPU_KERNEL, target_triple=self.GPU_TARGET)
        self.assertIn("define ptx_kernel void @double_all(ptr noalias %arg.dst, ptr noalias readonly %arg.src", ir)
        self.assertIn("define internal float @scale", ir)
        for sreg in ("ctaid.x", "ntid.x", "tid.x", "tid.y", "ctaid.z"):
            self.assertIn(f"declare i32 @llvm.nvvm.read.ptx.sreg.{sreg}()", ir)

        # @cfg(gpu) removes the kernel from a CPU build
        _, host_ir, _ = compile_source(self.GPU_KERNEL)
        self.assertNotIn("double_all", host_ir)

        bad_sources = {
            "must return void": "@kernel fn k() -> i32 { return 0; }",
            "literal 0, 1 or 2": "@kernel fn k() -> void { let i: u32 = gpu_global_id(3); }",
            "launched from the host": "@kernel fn a() -> void { } @kernel fn b() -> void { a(); }",
        }
        for message, src in bad_sources.items():
            with self.subTest(message), self.assertRaises(TypeError_) as ctx:
                compile_source(src, target_triple=self.GPU_TARGET)
            self.assertIn(message, str(ctx.exception))
        for src in ("@kernel fn k() -> void { }", "fn f() -> u32 { return gpu_local_id(0); }"):
            with self.subTest(src), self.assertRaises(TypeError_) as ctx:
                compile_source(src)
            self.assertIn("requires a GPU target", str(ctx.exception))

    def test_gpu_shared_memory_and_barrier_ir_and_errors(self) -> None:
        src = """
fn sync() -> void { gpu_barrier(); }
@kernel
fn reverse_groups(dst: *f32, src: *const f32) -> void {
    let t: *f32 = gpu_shared([f32; 64]);
    let u: *u8 = gpu_shared([u8; 8]);
    let i: u32 = gpu_local_id(0);
    t[i] = src[i];
    u[i % 8] = 1;
    sync();
    dst[i] = t[63 - i];
}
"""
        _, ir, _ = compile_source(src, target_triple=self.GPU_TARGET)
        self.assertRegex(ir, r"@\.shared\.\d+ = internal addrspace\(3\) global \[64 x float\] undef, align 16")
        self.assertRegex(ir, r"@\.shared\.\d+ = internal addrspace\(3\) global \[8 x i8\] undef, align 16")
        # Without `convergent`, LLVM may move or duplicate calls that reach a barrier
        self.assertIn("define internal void @sync() convergent", ir)
        self.assertIn("call void @llvm.nvvm.barrier0()", ir)

        for bad in ("gpu_shared(f32)", "gpu_barrier(1)"):
            with self.subTest(bad), self.assertRaises(TypeError_):
                compile_source(f"@kernel fn k() -> void {{ {bad}; }}", target_triple=self.GPU_TARGET)
        for bad in ("gpu_shared([f32; 4])", "gpu_barrier()"):
            with self.subTest(bad), self.assertRaises(TypeError_) as ctx:
                compile_source(f"fn f() -> void {{ {bad}; }}")
            self.assertIn("requires a GPU target", str(ctx.exception))

    AMD_TARGET = "amdgcn-amd-amdhsa"

    def test_amd_gpu_ir_and_cfg(self) -> None:
        src = """
@cfg(nvptx)
fn only_nvidia() -> void { }
@cfg(amdgpu)
fn only_amd() -> void { }
@kernel
fn k(dst: *u32) -> void {
    let t: *u32 = gpu_shared([u32; 64]);
    t[gpu_local_id(0)] = gpu_group_id(1);
    gpu_barrier();
    dst[gpu_global_id(0)] = t[0] + gpu_group_count(2) + gpu_local_size(1);
}
"""
        _, ir, _ = compile_source(src, target_triple=self.AMD_TARGET)
        self.assertIn("define protected amdgpu_kernel void @k(ptr noalias %arg.dst) convergent", ir)
        self.assertIn("@only_amd", ir)
        self.assertNotIn("@only_nvidia", ir)
        self.assertNotIn("nvvm", ir)
        # Every stack slot is in the private address space
        self.assertEqual(ir.count(" = alloca "), ir.count(", addrspace(5)\n"))
        self.assertRegex(ir, r"addrspace\(4\) %hidden\d+, i64 8\n.*load i32")  # gpu_group_count(2)
        self.assertRegex(ir, r"addrspace\(4\) %hidden\d+, i64 14\n.*load i16")  # gpu_local_size(1)
        fence = r'  fence syncscope\("workgroup"\) seq_cst\n'
        self.assertRegex(ir, fence + r"  call void @llvm\.amdgcn\.s\.barrier\(\)\n" + fence)
        self.assertIn('!"amdhsa_code_object_version", i32 500', ir)

    @unittest.skipUnless(os.name == "nt", "links with the libraries of Visual Studio")
    def test_windows_arm64_link(self) -> None:
        target = "aarch64-pc-windows-msvc"
        has_libs = any("MSVC" in Path(d).parts for d in find_windows_msvc_lib_dirs("arm64"))
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lanec = td_path / "lanec.exe"
            p = self._run_lane("build", str(ROOT / "lanec" / "main.lane"), "-o", str(lanec))
            self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
            src = td_path / "hello.lane"
            src.write_text(
                'extern "C" fn printf(f: *const u8, ...) -> i32;\nfn main() -> i32 { printf("hello\\n"); return 0; }\n',
                encoding="utf-8",
            )

            def run_lanec(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run([str(lanec), *args], capture_output=True, text=True, cwd=str(ROOT))

            for name, run in (("python", self._run_lane), ("lanec", run_lanec)):
                with self.subTest(compiler=name):
                    exe = td_path / f"hello_{name}.exe"
                    p = run("build", str(src), "--target", target, "-o", str(exe))
                    if not has_libs:
                        self.assertNotEqual(p.returncode, 0)
                        self.assertIn("add the MSVC arm64 build tools", p.stdout + p.stderr)
                        self.assertNotIn("machine type x64 conflicts", p.stdout + p.stderr)
                        continue
                    self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                    data = exe.read_bytes()
                    pe = int.from_bytes(data[60:64], "little")
                    self.assertEqual(data[pe + 4 : pe + 6], b"\x64\xaa")  # IMAGE_FILE_MACHINE_ARM64

    def test_kernel_max_group_size(self) -> None:
        exe_ext = ".exe" if os.name == "nt" else ""
        marks = {self.GPU_TARGET: "", self.AMD_TARGET: '"amdgpu-flat-work-group-size"="1,256" '}
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lanec = td_path / f"lanec{exe_ext}"
            p = self._run_lane("build", str(ROOT / "lanec" / "main.lane"), "-o", str(lanec))
            self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
            src = td_path / "k.lane"
            out = td_path / "k.ll"

            def run_lanec(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run([str(lanec), *args], capture_output=True, text=True, cwd=str(ROOT))

            for name, run in (("python", self._run_lane), ("lanec", run_lanec)):
                for target, mark in marks.items():
                    with self.subTest(compiler=name, target=target):
                        src.write_text("@kernel(256) fn a() -> void { } @kernel fn b() -> void { }", encoding="utf-8")
                        p = run("build", str(src), "--target", target, "--emit-ir", "-o", str(out))
                        self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                        ir = out.read_text(encoding="utf-8")
                        self.assertIn(f"@a() convergent {mark}{{", ir)
                        self.assertIn("@b() convergent {", ir)
                for bad in ("@kernel(0)", "@kernel(1025)", "@kernel(big)", "@kernel()", "@inline(4)"):
                    with self.subTest(compiler=name, attr=bad):
                        src.write_text(f"{bad} fn k() -> void {{ }}", encoding="utf-8")
                        p = run("build", str(src), "--target", self.AMD_TARGET, "-o", str(out))
                        self.assertEqual(p.returncode, 1, msg=p.stdout + p.stderr)
                        self.assertIn("argument", p.stdout + p.stderr)

    def test_amd_gpu_both_compilers_and_examples_match_cpu(self) -> None:
        exe_ext = ".exe" if os.name == "nt" else ""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lanec = td_path / f"lanec{exe_ext}"
            p0 = self._run_lane("build", str(ROOT / "lanec" / "main.lane"), "-o", str(lanec))
            self.assertEqual(p0.returncode, 0, msg=p0.stdout + p0.stderr)

            def run_lanec(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run([str(lanec), *args], capture_output=True, text=True, cwd=str(ROOT))

            src = td_path / "double.lane"
            src.write_text(self.GPU_KERNEL, encoding="utf-8")
            for name, run in (("python", self._run_lane), ("lanec", run_lanec)):
                with self.subTest(compiler=name):
                    # The default output is <input>.ll: the driver makes the machine code
                    p = run("build", str(src), "--target", self.AMD_TARGET)
                    self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                    ll_path = src.with_suffix(".ll")
                    ir = ll_path.read_text(encoding="utf-8")
                    ll_path.unlink()
                    self.assertIn("define protected amdgpu_kernel void @double_all(", ir)
                    self.assertIn("@llvm.amdgcn.workgroup.id.z()", ir)
                    self.assertEqual(ir.count(" = alloca "), ir.count(", addrspace(5)\n"))
                    for args in (("run", str(src)), ("build", str(src), "--emit-obj"), ("build", str(src), "--emit-asm")):
                        p = run(*args, "--target", self.AMD_TARGET)
                        self.assertEqual(p.returncode, 1, msg=p.stdout + p.stderr)

                    for example, checks in (("gpu_nbody", 2), ("gpu_gemm", 3)):
                        ex_dir = ROOT / "examples" / example
                        kernel_ll = td_path / f"{example}_{name}.ll"
                        p = run("build", str(ex_dir / "kernel.lane"), "--target", self.AMD_TARGET, "-o", str(kernel_ll))
                        self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                        host = td_path / f"{example}_{name}{exe_ext}"
                        p = run("build", str(ex_dir / "main.lane"), "-o", str(host))
                        self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                        p = subprocess.run([str(host), str(kernel_ll), "amd"], capture_output=True, text=True)
                        if "gpu_open failed" in p.stdout:
                            continue  # no AMD GPU on this machine
                        self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                        self.assertEqual(p.stdout.count(" OK"), checks, msg=p.stdout)

    def test_gpu_both_compilers_build_ptx_and_examples_match_cpu(self) -> None:
        exe_ext = ".exe" if os.name == "nt" else ""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lanec = td_path / f"lanec{exe_ext}"
            p0 = self._run_lane("build", str(ROOT / "lanec" / "main.lane"), "-o", str(lanec))
            self.assertEqual(p0.returncode, 0, msg=p0.stdout + p0.stderr)

            def run_lanec(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run([str(lanec), *args], capture_output=True, text=True, cwd=str(ROOT))

            src = td_path / "double.lane"
            src.write_text(self.GPU_KERNEL, encoding="utf-8")
            for name, run in (("python", self._run_lane), ("lanec", run_lanec)):
                with self.subTest(compiler=name):
                    # The default output is <input>.ptx, without helpers that no kernel uses
                    p = run("build", str(src), "--target", self.GPU_TARGET)
                    if "No available targets" in p.stdout + p.stderr or "unable to create target" in p.stdout + p.stderr:
                        self.skipTest("this clang cannot generate PTX")
                    self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                    ptx_path = src.with_suffix(".ptx")
                    ptx = ptx_path.read_text(encoding="utf-8")
                    ptx_path.unlink()
                    self.assertIn(".entry double_all(", ptx)
                    self.assertNotIn("host_only", ptx)

                    for args in (("run", str(src)), ("build", str(src), "--emit-obj")):
                        p = run(*args, "--target", self.GPU_TARGET)
                        self.assertEqual(p.returncode, 1, msg=p.stdout + p.stderr)
                    p = run("build", str(src), "--target", self.GPU_TARGET, "--emit-ir", "-o", str(td_path / "double.ll"))
                    self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                    self.assertIn("define ptx_kernel void @double_all", (td_path / "double.ll").read_text(encoding="utf-8"))

                    for example, checks in (("gpu_nbody", 2), ("gpu_gemm", 3)):
                        ex_dir = ROOT / "examples" / example
                        kernel_ptx = td_path / f"{example}_{name}.ptx"
                        p = run("build", str(ex_dir / "kernel.lane"), "--target", self.GPU_TARGET, "-o", str(kernel_ptx))
                        self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                        host = td_path / f"{example}_{name}{exe_ext}"
                        p = run("build", str(ex_dir / "main.lane"), "-o", str(host))
                        self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                        p = subprocess.run([str(host), str(kernel_ptx)], capture_output=True, text=True)
                        if "gpu_open failed" in p.stdout:
                            continue  # no NVIDIA GPU on this machine
                        self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
                        self.assertEqual(p.stdout.count(" OK"), checks, msg=p.stdout)

            for src_text in (
                "@kernel fn k() -> void { }",
                "fn f() -> u32 { return gpu_local_id(0); }",
                "fn f() -> void { gpu_barrier(); }",
                "fn f() -> void { let t: *f32 = gpu_shared([f32; 4]); }",
            ):
                src.write_text(src_text, encoding="utf-8")
                p = run_lanec("check", str(src))
                self.assertEqual(p.returncode, 1, msg=p.stdout)
                self.assertIn("GPU target", p.stdout)


if __name__ == "__main__":
    unittest.main()
