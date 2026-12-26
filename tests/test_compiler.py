"""End-to-end test suite for Lane v0.1 compiler."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from lane.checker import TypeError_
from lane.cli import compile_source, invoke_clang
from lane.report import build_report


ROOT = Path(__file__).resolve().parent.parent
LANE_BIN = ROOT / "bin" / "lane"


class LaneCompilerTests(unittest.TestCase):
    def _compile_and_run(self, src: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "test.lane"
            exe_path = Path(td) / "test_bin"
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
        extern "C" fn printf(fmt: *const u8, a: f64, b: i32) -> i32;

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
            proc = subprocess.run(
                [str(LANE_BIN), "build", str(src_path), "--emit-obj", "-o", str(obj_path), "--report=json"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(obj_path.exists())
            rep = json.loads(proc.stdout)
            fn_rep = rep["functions"][0]
            self.assertEqual(fn_rep["name"], "integrate_x")
            self.assertGreater(fn_rep["codegen"]["simd_instruction_count"], 0)
            self.assertGreater(fn_rep["codegen"]["fma_instruction_count"], 0)
            self.assertEqual(fn_rep["codegen"]["register_spills_and_reloads"], 0)

    def test_v02_simd_masks_select_bitmask_any_all_shuffle_abs(self) -> None:
        src = """
        extern "C" fn printf(fmt: *const u8, a: u32, b: i32, c: i32, d: f64, e: f64) -> i32;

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


if __name__ == "__main__":
    unittest.main()
