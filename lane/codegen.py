"""LLVM IR code generator for Lane v0.1."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import platform
import struct
import subprocess
from typing import Optional

from .ast_nodes import (
    ArrayLitExpr,
    AssignStmt,
    BinaryExpr,
    BlockStmt,
    BoolLitExpr,
    BreakStmt,
    CallExpr,
    CompoundAssignStmt,
    ContinueStmt,
    Expr,
    ExprStmt,
    ExternFnDecl,
    FieldExpr,
    FloatLitExpr,
    FnDecl,
    IdentExpr,
    IfStmt,
    IndexExpr,
    IndirectCallExpr,
    IntLitExpr,
    LoopStmt,
    NullLitExpr,
    ReturnStmt,
    Stmt,
    StrLitExpr,
    StructLitExpr,
    SwitchStmt,
    TypeNode,
    UnaryExpr,
    VarDeclStmt,
    WhileStmt,
)
from .checker import GPU_INDEX_BUILTINS, CheckedProgram, ConstInfo, FnSig
from .types import (
    ArrayType,
    BOOL,
    BoolType,
    GPU_TARGETS,
    EnumType,
    FloatType,
    FnPtrType,
    IntType,
    LaneType,
    MaskType,
    PtrType,
    StructType,
    UnionType,
    VecType,
    VoidType,
)


GPU_SREGS = {"gpu_local_id": "tid", "gpu_local_size": "ntid", "gpu_group_id": "ctaid", "gpu_group_count": "nctaid"}


@lru_cache(maxsize=1)
def host_target_triple() -> str:
    clang_exe = "clang"
    if platform.system() == "Windows":
        import shutil
        from pathlib import Path
        found = shutil.which("clang")
        if found:
            clang_exe = found
        elif Path(r"C:\Program Files\LLVM\bin\clang.exe").is_file():
            clang_exe = r"C:\Program Files\LLVM\bin\clang.exe"
    try:
        proc = subprocess.run([clang_exe, "-dumpmachine"], capture_output=True, text=True, timeout=3)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    system = platform.system()
    machine = platform.machine().lower()
    arch = "x86_64" if machine in ("x86_64", "amd64") else ("aarch64" if machine in ("aarch64", "arm64") else machine)
    if system == "Windows":
        return f"{arch}-pc-windows-msvc"
    if system == "Darwin":
        return f"{arch}-apple-darwin"
    return f"{arch}-pc-linux-gnu"


@lru_cache(maxsize=1)
def host_supports_avx512bf16() -> bool:
    clang_exe = "clang"
    if platform.system() == "Windows":
        import shutil
        from pathlib import Path
        found = shutil.which("clang")
        if found:
            clang_exe = found
        elif Path(r"C:\Program Files\LLVM\bin\clang.exe").is_file():
            clang_exe = r"C:\Program Files\LLVM\bin\clang.exe"
    try:
        proc = subprocess.run(
            [clang_exe, "-march=native", "-dM", "-E", "-x", "c", "-"],
            input="",
            capture_output=True,
            text=True,
            timeout=3,
        )
        return proc.returncode == 0 and "__AVX512BF16__" in proc.stdout
    except Exception:
        return False


AVX512_BF16_MARCHES = {
    "znver4",
    "znver5",
    "sapphirerapids",
    "emeraldrapids",
    "graniterapids",
    "graniterapids-d",
    "cooperlake",
    "diamondrapids",
}


def format_llvm_float(val: float, bits: int, is_bfloat: bool = False) -> str:
    if is_bfloat:
        u32 = struct.unpack(">I", struct.pack(">f", val))[0]
        if (u32 & 0x7FFF_FFFF) > 0x7F80_0000:
            raw16 = (u32 >> 16) | 0x0040
        else:
            rounding = 0x7FFF + ((u32 >> 16) & 1)
            raw16 = ((u32 + rounding) >> 16) & 0xFFFF
        return f"0xR{raw16:04X}"
    if bits == 16:
        raw16 = struct.unpack(">H", struct.pack(">e", val))[0]
        return f"0xH{raw16:04X}"
    if bits == 32:
        # Round to exact IEEE-754 float32, then promote to double for LLVM hex format
        f32 = struct.unpack(">f", struct.pack(">f", val))[0]
        raw = struct.unpack(">Q", struct.pack(">d", f32))[0]
        return f"0x{raw:016X}"
    raw = struct.unpack(">Q", struct.pack(">d", val))[0]
    return f"0x{raw:016X}"


def llvm_intrinsic_type_suffix(ty: LaneType) -> str:
    if isinstance(ty, FloatType):
        return "bf16" if ty.is_bfloat else f"f{ty.bits}"
    if isinstance(ty, IntType):
        return f"i{ty.bits}"
    if isinstance(ty, VecType) and isinstance(ty.elem, FloatType):
        ef = "bf16" if ty.elem.is_bfloat else f"f{ty.elem.bits}"
        return f"v{ty.lanes}{ef}"
    if isinstance(ty, VecType) and isinstance(ty.elem, IntType):
        return f"v{ty.lanes}i{ty.elem.bits}"
    raise ValueError(f"unsupported intrinsic type {ty}")


@dataclass
class LocalSlot:
    reg: str
    ty: LaneType


class CodeGen:
    def __init__(
        self,
        checked: CheckedProgram,
        faithful_loops: bool = True,
        check_alias: bool = False,
        target_triple: str | None = None,
        march: str | None = None,
    ) -> None:
        self.checked = checked
        self.faithful_loops = faithful_loops
        self.check_alias = check_alias
        self.target_triple = target_triple or host_target_triple()
        self.is_gpu = self.target_triple.lower().startswith(GPU_TARGETS)
        self.is_amd_gpu = self.target_triple.lower().startswith("amdgcn")
        self.march = march
        self.lines: list[str] = []
        self.intrinsics: dict[str, str] = {}
        self.str_globals: list[tuple[str, bytes]] = []
        self.str_counter = 0

        # Per-function state
        self.reg_counter = 0
        self.label_counter = 0
        self.entry_allocas: list[str] = []
        self.body_lines: list[str] = []
        self.scopes: list[dict[str, LocalSlot]] = []
        self.loop_stack: list[tuple[str, str]] = []  # (continue_label, break_label)
        self.terminated = False
        self.current_label = "entry"
        self.current_fn_sig: Optional[FnSig] = None
        self.fn_accessed_fields: dict[str, set[tuple[str, str]]] = {}
        if self.check_alias:
            self.fn_accessed_fields = self._compute_transitive_accessed_fields()

    def generate(self) -> str:
        header = [
            "; Generated by Lane v0.9 compiler",
            f'target triple = "{self.target_triple}"',
            "",
        ]

        # Struct & Union definitions (packed so our explicit layouts define exact bytes)
        type_defs: list[str] = []
        for st in self.checked.structs.values():
            members = ", ".join(st.llvm_member_types)
            type_defs.append(f"{st.llvm_ir()} = type <{{ {members} }}>")
        for ut in self.checked.unions.values():
            type_defs.append(f"{ut.llvm_ir()} = type {{ [{ut.total_size} x i8] }}")
        if type_defs:
            type_defs.append("")

        # Read-only module const array globals
        const_defs: list[str] = []
        for ci in self.checked.consts.values():
            if isinstance(ci.ty, ArrayType):
                agg = self._format_const_value(ci.ty, ci.value)
                const_defs.append(
                    f"@.const.{ci.name} = private unnamed_addr constant {ci.ty.llvm_ir()} {agg}, align {ci.ty.align()}"
                )
        if const_defs:
            const_defs.append("")

        # Extern function declarations
        extern_defs: list[str] = []
        for ex in self.checked.program.extern_fns:
            sig = self.checked.fn_sigs[ex.name]
            extern_defs.append(self._format_extern_decl(sig))
        if extern_defs:
            extern_defs.append("")

        # Function bodies
        fn_blocks: list[str] = []
        for fn in self.checked.program.fns:
            fn_blocks.append(self._gen_fn(fn))
            fn_blocks.append("")

        # String globals
        str_defs: list[str] = []
        for gname, raw in self.str_globals:
            escaped = "".join(f"\\{b:02X}" for b in raw)
            str_defs.append(
                f'{gname} = private unnamed_addr constant [{len(raw)} x i8] c"{escaped}", align 1'
            )
        if str_defs:
            str_defs.append("")

        # Intrinsic declarations
        intr_defs = list(self.intrinsics.values())
        if intr_defs:
            intr_defs.append("")

        # Metadata for non-temporal stores, fastmath attribute groups, and faithful loop lowering
        attr_groups = [
            'attributes #0 = { "approx-func-fp-math"="true" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "reciprocal-estimates"="all:1" }',
            'attributes #1 = { "approx-func-fp-math"="true" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "reciprocal-estimates"="all:0" }',
            'attributes #2 = { "reciprocal-estimates"="all:0" }',
            f'attributes #3 = {{ "target-features"="{self._arm_dot_features()}" }}' if self._arm_dot_features() else "",
            "",
        ]
        meta = [
            "!0 = !{i32 1}",
            '!1 = distinct !{!1, !2, !3}',
            '!2 = !{!"llvm.loop.vectorize.enable", i1 false}',
            '!3 = !{!"llvm.loop.unroll.disable"}',
        ]
        if self.is_amd_gpu:
            # Version 5 puts the group sizes where _gen_gpu_index reads them
            meta += ["!llvm.module.flags = !{!4}", '!4 = !{i32 1, !"amdhsa_code_object_version", i32 500}']

        return "\n".join(header + type_defs + const_defs + str_defs + extern_defs + fn_blocks + intr_defs + attr_groups + meta) + "\n"

    def _format_const_value(self, ty: LaneType, val: object, storage: bool = False) -> str:
        if isinstance(ty, (IntType, EnumType)):
            return str(int(val))  # type: ignore[arg-type]
        if isinstance(ty, FloatType):
            return format_llvm_float(float(val), ty.bits, ty.is_bfloat)  # type: ignore[arg-type]
        if isinstance(ty, BoolType):
            if storage:
                return "1" if val else "0"
            return "true" if val else "false"
        if isinstance(ty, PtrType):
            if val is None:
                return "null"
            assert isinstance(val, str)
            raw = val.encode("utf-8") + b"\x00"
            gname = f"@.str.{self.str_counter}"
            self.str_counter += 1
            self.str_globals.append((gname, raw))
            return gname
        if isinstance(ty, VecType):
            assert isinstance(val, tuple)
            et = ty.elem.llvm_ir()
            parts = [f"{et} {self._format_const_value(ty.elem, el)}" for el in val]
            return "<" + ", ".join(parts) + ">"
        if isinstance(ty, ArrayType):
            assert isinstance(val, tuple)
            et = ty.elem.llvm_storage_ir() if isinstance(ty.elem, BoolType) else ty.elem.llvm_ir()
            parts = [f"{et} {self._format_const_value(ty.elem, el, storage=True)}" for el in val]
            return "[" + ", ".join(parts) + "]"
        raise ValueError(f"cannot format const value of type {ty}")

    def _fresh_reg(self, prefix: str = "t") -> str:
        self.reg_counter += 1
        return f"%{prefix}{self.reg_counter}"

    def _fresh_label(self, prefix: str) -> str:
        self.label_counter += 1
        return f"{prefix}.{self.label_counter}"

    def _emit(self, line: str) -> None:
        self.body_lines.append(f"  {line}")

    def _emit_label(self, label: str) -> None:
        self.body_lines.append(f"{label}:")
        self.current_label = label
        self.terminated = False

    def _declare_intrinsic(self, key: str, decl: str) -> None:
        if key not in self.intrinsics:
            self.intrinsics[key] = decl

    def _emit_alloca(self, reg: str, llvm_ty: str, align: int) -> None:
        """Reserve stack memory in the entry block; `reg` becomes an ordinary pointer to it."""
        if self.is_amd_gpu:  # the stack is a separate address space there
            self.entry_allocas.append(f"  {reg}.stack = alloca {llvm_ty}, align {align}, addrspace(5)")
            self.entry_allocas.append(f"  {reg} = addrspacecast ptr addrspace(5) {reg}.stack to ptr")
        else:
            self.entry_allocas.append(f"  {reg} = alloca {llvm_ty}, align {align}")

    def _gen_gpu_index(self, name: str, dim: int) -> str:
        """Read one of the GPU_SREGS values for dimension 0, 1 or 2."""
        axis = "xyz"[dim]
        if not self.is_amd_gpu:
            return self._gen_sreg(GPU_SREGS[name], axis)
        if name in ("gpu_local_id", "gpu_group_id"):
            iname = f"@llvm.amdgcn.{'workitem' if name == 'gpu_local_id' else 'workgroup'}.id.{axis}"
            self._declare_intrinsic(iname, f"declare i32 {iname}()")
            res = self._fresh_reg("sreg")
            self._emit(f"{res} = call i32 {iname}()")
            return res
        # The driver passes the sizes behind the kernel's own arguments: three u32 group counts, then three u16 group sizes
        iname = "@llvm.amdgcn.implicitarg.ptr"
        self._declare_intrinsic(iname, f"declare ptr addrspace(4) {iname}()")
        is_count = name == "gpu_group_count"
        base = self._fresh_reg("hidden")
        self._emit(f"{base} = call ptr addrspace(4) {iname}()")
        ptr = self._fresh_reg("hidden")
        self._emit(f"{ptr} = getelementptr i8, ptr addrspace(4) {base}, i64 {dim * 4 if is_count else 12 + dim * 2}")
        res = self._fresh_reg("sreg")
        if is_count:
            self._emit(f"{res} = load i32, ptr addrspace(4) {ptr}, align 4")
            return res
        size = self._fresh_reg("hidden")
        self._emit(f"{size} = load i16, ptr addrspace(4) {ptr}, align 2")
        self._emit(f"{res} = zext i16 {size} to i32")
        return res

    def _gen_sreg(self, sreg: str, axis: str) -> str:
        """Read an NVPTX special register such as tid.x."""
        iname = f"@llvm.nvvm.read.ptx.sreg.{sreg}.{axis}"
        self._declare_intrinsic(iname, f"declare i32 {iname}()")
        res = self._fresh_reg("sreg")
        self._emit(f"{res} = call i32 {iname}()")
        return res

    def _format_extern_decl(self, sig: FnSig) -> str:
        params = [self._llvm_param_type(ty) for _, ty in sig.params]
        if sig.is_variadic:
            params.append("...")
        return f"declare {self._llvm_val_type(sig.ret)} @{sig.name}({', '.join(params)})"

    def _llvm_val_type(self, ty: LaneType) -> str:
        return ty.llvm_ir()

    def _llvm_storage_type(self, ty: LaneType) -> str:
        if isinstance(ty, BoolType):
            return ty.llvm_storage_ir()
        return ty.llvm_ir()

    def _llvm_param_type(self, ty: LaneType) -> str:
        if isinstance(ty, PtrType):
            attrs = ["ptr"]
            if not ty.is_alias and not self.check_alias:
                attrs.append("noalias")
            if ty.is_const:
                attrs.append("readonly")
            return " ".join(attrs)
        return self._llvm_val_type(ty)

    def _compute_transitive_accessed_fields(self) -> dict[str, set[tuple[str, str]]]:
        """Collect (StructName, field_name) pairs read/written directly or transitively by each fn."""
        defined = {fn.name for fn in self.checked.program.fns}
        direct_fields: dict[str, set[tuple[str, str]]] = {}
        direct_callees: dict[str, set[str]] = {}

        def walk_expr(expr: Expr | TypeNode | None, fset: set[tuple[str, str]], cset: set[str]) -> None:
            if expr is None or isinstance(expr, TypeNode):
                return
            if isinstance(expr, FieldExpr):
                walk_expr(expr.base, fset, cset)
                bty = self.checked.expr_types.get(id(expr.base))
                if isinstance(bty, PtrType):
                    bty = bty.elem
                if isinstance(bty, StructType):
                    fset.add((bty.name, expr.field))
            elif isinstance(expr, CallExpr):
                if expr.callee in defined:
                    cset.add(expr.callee)
                for a in expr.args:
                    walk_expr(a, fset, cset)
            elif isinstance(expr, IndirectCallExpr):
                walk_expr(expr.callee_expr, fset, cset)
                for a in expr.args:
                    walk_expr(a, fset, cset)
            elif isinstance(expr, BinaryExpr):
                walk_expr(expr.left, fset, cset)
                walk_expr(expr.right, fset, cset)
            elif isinstance(expr, UnaryExpr):
                walk_expr(expr.operand, fset, cset)
            elif isinstance(expr, IndexExpr):
                walk_expr(expr.base, fset, cset)
                walk_expr(expr.index, fset, cset)
            elif isinstance(expr, StructLitExpr):
                for _, fv in expr.fields:
                    walk_expr(fv, fset, cset)
            elif isinstance(expr, ArrayLitExpr):
                for el in expr.elements:
                    walk_expr(el, fset, cset)

        def walk_stmt(stmt: Stmt, fset: set[tuple[str, str]], cset: set[str]) -> None:
            if isinstance(stmt, BlockStmt):
                for s in stmt.stmts:
                    walk_stmt(s, fset, cset)
            elif isinstance(stmt, VarDeclStmt):
                walk_expr(stmt.init, fset, cset)
            elif isinstance(stmt, AssignStmt):
                walk_expr(stmt.target, fset, cset)
                walk_expr(stmt.value, fset, cset)
            elif isinstance(stmt, CompoundAssignStmt):
                walk_expr(stmt.target, fset, cset)
                walk_expr(stmt.value, fset, cset)
            elif isinstance(stmt, ExprStmt):
                walk_expr(stmt.expr, fset, cset)
            elif isinstance(stmt, IfStmt):
                walk_expr(stmt.cond, fset, cset)
                walk_stmt(stmt.then_block, fset, cset)
                if stmt.else_branch is not None:
                    walk_stmt(stmt.else_branch, fset, cset)
            elif isinstance(stmt, LoopStmt):
                walk_stmt(stmt.body, fset, cset)
            elif isinstance(stmt, WhileStmt):
                walk_expr(stmt.cond, fset, cset)
                walk_stmt(stmt.body, fset, cset)
            elif isinstance(stmt, SwitchStmt):
                walk_expr(stmt.scrutinee, fset, cset)
                for case in stmt.cases:
                    walk_stmt(case.body, fset, cset)
            elif isinstance(stmt, ReturnStmt):
                walk_expr(stmt.value, fset, cset)

        for fn in self.checked.program.fns:
            fset: set[tuple[str, str]] = set()
            cset: set[str] = set()
            walk_stmt(fn.body, fset, cset)
            direct_fields[fn.name] = fset
            direct_callees[fn.name] = cset

        transitive: dict[str, set[tuple[str, str]]] = {}
        for name in defined:
            acc: set[tuple[str, str]] = set()
            seen: set[str] = set()
            stack = [name]
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                acc.update(direct_fields.get(cur, ()))
                for callee in direct_callees.get(cur, ()):
                    if callee not in seen:
                        stack.append(callee)
            transitive[name] = acc
        return transitive

    def _emit_guarded_field_ptr_load(
        self, base_reg: str, st: StructType, fld_llvm_index: int
    ) -> str:
        """Safely load a pointer field from base_reg, yielding null if base_reg is null."""
        from_lbl = self.current_label
        nz = self._fresh_reg("al.fnz")
        ld_lbl = self._fresh_label("alias.fld.ld")
        join_lbl = self._fresh_label("alias.fld.join")
        self._emit(f"{nz} = icmp ne ptr {base_reg}, null")
        self._emit(f"br i1 {nz}, label %{ld_lbl}, label %{join_lbl}")
        self.terminated = True

        self._emit_label(ld_lbl)
        gep = self._fresh_reg("al.fgep")
        val = self._fresh_reg("al.fval")
        self._emit(f"{gep} = getelementptr inbounds {st.llvm_ir()}, ptr {base_reg}, i32 0, i32 {fld_llvm_index}")
        self._emit(f"{val} = load ptr, ptr {gep}, align 8")
        self._emit(f"br label %{join_lbl}")
        self.terminated = True

        self._emit_label(join_lbl)
        res = self._fresh_reg("al.fptr")
        self._emit(f"{res} = phi ptr [ null, %{from_lbl} ], [ {val}, %{ld_lbl} ]")
        return res

    def _emit_alias_checks(self, sig: FnSig) -> None:
        """Emit zero-false-positive runtime overlap checks for default-noalias pointer params.

        v2 also checks up to 2 levels of transitively accessed pointer fields inside struct
        parameters against other parameters (catching indirect aliasing such as pt.rend == rjob).
        """
        ptr_params: list[tuple[str, PtrType]] = [
            (pname, pty) for pname, pty in sig.params if isinstance(pty, PtrType)
        ]
        if len(ptr_params) < 2:
            return

        accessed = self.fn_accessed_fields.get(sig.name, set())

        # Collect candidate pointer roots per parameter:
        # (param_name, llvm_reg, ptr_ty, display_label, is_const, is_alias, is_indirect)
        roots: list[tuple[str, str, PtrType, str, bool, bool, bool]] = []
        for pname, pty in ptr_params:
            roots.append((pname, f"%arg.{pname}", pty, pname, pty.is_const, pty.is_alias, False))
            if isinstance(pty.elem, StructType):
                st1 = pty.elem
                for fld1 in st1.fields:
                    if not isinstance(fld1.ty, PtrType):
                        continue
                    if (st1.name, fld1.name) not in accessed:
                        continue
                    reg1 = self._emit_guarded_field_ptr_load(f"%arg.{pname}", st1, fld1.llvm_index)
                    lbl1 = f"{pname}.{fld1.name}"
                    roots.append((pname, reg1, fld1.ty, lbl1, fld1.ty.is_const, pty.is_alias, True))
                    if isinstance(fld1.ty.elem, StructType):
                        st2 = fld1.ty.elem
                        for fld2 in st2.fields:
                            if not isinstance(fld2.ty, PtrType):
                                continue
                            if (st2.name, fld2.name) not in accessed:
                                continue
                            reg2 = self._emit_guarded_field_ptr_load(reg1, st2, fld2.llvm_index)
                            lbl2 = f"{lbl1}.{fld2.name}"
                            roots.append((pname, reg2, fld2.ty, lbl2, fld2.ty.is_const, pty.is_alias, True))

        pairs: list[tuple[tuple[str, str, PtrType, str, bool, bool, bool], tuple[str, str, PtrType, str, bool, bool, bool]]] = []
        max_pairs = 128
        for i in range(len(roots)):
            ra = roots[i]
            for j in range(i + 1, len(roots)):
                rb = roots[j]
                # Never complain about pointers originating from the same parameter
                if ra[0] == rb[0]:
                    continue
                # Only check pairs where at least one is mutable and at least one is noalias
                if ra[4] and rb[4]:
                    continue
                if ra[5] and rb[5]:
                    continue
                pairs.append((ra, rb))
                if len(pairs) >= max_pairs:
                    break
            if len(pairs) >= max_pairs:
                break

        if not pairs:
            return

        is_windows = "windows" in self.target_triple.lower()
        if is_windows:
            if "puts" not in self.checked.fn_sigs:
                self._declare_intrinsic("__lane_puts", "declare i32 @puts(ptr)")
            if "fflush" not in self.checked.fn_sigs:
                self._declare_intrinsic("__lane_fflush", "declare i32 @fflush(ptr)")
        else:
            if "write" not in self.checked.fn_sigs:
                self._declare_intrinsic("__lane_write", "declare i64 @write(i32, ptr, i64)")
        if "abort" not in self.checked.fn_sigs:
            self._declare_intrinsic("__lane_abort", "declare void @abort() noreturn")

        for ra, rb in pairs:
            pa_name, reg_a, ty_a, lbl_a, _, _, ind_a = ra
            pb_name, reg_b, ty_b, lbl_b, _, _, ind_b = rb
            sa = max(1, ty_a.elem.size())
            sb = max(1, ty_b.elem.size())
            ia = self._fresh_reg("al.a")
            ib = self._fresh_reg("al.b")
            nza = self._fresh_reg("al.nza")
            nzb = self._fresh_reg("al.nzb")
            bnz = self._fresh_reg("al.bnz")
            ea = self._fresh_reg("al.ea")
            eb = self._fresh_reg("al.eb")
            ov1 = self._fresh_reg("al.ov1")
            ov2 = self._fresh_reg("al.ov2")
            ov = self._fresh_reg("al.ov")
            bad = self._fresh_reg("al.bad")
            fail_lbl = self._fresh_label("alias.fail")
            ok_lbl = self._fresh_label("alias.ok")

            self._emit(f"{ia} = ptrtoint ptr {reg_a} to i64")
            self._emit(f"{ib} = ptrtoint ptr {reg_b} to i64")
            self._emit(f"{nza} = icmp ne i64 {ia}, 0")
            self._emit(f"{nzb} = icmp ne i64 {ib}, 0")
            self._emit(f"{bnz} = and i1 {nza}, {nzb}")
            self._emit(f"{ea} = add i64 {ia}, {sa}")
            self._emit(f"{eb} = add i64 {ib}, {sb}")
            self._emit(f"{ov1} = icmp ult i64 {ia}, {eb}")
            self._emit(f"{ov2} = icmp ult i64 {ib}, {ea}")
            self._emit(f"{ov} = and i1 {ov1}, {ov2}")
            self._emit(f"{bad} = and i1 {bnz}, {ov}")
            self._emit(f"br i1 {bad}, label %{fail_lbl}, label %{ok_lbl}")
            self.terminated = True

            self._emit_label(fail_lbl)
            if ind_a or ind_b:
                desc_a = f"'{lbl_a}' (via param '{pa_name}')" if ind_a else f"'{lbl_a}'"
                desc_b = f"'{lbl_b}' (via param '{pb_name}')" if ind_b else f"'{lbl_b}'"
                msg = (
                    f"lane alias check failed in fn '{sig.name}': "
                    f"indirect noalias {desc_a} and {desc_b} overlap "
                    f"(mark aliasing params '*alias T' or pass one root pointer)\n"
                )
            else:
                msg = f"lane alias check failed in fn '{sig.name}': noalias parameters '{lbl_a}' and '{lbl_b}' overlap\n"
            raw = msg.encode("utf-8") + (b"\x00" if is_windows else b"")
            gname = f"@.str.{self.str_counter}"
            self.str_counter += 1
            self.str_globals.append((gname, raw))
            if is_windows:
                self._emit(f"call i32 @puts(ptr {gname})")
                self._emit("call i32 @fflush(ptr null)")
            else:
                self._emit(f"call i64 @write(i32 2, ptr {gname}, i64 {len(raw)})")
            self._emit("call void @abort()")
            self._emit("unreachable")
            self.terminated = True

            self._emit_label(ok_lbl)

    def _arm_dot_features(self) -> str:
        """ARM64 features for the dot product builtins in use. Every function gets them: LLVM does not inline a function
        into one that lacks some of its features."""
        if not self.target_triple.lower().startswith(("aarch64", "arm64")):
            return ""
        used = self.checked.dot_builtins
        feats = [("dot_bf16", "+bf16"), ("dot_i8", "+v8.2a,+dotprod"), ("matmul_i8", "+v8.2a,+i8mm")]
        return ",".join(f for name, f in feats if name in used)

    def _gen_fn(self, fn: FnDecl) -> str:
        sig = self.checked.fn_sigs[fn.name]
        self.current_fn_sig = sig
        self.reg_counter = 0
        self.label_counter = 0
        self.entry_allocas = []
        self.body_lines = []
        self.scopes = [{}]
        self.loop_stack = []
        self.terminated = False
        self.current_label = "entry"

        cc_str = "fastcc " if sig.cc == "fast" else ""
        fn_attrs: list[str] = []
        if sig.inline_mode == "always":
            fn_attrs.append("alwaysinline")
        elif sig.inline_mode == "never":
            fn_attrs.append("noinline")
        if sig.hotness == "hot":
            fn_attrs.append("hot")
        elif sig.hotness == "cold":
            fn_attrs.append("cold")
        uses_approx = sig.fastmath_approx or (fn.name in self.checked.fn_uses_approx)
        if sig.fastmath and uses_approx:
            fn_attrs.append("#1")
        elif sig.fastmath:
            fn_attrs.append("#0")
        elif uses_approx:
            fn_attrs.append("#2")
        if self._arm_dot_features():
            fn_attrs.append("#3")

        if self.is_gpu:
            # Keeps LLVM from moving calls that may reach a gpu_barrier; it drops the mark where there is none
            fn_attrs.append("convergent")
        if sig.max_group_size is not None and self.is_amd_gpu:
            # With smaller groups, LLVM gives each work-item more registers. NVIDIA gets nothing: the matching .maxntid
            # made the kernels of lane-llm 10% slower on an RTX 5060 Ti
            fn_attrs.append(f'"amdgpu-flat-work-group-size"="1,{sig.max_group_size}"')

        param_strs: list[str] = []
        for pname, pty in sig.params:
            param_strs.append(f"{self._llvm_param_type(pty)} %arg.{pname}")
            slot_reg = self._fresh_reg(f"slot.{pname}.")
            st_ty = self._llvm_storage_type(pty)
            self._emit_alloca(slot_reg, st_ty, pty.align())
            if isinstance(pty, BoolType):
                ext = self._fresh_reg("bext")
                self._emit(f"{ext} = zext i1 %arg.{pname} to i8")
                self._emit(f"store i8 {ext}, ptr {slot_reg}, align 1")
            else:
                self._emit(f"store {st_ty} %arg.{pname}, ptr {slot_reg}, align {pty.align()}")
            self.scopes[-1][pname] = LocalSlot(reg=slot_reg, ty=pty)

        if self.check_alias:
            self._emit_alias_checks(sig)

        self._gen_block(fn.body)

        if not self.terminated:
            if isinstance(sig.ret, VoidType):
                self._emit("ret void")
            else:
                self._emit("unreachable")

        attr_suffix = (" " + " ".join(fn_attrs)) if fn_attrs else ""
        export_prefix = ""
        if sig.exported:
            export_prefix = "dllexport " if "windows" in self.target_triple.lower() else "dso_local "
        elif sig.is_kernel:
            export_prefix = "protected amdgpu_kernel " if self.is_amd_gpu else "ptx_kernel "
        elif self.is_gpu:
            # Lets LLVM drop helpers no kernel uses, together with the C functions they call
            export_prefix = "internal "
        header = f"define {export_prefix}{cc_str}{self._llvm_val_type(sig.ret)} @{fn.name}({', '.join(param_strs)}){attr_suffix} {{"
        lines = [header, "entry:"] + self.entry_allocas + self.body_lines + ["}"]
        self.current_fn_sig = None
        return "\n".join(lines)

    def _lookup_slot(self, name: str) -> LocalSlot:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        raise KeyError(f"missing local slot for {name}")

    def _gen_block(self, block: BlockStmt) -> None:
        self.scopes.append({})
        for stmt in block.stmts:
            if self.terminated:
                break
            self._gen_stmt(stmt)
        self.scopes.pop()

    def _gen_stmt(self, stmt: Stmt) -> None:
        if isinstance(stmt, BlockStmt):
            self._gen_block(stmt)
        elif isinstance(stmt, VarDeclStmt):
            vty = self.checked.type_node_types[id(stmt.type_node)]
            slot_reg = self._fresh_reg(f"slot.{stmt.name}.")
            st_ty = self._llvm_storage_type(vty)
            self._emit_alloca(slot_reg, st_ty, vty.align())
            if stmt.init is not None:
                val = self._gen_expr(stmt.init)
                self._store_to_ptr(slot_reg, val, vty)
            self.scopes[-1][stmt.name] = LocalSlot(reg=slot_reg, ty=vty)
        elif isinstance(stmt, AssignStmt):
            val = self._gen_expr(stmt.value)
            ptr, tty = self._gen_lvalue_ptr(stmt.target)
            self._store_to_ptr(ptr, val, tty)
        elif isinstance(stmt, CompoundAssignStmt):
            ptr, tty = self._gen_lvalue_ptr(stmt.target)
            cur = self._load_from_ptr(ptr, tty)
            rhs = self._gen_expr(stmt.value)
            nxt = self._emit_binary_op(stmt.op, cur, rhs, tty)
            self._store_to_ptr(ptr, nxt, tty)
        elif isinstance(stmt, IfStmt):
            cond_val = self._gen_expr(stmt.cond)
            if stmt.branch_hint is not None:
                self._declare_intrinsic("expect.i1", "declare i1 @llvm.expect.i1(i1, i1)")
                expect_val = "true" if stmt.branch_hint == "likely" else "false"
                hinted = self._fresh_reg("expect")
                self._emit(f"{hinted} = call i1 @llvm.expect.i1(i1 {cond_val}, i1 {expect_val})")
                cond_val = hinted
            then_lbl = self._fresh_label("if.then")
            end_lbl = self._fresh_label("if.end")
            else_lbl = self._fresh_label("if.else") if stmt.else_branch is not None else end_lbl
            self._emit(f"br i1 {cond_val}, label %{then_lbl}, label %{else_lbl}")
            self.terminated = True

            self._emit_label(then_lbl)
            self._gen_block(stmt.then_block)
            then_falls = not self.terminated
            if then_falls:
                self._emit(f"br label %{end_lbl}")
                self.terminated = True

            else_falls = True
            if stmt.else_branch is not None:
                self._emit_label(else_lbl)
                self._gen_stmt(stmt.else_branch)
                else_falls = not self.terminated
                if else_falls:
                    self._emit(f"br label %{end_lbl}")
                    self.terminated = True

            if then_falls or else_falls or stmt.else_branch is None:
                self._emit_label(end_lbl)
        elif isinstance(stmt, SwitchStmt):
            scrut_val = self._gen_expr(stmt.scrutinee)
            scrut_ty = self.checked.expr_types[id(stmt.scrutinee)]
            scrut_ir = self._llvm_val_type(scrut_ty)
            end_lbl = self._fresh_label("sw.end")
            default_lbl = end_lbl
            arm_labels: list[tuple[list[int], str, BlockStmt]] = []
            for case in stmt.cases:
                if not case.values:
                    default_lbl = self._fresh_label("sw.default")
                    arm_labels.append(([], default_lbl, case.body))
                else:
                    lbl = self._fresh_label("sw.case")
                    arm_labels.append((self.checked.resolved_switch_cases[id(case)], lbl, case.body))

            jump_entries: list[str] = []
            for vals, lbl, _ in arm_labels:
                for v in vals:
                    jump_entries.append(f"{scrut_ir} {v}, label %{lbl}")
            entries_str = " ".join(jump_entries)
            self._emit(f"switch {scrut_ir} {scrut_val}, label %{default_lbl} [ {entries_str} ]")
            self.terminated = True

            any_falls = default_lbl == end_lbl
            for _, lbl, body in arm_labels:
                self._emit_label(lbl)
                self._gen_block(body)
                if not self.terminated:
                    self._emit(f"br label %{end_lbl}")
                    self.terminated = True
                    any_falls = True
            if any_falls:
                self._emit_label(end_lbl)
        elif isinstance(stmt, LoopStmt):
            head_lbl = self._fresh_label("loop.head")
            end_lbl = self._fresh_label("loop.end")
            self._emit(f"br label %{head_lbl}")
            self.terminated = True

            self._emit_label(head_lbl)
            self.loop_stack.append((head_lbl, end_lbl))
            self._gen_block(stmt.body)
            self.loop_stack.pop()
            if not self.terminated:
                loop_md = ", !llvm.loop !1" if self.faithful_loops else ""
                self._emit(f"br label %{head_lbl}{loop_md}")
                self.terminated = True
            self._emit_label(end_lbl)
        elif isinstance(stmt, WhileStmt):
            cond_lbl = self._fresh_label("while.cond")
            body_lbl = self._fresh_label("while.body")
            end_lbl = self._fresh_label("while.end")
            self._emit(f"br label %{cond_lbl}")
            self.terminated = True

            self._emit_label(cond_lbl)
            cond_val = self._gen_expr(stmt.cond)
            if stmt.branch_hint is not None:
                self._declare_intrinsic("expect.i1", "declare i1 @llvm.expect.i1(i1, i1)")
                expect_val = "true" if stmt.branch_hint == "likely" else "false"
                hinted = self._fresh_reg("expect")
                self._emit(f"{hinted} = call i1 @llvm.expect.i1(i1 {cond_val}, i1 {expect_val})")
                cond_val = hinted
            self._emit(f"br i1 {cond_val}, label %{body_lbl}, label %{end_lbl}")
            self.terminated = True

            self._emit_label(body_lbl)
            self.loop_stack.append((cond_lbl, end_lbl))
            self._gen_block(stmt.body)
            self.loop_stack.pop()
            if not self.terminated:
                loop_md = ", !llvm.loop !1" if self.faithful_loops else ""
                self._emit(f"br label %{cond_lbl}{loop_md}")
                self.terminated = True
            self._emit_label(end_lbl)
        elif isinstance(stmt, BreakStmt):
            _, break_lbl = self.loop_stack[-1]
            self._emit(f"br label %{break_lbl}")
            self.terminated = True
        elif isinstance(stmt, ContinueStmt):
            cont_lbl, _ = self.loop_stack[-1]
            loop_md = ", !llvm.loop !1" if self.faithful_loops else ""
            self._emit(f"br label %{cont_lbl}{loop_md}")
            self.terminated = True
        elif isinstance(stmt, ReturnStmt):
            assert self.current_fn_sig is not None
            if stmt.musttail:
                assert isinstance(stmt.value, (CallExpr, IndirectCallExpr))
                self._gen_musttail_return(stmt.value)
            elif stmt.value is None:
                self._emit("ret void")
            else:
                val = self._gen_expr(stmt.value)
                rty = self.current_fn_sig.ret
                if isinstance(rty, VoidType):
                    self._emit("ret void")
                else:
                    self._emit(f"ret {self._llvm_val_type(rty)} {val}")
            self.terminated = True
        elif isinstance(stmt, ExprStmt):
            self._gen_expr(stmt.expr)

    def _gen_musttail_return(self, call: CallExpr | IndirectCallExpr) -> None:
        if isinstance(call, IndirectCallExpr):
            fn_ptr = self._gen_expr(call.callee_expr)
            fn_ty = self.checked.expr_types[id(call.callee_expr)]
            assert isinstance(fn_ty, FnPtrType)
            arg_parts = [
                f"{self._llvm_val_type(pty)} {self._gen_expr(arg)}"
                for pty, arg in zip(fn_ty.params, call.args)
            ]
            if isinstance(fn_ty.ret, VoidType):
                self._emit(f"musttail call void {fn_ptr}({', '.join(arg_parts)})")
                self._emit("ret void")
            else:
                res = self._fresh_reg("tail")
                rty_ir = self._llvm_val_type(fn_ty.ret)
                self._emit(f"{res} = musttail call {rty_ir} {fn_ptr}({', '.join(arg_parts)})")
                self._emit(f"ret {rty_ir} {res}")
            return

        # Check if callee is a local function pointer variable
        slot = self._try_lookup_slot(call.callee)
        if slot is not None and isinstance(slot.ty, FnPtrType):
            fn_ptr = self._load_from_ptr(slot.reg, slot.ty)
            arg_parts = [
                f"{self._llvm_val_type(pty)} {self._gen_expr(arg)}"
                for pty, arg in zip(slot.ty.params, call.args)
                if isinstance(arg, Expr)
            ]
            if isinstance(slot.ty.ret, VoidType):
                self._emit(f"musttail call void {fn_ptr}({', '.join(arg_parts)})")
                self._emit("ret void")
            else:
                res = self._fresh_reg("tail")
                rty_ir = self._llvm_val_type(slot.ty.ret)
                self._emit(f"{res} = musttail call {rty_ir} {fn_ptr}({', '.join(arg_parts)})")
                self._emit(f"ret {rty_ir} {res}")
            return

        sig = self.checked.fn_sigs[call.callee]
        cc_str = "fastcc " if sig.cc == "fast" else ""
        arg_parts = []
        for (_, pty), arg in zip(sig.params, call.args):
            assert isinstance(arg, Expr)
            val = self._gen_expr(arg)
            arg_parts.append(f"{self._llvm_val_type(pty)} {val}")
        if isinstance(sig.ret, VoidType):
            self._emit(f"musttail call {cc_str}void @{sig.name}({', '.join(arg_parts)})")
            self._emit("ret void")
        else:
            res = self._fresh_reg("tail")
            rty_ir = self._llvm_val_type(sig.ret)
            self._emit(f"{res} = musttail call {cc_str}{rty_ir} @{sig.name}({', '.join(arg_parts)})")
            self._emit(f"ret {rty_ir} {res}")

    def _try_lookup_slot(self, name: str) -> LocalSlot | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def _store_to_ptr(self, ptr_reg: str, val: str, ty: LaneType, align: int | None = None, nontemporal: bool = False) -> None:
        al = align if align is not None else ty.align()
        nt = ", !nontemporal !0" if nontemporal else ""
        if isinstance(ty, BoolType):
            ext = self._fresh_reg("bext")
            self._emit(f"{ext} = zext i1 {val} to i8")
            self._emit(f"store i8 {ext}, ptr {ptr_reg}, align {al}{nt}")
        else:
            self._emit(f"store {self._llvm_val_type(ty)} {val}, ptr {ptr_reg}, align {al}{nt}")

    def _load_from_ptr(self, ptr_reg: str, ty: LaneType, align: int | None = None) -> str:
        al = align if align is not None else ty.align()
        if isinstance(ty, BoolType):
            raw = self._fresh_reg("braw")
            res = self._fresh_reg("bval")
            self._emit(f"{raw} = load i8, ptr {ptr_reg}, align {al}")
            self._emit(f"{res} = trunc i8 {raw} to i1")
            return res
        res = self._fresh_reg("ld")
        self._emit(f"{res} = load {self._llvm_val_type(ty)}, ptr {ptr_reg}, align {al}")
        return res

    def _gen_lvalue_ptr(self, expr: Expr) -> tuple[str, LaneType]:
        if isinstance(expr, IdentExpr):
            slot = self._try_lookup_slot(expr.name)
            if slot is not None:
                return slot.reg, slot.ty
            if expr.name in self.checked.consts:
                ci = self.checked.consts[expr.name]
                if isinstance(ci.ty, ArrayType):
                    return f"@.const.{ci.name}", ci.ty
            raise KeyError(f"missing local slot for {expr.name}")
        if isinstance(expr, UnaryExpr) and expr.op == "*":
            ptr = self._gen_expr(expr.operand)
            pty = self.checked.expr_types[id(expr.operand)]
            assert isinstance(pty, PtrType)
            return ptr, pty.elem
        if isinstance(expr, FieldExpr):
            base_ty = self.checked.expr_types[id(expr.base)]
            if isinstance(base_ty, PtrType):
                base_ptr = self._gen_expr(expr.base)
                st = base_ty.elem
            else:
                base_ptr, st = self._gen_lvalue_ptr(expr.base)
            if isinstance(st, UnionType):
                fl = st.get_field(expr.field)
                assert fl is not None
                return base_ptr, fl.ty
            assert isinstance(st, StructType)
            fl = st.get_field(expr.field)
            assert fl is not None
            gep = self._fresh_reg("fld")
            self._emit(f"{gep} = getelementptr inbounds {st.llvm_ir()}, ptr {base_ptr}, i32 0, i32 {fl.llvm_index}")
            return gep, fl.ty
        if isinstance(expr, IndexExpr):
            base_ty = self.checked.expr_types[id(expr.base)]
            idx_val = self._gen_expr(expr.index)
            idx_ty = self.checked.expr_types[id(expr.index)]
            assert isinstance(idx_ty, IntType)
            idx64 = self._to_i64(idx_val, idx_ty)
            if isinstance(base_ty, PtrType):
                base_ptr = self._gen_expr(expr.base)
                gep = self._fresh_reg("idx")
                self._emit(f"{gep} = getelementptr inbounds {self._llvm_storage_type(base_ty.elem)}, ptr {base_ptr}, i64 {idx64}")
                return gep, base_ty.elem
            if isinstance(base_ty, ArrayType):
                base_ptr, _ = self._gen_lvalue_ptr(expr.base)
                gep = self._fresh_reg("aidx")
                self._emit(f"{gep} = getelementptr inbounds {base_ty.llvm_ir()}, ptr {base_ptr}, i64 0, i64 {idx64}")
                return gep, base_ty.elem
        raise ValueError(f"cannot take lvalue address of {expr}")

    def _to_i64(self, val: str, ty: IntType) -> str:
        if ty.bits == 64:
            return val
        reg = self._fresh_reg("idx64")
        op = "sext" if ty.signed else "zext"
        self._emit(f"{reg} = {op} i{ty.bits} {val} to i64")
        return reg

    def _gen_expr(self, expr: Expr) -> str:
        ty = self.checked.expr_types[id(expr)]

        if isinstance(expr, IntLitExpr):
            return str(expr.value)
        if isinstance(expr, FloatLitExpr):
            assert isinstance(ty, FloatType)
            return format_llvm_float(expr.value, ty.bits, ty.is_bfloat)
        if isinstance(expr, BoolLitExpr):
            return "true" if expr.value else "false"
        if isinstance(expr, StrLitExpr):
            raw = expr.value.encode("utf-8") + b"\x00"
            gname = f"@.str.{self.str_counter}"
            self.str_counter += 1
            self.str_globals.append((gname, raw))
            return gname
        if isinstance(expr, NullLitExpr):
            return "null"
        if isinstance(expr, ArrayLitExpr):
            if isinstance(ty, VecType):
                v_ir = ty.llvm_ir()
                e_ir = ty.elem.llvm_ir()
                vals = [self._gen_expr(el) for el in expr.elements]
                if all(not v.startswith("%") for v in vals):
                    return "<" + ", ".join(f"{e_ir} {v}" for v in vals) + ">"
                cur = "poison"
                for idx_i, v in enumerate(vals):
                    nxt = self._fresh_reg("vins")
                    self._emit(f"{nxt} = insertelement {v_ir} {cur}, {e_ir} {v}, i32 {idx_i}")
                    cur = nxt
                return cur
            assert isinstance(ty, ArrayType)
            a_ir = ty.llvm_ir()
            is_bool_elem = isinstance(ty.elem, BoolType)
            e_ir = "i8" if is_bool_elem else self._llvm_val_type(ty.elem)
            vals = [self._gen_expr(el) for el in expr.elements]
            if all(not v.startswith("%") for v in vals):
                if is_bool_elem:
                    cvals = ["1" if v == "true" else "0" for v in vals]
                else:
                    cvals = vals
                return "[" + ", ".join(f"{e_ir} {v}" for v in cvals) + "]"
            cur = "undef"
            for idx_i, v in enumerate(vals):
                if is_bool_elem:
                    ext = self._fresh_reg("bext")
                    self._emit(f"{ext} = zext i1 {v} to i8")
                    v = ext
                nxt = self._fresh_reg("ains")
                self._emit(f"{nxt} = insertvalue {a_ir} {cur}, {e_ir} {v}, {idx_i}")
                cur = nxt
            return cur
        if isinstance(expr, IdentExpr):
            slot = self._try_lookup_slot(expr.name)
            if slot is not None:
                return self._load_from_ptr(slot.reg, slot.ty)
            if expr.name in self.checked.consts:
                ci = self.checked.consts[expr.name]
                if isinstance(ci.ty, ArrayType):
                    return self._load_from_ptr(f"@.const.{ci.name}", ci.ty)
                return self._format_const_value(ci.ty, ci.value)
            if expr.name in self.checked.fn_sigs:
                return f"@{expr.name}"
            raise KeyError(f"missing local slot or function for {expr.name}")
        if isinstance(expr, UnaryExpr):
            if expr.op == "&":
                ptr, _ = self._gen_lvalue_ptr(expr.operand)
                return ptr
            if expr.op == "*":
                ptr = self._gen_expr(expr.operand)
                return self._load_from_ptr(ptr, ty)
            val = self._gen_expr(expr.operand)
            res = self._fresh_reg("un")
            if expr.op == "-":
                if isinstance(ty, FloatType) or (isinstance(ty, VecType) and isinstance(ty.elem, FloatType)):
                    fmf = "fast " if (self.current_fn_sig and self.current_fn_sig.fastmath) else ""
                    self._emit(f"{res} = fneg {fmf}{self._llvm_val_type(ty)} {val}")
                else:
                    zero = "zeroinitializer" if isinstance(ty, VecType) else "0"
                    self._emit(f"{res} = sub {self._llvm_val_type(ty)} {zero}, {val}")
                return res
            if expr.op == "!":
                if isinstance(ty, MaskType):
                    ones = "<" + ", ".join("i1 true" for _ in range(ty.lanes)) + ">"
                    self._emit(f"{res} = xor {ty.llvm_ir()} {val}, {ones}")
                else:
                    self._emit(f"{res} = xor i1 {val}, true")
                return res
            if expr.op == "~":
                if isinstance(ty, MaskType):
                    ones = "<" + ", ".join("i1 true" for _ in range(ty.lanes)) + ">"
                    self._emit(f"{res} = xor {ty.llvm_ir()} {val}, {ones}")
                else:
                    ones = self._vec_splat_const(ty, -1) if isinstance(ty, VecType) else "-1"
                    self._emit(f"{res} = xor {self._llvm_val_type(ty)} {val}, {ones}")
                return res

        if isinstance(expr, BinaryExpr):
            return self._gen_binary(expr, ty)

        if isinstance(expr, FieldExpr):
            if (
                isinstance(expr.base, IdentExpr)
                and id(expr.base) not in self.checked.expr_types
                and expr.base.name in self.checked.enums
            ):
                et = self.checked.enums[expr.base.name]
                val = et.get_variant(expr.field)
                assert val is not None
                return str(val)
            base_ty = self.checked.expr_types[id(expr.base)]
            if isinstance(base_ty, PtrType) or isinstance(expr.base, (IdentExpr, FieldExpr, IndexExpr, UnaryExpr)):
                ptr, fty = self._gen_lvalue_ptr(expr)
                return self._load_from_ptr(ptr, fty)
            # Value extract from rvalue struct or union
            bval = self._gen_expr(expr.base)
            if isinstance(base_ty, UnionType):
                fl = base_ty.get_field(expr.field)
                assert fl is not None
                tmp = self._fresh_reg("utmp")
                self._emit_alloca(tmp, base_ty.llvm_ir(), base_ty.align())
                self._emit(f"store {base_ty.llvm_ir()} {bval}, ptr {tmp}, align {base_ty.align()}")
                return self._load_from_ptr(tmp, fl.ty)
            assert isinstance(base_ty, StructType)
            fl = base_ty.get_field(expr.field)
            assert fl is not None
            res = self._fresh_reg("ext")
            self._emit(f"{res} = extractvalue {base_ty.llvm_ir()} {bval}, {fl.llvm_index}")
            if isinstance(fl.ty, BoolType):
                b = self._fresh_reg("bval")
                self._emit(f"{b} = trunc i8 {res} to i1")
                return b
            return res

        if isinstance(expr, IndexExpr):
            ptr, ety = self._gen_lvalue_ptr(expr)
            return self._load_from_ptr(ptr, ety)

        if isinstance(expr, StructLitExpr):
            if isinstance(ty, UnionType):
                fname, fexpr = expr.fields[0]
                fl = ty.get_field(fname)
                assert fl is not None
                fval = self._gen_expr(fexpr)
                tmp = self._fresh_reg("ulit")
                self._emit_alloca(tmp, ty.llvm_ir(), ty.align())
                self._emit(f"store {ty.llvm_ir()} zeroinitializer, ptr {tmp}, align {ty.align()}")
                self._store_to_ptr(tmp, fval, fl.ty)
                return self._load_from_ptr(tmp, ty)
            assert isinstance(ty, StructType)
            cur = "undef"
            for fname, fexpr in expr.fields:
                fl = ty.get_field(fname)
                assert fl is not None
                fval = self._gen_expr(fexpr)
                if isinstance(fl.ty, BoolType):
                    ext = self._fresh_reg("bext")
                    self._emit(f"{ext} = zext i1 {fval} to i8")
                    fval = ext
                    fty_ir = "i8"
                else:
                    fty_ir = self._llvm_val_type(fl.ty)
                nxt = self._fresh_reg("ins")
                self._emit(f"{nxt} = insertvalue {ty.llvm_ir()} {cur}, {fty_ir} {fval}, {fl.llvm_index}")
                cur = nxt
            return cur

        if isinstance(expr, CallExpr):
            return self._gen_call(expr, ty)

        if isinstance(expr, IndirectCallExpr):
            fn_ptr = self._gen_expr(expr.callee_expr)
            fn_ty = self.checked.expr_types[id(expr.callee_expr)]
            assert isinstance(fn_ty, FnPtrType)
            arg_parts = [
                f"{self._llvm_val_type(pty)} {self._gen_expr(arg)}"
                for pty, arg in zip(fn_ty.params, expr.args)
            ]
            if isinstance(fn_ty.ret, VoidType):
                self._emit(f"call void {fn_ptr}({', '.join(arg_parts)})")
                return ""
            res = self._fresh_reg("icall")
            self._emit(f"{res} = call {self._llvm_val_type(fn_ty.ret)} {fn_ptr}({', '.join(arg_parts)})")
            return res

        raise ValueError(f"cannot codegen expr {expr}")

    def _vec_splat_const(self, vty: VecType, val: int) -> str:
        et = vty.elem.llvm_ir()
        items = ", ".join(f"{et} {val}" for _ in range(vty.lanes))
        return f"<{items}>"

    def _gen_binary(self, expr: BinaryExpr, res_ty: LaneType) -> str:
        op = expr.op
        if op in ("&&", "||"):
            lhs = self._gen_expr(expr.left)
            lhs_bb = self.current_label
            rhs_bb = self._fresh_label("logic.rhs")
            end_bb = self._fresh_label("logic.end")
            if op == "&&":
                self._emit(f"br i1 {lhs}, label %{rhs_bb}, label %{end_bb}")
                short_val = "false"
            else:
                self._emit(f"br i1 {lhs}, label %{end_bb}, label %{rhs_bb}")
                short_val = "true"
            self.terminated = True

            self._emit_label(rhs_bb)
            rhs = self._gen_expr(expr.right)
            rhs_end_bb = self.current_label
            self._emit(f"br label %{end_bb}")
            self.terminated = True

            self._emit_label(end_bb)
            res = self._fresh_reg("logic")
            self._emit(f"{res} = phi i1 [ {short_val}, %{lhs_bb} ], [ {rhs}, %{rhs_end_bb} ]")
            return res

        lhs = self._gen_expr(expr.left)
        rhs = self._gen_expr(expr.right)
        lty = self.checked.expr_types[id(expr.left)]
        return self._emit_binary_op(op, lhs, rhs, lty)

    def _emit_binary_op(self, op: str, lhs: str, rhs: str, lty: LaneType) -> str:
        lty_ir = self._llvm_val_type(lty)
        res = self._fresh_reg("bin")

        is_float = isinstance(lty, FloatType) or (isinstance(lty, VecType) and isinstance(lty.elem, FloatType))
        is_signed = (
            (isinstance(lty, IntType) and lty.signed)
            or (isinstance(lty, EnumType) and lty.underlying.signed)
            or (isinstance(lty, VecType) and isinstance(lty.elem, IntType) and lty.elem.signed)
        )

        fmf = "fast " if (self.current_fn_sig and self.current_fn_sig.fastmath) else ""

        if op in ("==", "!=", "<", "<=", ">", ">="):
            if is_float:
                fpred = {"==": "oeq", "!=": "one", "<": "olt", "<=": "ole", ">": "ogt", ">=": "oge"}[op]
                self._emit(f"{res} = fcmp {fmf}{fpred} {lty_ir} {lhs}, {rhs}")
            else:
                if op in ("==", "!="):
                    ipred = "eq" if op == "==" else "ne"
                elif is_signed:
                    ipred = {"<": "slt", "<=": "sle", ">": "sgt", ">=": "sge"}[op]
                else:
                    ipred = {"<": "ult", "<=": "ule", ">": "ugt", ">=": "uge"}[op]
                self._emit(f"{res} = icmp {ipred} {lty_ir} {lhs}, {rhs}")
            return res

        if is_float:
            fop = {"+": "fadd", "-": "fsub", "*": "fmul", "/": "fdiv", "%": "frem"}[op]
            self._emit(f"{res} = {fop} {fmf}{lty_ir} {lhs}, {rhs}")
            return res

        # Integers: two's complement wrapping by default (no nsw/nuw!)
        iop_map = {
            "+": "add",
            "-": "sub",
            "*": "mul",
            "/": "sdiv" if is_signed else "udiv",
            "%": "srem" if is_signed else "urem",
            "&": "and",
            "|": "or",
            "^": "xor",
            "<<": "shl",
            ">>": "ashr" if is_signed else "lshr",
        }
        self._emit(f"{res} = {iop_map[op]} {lty_ir} {lhs}, {rhs}")
        return res

    def _gen_call(self, expr: CallExpr, res_ty: LaneType) -> str:
        name = expr.callee

        if name == "splat":
            assert isinstance(res_ty, VecType)
            assert isinstance(expr.args[1], Expr)
            scalar = self._gen_expr(expr.args[1])
            ins = self._fresh_reg("splat.i")
            shuf = self._fresh_reg("splat")
            v_ir = res_ty.llvm_ir()
            e_ir = res_ty.elem.llvm_ir()
            self._emit(f"{ins} = insertelement {v_ir} poison, {e_ir} {scalar}, i32 0")
            self._emit(f"{shuf} = shufflevector {v_ir} {ins}, {v_ir} poison, <{res_ty.lanes} x i32> zeroinitializer")
            return shuf

        if name in ("load_aligned", "load_unaligned"):
            assert isinstance(expr.args[1], Expr)
            ptr = self._gen_expr(expr.args[1])
            al = res_ty.align() if name == "load_aligned" else 1
            return self._load_from_ptr(ptr, res_ty, align=al)

        if name in ("store_aligned", "store_unaligned", "store_nt"):
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr)
            ptr = self._gen_expr(expr.args[0])
            val = self._gen_expr(expr.args[1])
            vty = self.checked.expr_types[id(expr.args[1])]
            al = 1 if name == "store_unaligned" else vty.align()
            self._store_to_ptr(ptr, val, vty, align=al, nontemporal=(name == "store_nt"))
            return ""

        if name == "compress_store":
            assert (
                isinstance(expr.args[0], Expr)
                and isinstance(expr.args[1], Expr)
                and isinstance(expr.args[2], Expr)
            )
            ptr = self._gen_expr(expr.args[0])
            val = self._gen_expr(expr.args[1])
            msk = self._gen_expr(expr.args[2])
            vty = self.checked.expr_types[id(expr.args[1])]
            assert isinstance(vty, VecType)
            suffix = llvm_intrinsic_type_suffix(vty)
            v_ir = vty.llvm_ir()
            m_ir = f"<{vty.lanes} x i1>"
            iname = f"@llvm.masked.compressstore.{suffix}"
            self.intrinsics[iname] = f"declare void {iname}({v_ir}, ptr, {m_ir})"
            self._emit(f"call void {iname}({v_ir} {val}, ptr {ptr}, {m_ir} {msk})")
            return ""

        if name == "fma":
            a, b, c = expr.args  # type: ignore[misc]
            va = self._gen_expr(a)
            vb = self._gen_expr(b)
            vc = self._gen_expr(c)
            suffix = llvm_intrinsic_type_suffix(res_ty)
            t_ir = res_ty.llvm_ir()
            iname = f"@llvm.fma.{suffix}"
            self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir}, {t_ir}, {t_ir})")
            fmf = "fast " if (self.current_fn_sig and self.current_fn_sig.fastmath) else ""
            res = self._fresh_reg("fma")
            self._emit(f"{res} = call {fmf}{t_ir} {iname}({t_ir} {va}, {t_ir} {vb}, {t_ir} {vc})")
            return res

        if name == "lookup16":
            table, index = (self._gen_expr(a) for a in expr.args)  # type: ignore[arg-type]
            low = self._fresh_reg("lkidx")
            self._emit(f"{low} = and <16 x i8> {index}, <{', '.join(['i8 15'] * 16)}>")
            if self.target_triple.lower().startswith(("aarch64", "arm64")):
                iname = "@llvm.aarch64.neon.tbl1.v16i8"
                self._declare_intrinsic(iname, f"declare <16 x i8> {iname}(<16 x i8>, <16 x i8>)")
                res = self._fresh_reg("lookup")
                self._emit(f"{res} = call <16 x i8> {iname}(<16 x i8> {table}, <16 x i8> {low})")
                return res
            acc = "poison"
            for k in range(16):
                i, v, nxt = (self._fresh_reg(n) for n in ("lki", "lkv", "lookup"))
                self._emit(f"{i} = extractelement <16 x i8> {low}, i32 {k}")
                self._emit(f"{v} = extractelement <16 x i8> {table}, i8 {i}")
                self._emit(f"{nxt} = insertelement <16 x i8> {acc}, i8 {v}, i32 {k}")
                acc = nxt
            return acc

        if name in ("dot_i8", "matmul_i8"):
            vacc, va, vb = (self._gen_expr(a) for a in expr.args)  # type: ignore[arg-type]
            if self.target_triple.lower().startswith(("aarch64", "arm64")):
                op = "sdot" if name == "dot_i8" else "smmla"
                iname = f"@llvm.aarch64.neon.{op}.v4i32.v16i8"
                self._declare_intrinsic(iname, f"declare <4 x i32> {iname}(<4 x i32>, <16 x i8>, <16 x i8>)")
                res = self._fresh_reg(op)
                self._emit(f"{res} = call <4 x i32> {iname}(<4 x i32> {vacc}, <16 x i8> {va}, <16 x i8> {vb})")
                return res
            # Elsewhere: one product per result lane and step k
            if name == "dot_i8":
                steps, a_idx, b_idx = 4, (0, 4, 8, 12), (0, 4, 8, 12)
            else:
                steps, a_idx, b_idx = 8, (0, 0, 8, 8), (0, 8, 0, 8)
            wa = self._fresh_reg("i8a")
            wb = self._fresh_reg("i8b")
            self._emit(f"{wa} = sext <16 x i8> {va} to <16 x i32>")
            self._emit(f"{wb} = sext <16 x i8> {vb} to <16 x i32>")
            acc = vacc
            for k in range(steps):
                pa, pb, pm, ps = (self._fresh_reg(n) for n in ("i8pa", "i8pb", "i8m", "i8s"))
                ma = ", ".join(f"i32 {i + k}" for i in a_idx)
                mb = ", ".join(f"i32 {i + k}" for i in b_idx)
                self._emit(f"{pa} = shufflevector <16 x i32> {wa}, <16 x i32> poison, <4 x i32> <{ma}>")
                self._emit(f"{pb} = shufflevector <16 x i32> {wb}, <16 x i32> poison, <4 x i32> <{mb}>")
                self._emit(f"{pm} = mul <4 x i32> {pa}, {pb}")
                self._emit(f"{ps} = add <4 x i32> {acc}, {pm}")
                acc = ps
            return acc

        if name == "dot_bf16":
            acc_e, a_e, b_e = expr.args  # type: ignore[misc]
            assert isinstance(res_ty, VecType)
            vacc = self._gen_expr(acc_e)
            va = self._gen_expr(a_e)
            vb = self._gen_expr(b_e)
            n = res_ty.lanes  # 4, 8, or 16
            n2 = n * 2
            tl = self.target_triple.lower()
            use_x86_bf16 = False
            if tl.startswith(("x86_64", "amd64")):
                if self.march is None or self.march == "native":
                    use_x86_bf16 = host_supports_avx512bf16()
                else:
                    use_x86_bf16 = self.march.lower() in AVX512_BF16_MARCHES

            if use_x86_bf16:
                bits = n * 32
                iname = f"@llvm.x86.avx512bf16.dpbf16ps.{bits}"
                self._declare_intrinsic(
                    iname,
                    f"declare <{n} x float> {iname}(<{n} x float>, <{n2} x bfloat>, <{n2} x bfloat>)",
                )
                res = self._fresh_reg("bfdot")
                self._emit(f"{res} = call <{n} x float> {iname}(<{n} x float> {vacc}, <{n2} x bfloat> {va}, <{n2} x bfloat> {vb})")
                return res

            if tl.startswith(("aarch64", "arm64")):
                iname = "@llvm.aarch64.neon.bfdot.v4f32.v8bf16"
                self._declare_intrinsic(
                    iname,
                    f"declare <4 x float> {iname}(<4 x float>, <8 x bfloat>, <8 x bfloat>)",
                )
                if n == 4:
                    res = self._fresh_reg("bfdot")
                    self._emit(f"{res} = call <4 x float> {iname}(<4 x float> {vacc}, <8 x bfloat> {va}, <8 x bfloat> {vb})")
                    return res
                # Split 8-lane or 16-lane into 4-lane NEON bfdot chunks
                chunks: list[str] = []
                for c_idx in range(n // 4):
                    f_mask = ", ".join(f"i32 {c_idx * 4 + k}" for k in range(4))
                    b_mask = ", ".join(f"i32 {c_idx * 8 + k}" for k in range(8))
                    c_acc = self._fresh_reg("bfacc")
                    c_a = self._fresh_reg("bfa")
                    c_b = self._fresh_reg("bfb")
                    c_r = self._fresh_reg("bfdot")
                    self._emit(f"{c_acc} = shufflevector <{n} x float> {vacc}, <{n} x float> poison, <4 x i32> <{f_mask}>")
                    self._emit(f"{c_a} = shufflevector <{n2} x bfloat> {va}, <{n2} x bfloat> poison, <8 x i32> <{b_mask}>")
                    self._emit(f"{c_b} = shufflevector <{n2} x bfloat> {vb}, <{n2} x bfloat> poison, <8 x i32> <{b_mask}>")
                    self._emit(f"{c_r} = call <4 x float> {iname}(<4 x float> {c_acc}, <8 x bfloat> {c_a}, <8 x bfloat> {c_b})")
                    chunks.append(c_r)
                if n == 8:
                    res = self._fresh_reg("bfjoin")
                    self._emit(
                        f"{res} = shufflevector <4 x float> {chunks[0]}, <4 x float> {chunks[1]}, "
                        "<8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>"
                    )
                    return res
                lo8 = self._fresh_reg("bflo")
                hi8 = self._fresh_reg("bfhi")
                res = self._fresh_reg("bfjoin")
                self._emit(
                    f"{lo8} = shufflevector <4 x float> {chunks[0]}, <4 x float> {chunks[1]}, "
                    "<8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>"
                )
                self._emit(
                    f"{hi8} = shufflevector <4 x float> {chunks[2]}, <4 x float> {chunks[3]}, "
                    "<8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>"
                )
                m16 = ", ".join(f"i32 {k}" for k in range(16))
                self._emit(f"{res} = shufflevector <8 x float> {lo8}, <8 x float> {hi8}, <16 x i32> <{m16}>")
                return res

            # Portable fallback for targets without hardware BF16 dot-product (AVX2 / Wasm)
            even_m = ", ".join(f"i32 {k * 2}" for k in range(n))
            odd_m = ", ".join(f"i32 {k * 2 + 1}" for k in range(n))
            a0 = self._fresh_reg("bfa0")
            a1 = self._fresh_reg("bfa1")
            b0 = self._fresh_reg("bfb0")
            b1 = self._fresh_reg("bfb1")
            fa0 = self._fresh_reg("fa0")
            fa1 = self._fresh_reg("fa1")
            fb0 = self._fresh_reg("fb0")
            fb1 = self._fresh_reg("fb1")
            m0 = self._fresh_reg("bm0")
            m1 = self._fresh_reg("bm1")
            s0 = self._fresh_reg("bs0")
            s1 = self._fresh_reg("bs1")
            fmf = "fast " if (self.current_fn_sig and self.current_fn_sig.fastmath) else ""
            self._emit(f"{a0} = shufflevector <{n2} x bfloat> {va}, <{n2} x bfloat> poison, <{n} x i32> <{even_m}>")
            self._emit(f"{a1} = shufflevector <{n2} x bfloat> {va}, <{n2} x bfloat> poison, <{n} x i32> <{odd_m}>")
            self._emit(f"{b0} = shufflevector <{n2} x bfloat> {vb}, <{n2} x bfloat> poison, <{n} x i32> <{even_m}>")
            self._emit(f"{b1} = shufflevector <{n2} x bfloat> {vb}, <{n2} x bfloat> poison, <{n} x i32> <{odd_m}>")
            self._emit(f"{fa0} = fpext <{n} x bfloat> {a0} to <{n} x float>")
            self._emit(f"{fa1} = fpext <{n} x bfloat> {a1} to <{n} x float>")
            self._emit(f"{fb0} = fpext <{n} x bfloat> {b0} to <{n} x float>")
            self._emit(f"{fb1} = fpext <{n} x bfloat> {b1} to <{n} x float>")
            self._emit(f"{m0} = fmul {fmf}<{n} x float> {fa0}, {fb0}")
            self._emit(f"{m1} = fmul {fmf}<{n} x float> {fa1}, {fb1}")
            self._emit(f"{s0} = fadd {fmf}<{n} x float> {vacc}, {m0}")
            self._emit(f"{s1} = fadd {fmf}<{n} x float> {s0}, {m1}")
            return s1

        if name == "sqrt":
            assert isinstance(expr.args[0], Expr)
            va = self._gen_expr(expr.args[0])
            suffix = llvm_intrinsic_type_suffix(res_ty)
            t_ir = res_ty.llvm_ir()
            iname = f"@llvm.sqrt.{suffix}"
            self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir})")
            fmf = "fast " if (self.current_fn_sig and self.current_fn_sig.fastmath) else ""
            res = self._fresh_reg("sqrt")
            self._emit(f"{res} = call {fmf}{t_ir} {iname}({t_ir} {va})")
            return res

        if name in ("rsqrt_approx", "rcp_approx"):
            assert isinstance(expr.args[0], Expr)
            va = self._gen_expr(expr.args[0])
            t_ir = res_ty.llvm_ir()
            if isinstance(res_ty, FloatType):
                one_c = format_llvm_float(1.0, res_ty.bits)
            else:
                assert isinstance(res_ty, VecType) and isinstance(res_ty.elem, FloatType)
                e_ir = res_ty.elem.llvm_ir()
                one_s = format_llvm_float(1.0, res_ty.elem.bits)
                one_c = "<" + ", ".join(f"{e_ir} {one_s}" for _ in range(res_ty.lanes)) + ">"
            if name == "rsqrt_approx":
                suffix = llvm_intrinsic_type_suffix(res_ty)
                iname = f"@llvm.sqrt.{suffix}"
                self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir})")
                sq = self._fresh_reg("rsq.s")
                res = self._fresh_reg("rsq")
                self._emit(f"{sq} = call fast {t_ir} {iname}({t_ir} {va})")
                self._emit(f"{res} = fdiv fast {t_ir} {one_c}, {sq}")
                return res
            res = self._fresh_reg("rcp")
            self._emit(f"{res} = fdiv fast {t_ir} {one_c}, {va}")
            return res

        if name in ("hsum", "hmin", "hmax"):
            assert isinstance(expr.args[0], Expr)
            va = self._gen_expr(expr.args[0])
            vty = self.checked.expr_types[id(expr.args[0])]
            assert isinstance(vty, VecType)
            v_ir = vty.llvm_ir()
            e_ir = vty.elem.llvm_ir()
            suffix = llvm_intrinsic_type_suffix(vty)
            res = self._fresh_reg(name)
            if isinstance(vty.elem, FloatType):
                fmf = "fast " if (self.current_fn_sig and self.current_fn_sig.fastmath) else ""
                if name == "hsum":
                    iname = f"@llvm.vector.reduce.fadd.{suffix}"
                    self._declare_intrinsic(iname, f"declare {e_ir} {iname}({e_ir}, {v_ir})")
                    red_fmf = fmf if fmf else "reassoc "
                    neg_zero = format_llvm_float(-0.0, vty.elem.bits)
                    self._emit(f"{res} = call {red_fmf}{e_ir} {iname}({e_ir} {neg_zero}, {v_ir} {va})")
                    return res
                op_name = "fmin" if name == "hmin" else "fmax"
                iname = f"@llvm.vector.reduce.{op_name}.{suffix}"
                self._declare_intrinsic(iname, f"declare {e_ir} {iname}({v_ir})")
                self._emit(f"{res} = call {fmf}{e_ir} {iname}({v_ir} {va})")
                return res
            assert isinstance(vty.elem, IntType)
            if name == "hsum":
                op_name = "add"
            elif name == "hmin":
                op_name = "smin" if vty.elem.signed else "umin"
            else:
                op_name = "smax" if vty.elem.signed else "umax"
            iname = f"@llvm.vector.reduce.{op_name}.{suffix}"
            self._declare_intrinsic(iname, f"declare {e_ir} {iname}({v_ir})")
            self._emit(f"{res} = call {e_ir} {iname}({v_ir} {va})")
            return res

        if name == "extract":
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr)
            va = self._gen_expr(expr.args[0])
            vi = self._gen_expr(expr.args[1])
            vty = self.checked.expr_types[id(expr.args[0])]
            ity = self.checked.expr_types[id(expr.args[1])]
            assert isinstance(vty, (VecType, MaskType)) and isinstance(ity, IntType)
            res = self._fresh_reg("extl")
            self._emit(f"{res} = extractelement {vty.llvm_ir()} {va}, {ity.llvm_ir()} {vi}")
            return res

        if name == "insert":
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr) and isinstance(expr.args[2], Expr)
            va = self._gen_expr(expr.args[0])
            vi = self._gen_expr(expr.args[1])
            vv = self._gen_expr(expr.args[2])
            vty = self.checked.expr_types[id(expr.args[0])]
            ity = self.checked.expr_types[id(expr.args[1])]
            assert isinstance(vty, (VecType, MaskType)) and isinstance(ity, IntType)
            e_ir = vty.elem.llvm_ir() if isinstance(vty, VecType) else "i1"
            res = self._fresh_reg("insl")
            self._emit(f"{res} = insertelement {vty.llvm_ir()} {va}, {e_ir} {vv}, {ity.llvm_ir()} {vi}")
            return res

        if name == "abs":
            assert isinstance(expr.args[0], Expr)
            va = self._gen_expr(expr.args[0])
            t_ir = res_ty.llvm_ir()
            res = self._fresh_reg("abs")
            if isinstance(res_ty, FloatType) or (isinstance(res_ty, VecType) and isinstance(res_ty.elem, FloatType)):
                suffix = llvm_intrinsic_type_suffix(res_ty)
                iname = f"@llvm.fabs.{suffix}"
                self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir})")
                fmf = "fast " if (self.current_fn_sig and self.current_fn_sig.fastmath) else ""
                self._emit(f"{res} = call {fmf}{t_ir} {iname}({t_ir} {va})")
                return res
            # Integer abs (scalar or vector)
            if isinstance(res_ty, IntType) and not res_ty.signed:
                return va
            if isinstance(res_ty, VecType) and isinstance(res_ty.elem, IntType) and not res_ty.elem.signed:
                return va
            zero = "zeroinitializer" if isinstance(res_ty, VecType) else "0"
            neg = self._fresh_reg("neg")
            cmp_r = self._fresh_reg("acmp")
            cond_ty = f"<{res_ty.lanes} x i1>" if isinstance(res_ty, VecType) else "i1"
            self._emit(f"{neg} = sub {t_ir} {zero}, {va}")
            self._emit(f"{cmp_r} = icmp slt {t_ir} {va}, {zero}")
            self._emit(f"{res} = select {cond_ty} {cmp_r}, {t_ir} {neg}, {t_ir} {va}")
            return res

        if name in ("any", "all"):
            assert isinstance(expr.args[0], Expr)
            vm = self._gen_expr(expr.args[0])
            mty = self.checked.expr_types[id(expr.args[0])]
            assert isinstance(mty, MaskType)
            red = "or" if name == "any" else "and"
            iname = f"@llvm.vector.reduce.{red}.v{mty.lanes}i1"
            self._declare_intrinsic(iname, f"declare i1 {iname}({mty.llvm_ir()})")
            res = self._fresh_reg(name)
            self._emit(f"{res} = call i1 {iname}({mty.llvm_ir()} {vm})")
            return res

        if name == "bitmask":
            assert isinstance(expr.args[0], Expr)
            vm = self._gen_expr(expr.args[0])
            mty = self.checked.expr_types[id(expr.args[0])]
            assert isinstance(mty, MaskType)
            bc = self._fresh_reg("bmask")
            self._emit(f"{bc} = bitcast {mty.llvm_ir()} {vm} to i{mty.lanes}")
            if mty.lanes in (32, 64):
                return bc
            res = self._fresh_reg("bmask32")
            self._emit(f"{res} = zext i{mty.lanes} {bc} to i32")
            return res

        if name == "gather":
            assert isinstance(res_ty, VecType)
            base_ptr = self._gen_expr(expr.args[1])  # type: ignore[arg-type]
            idx_val = self._gen_expr(expr.args[2])  # type: ignore[arg-type]
            mask_val = self._gen_expr(expr.args[3])  # type: ignore[arg-type]
            pass_val = self._gen_expr(expr.args[4])  # type: ignore[arg-type]
            ity = self.checked.expr_types[id(expr.args[2])]
            assert isinstance(ity, VecType) and isinstance(ity.elem, IntType)
            if not ity.elem.signed and ity.elem.bits < 64:
                idx64 = self._fresh_reg("gidx")
                self._emit(f"{idx64} = zext {ity.llvm_ir()} {idx_val} to <{res_ty.lanes} x i64>")
                idx_ir = f"<{res_ty.lanes} x i64> {idx64}"
            else:
                idx_ir = f"{ity.llvm_ir()} {idx_val}"
            ptrs = self._fresh_reg("gptrs")
            e_ir = res_ty.elem.llvm_ir()
            v_ir = res_ty.llvm_ir()
            m_ir = f"<{res_ty.lanes} x i1>"
            pvec_ir = f"<{res_ty.lanes} x ptr>"
            self._emit(f"{ptrs} = getelementptr inbounds {e_ir}, ptr {base_ptr}, {idx_ir}")
            suffix = llvm_intrinsic_type_suffix(res_ty)
            iname = f"@llvm.masked.gather.{suffix}.v{res_ty.lanes}p0"
            self._declare_intrinsic(
                iname,
                f"declare {v_ir} {iname}({pvec_ir}, i32 immarg, {m_ir}, {v_ir})",
            )
            res = self._fresh_reg("gath")
            self._emit(
                f"{res} = call {v_ir} {iname}({pvec_ir} {ptrs}, i32 {res_ty.elem.align()}, {m_ir} {mask_val}, {v_ir} {pass_val})"
            )
            return res

        if name == "scatter":
            base_ptr = self._gen_expr(expr.args[0])  # type: ignore[arg-type]
            idx_val = self._gen_expr(expr.args[1])  # type: ignore[arg-type]
            val_vec = self._gen_expr(expr.args[2])  # type: ignore[arg-type]
            mask_val = self._gen_expr(expr.args[3])  # type: ignore[arg-type]
            ity = self.checked.expr_types[id(expr.args[1])]
            vty = self.checked.expr_types[id(expr.args[2])]
            assert isinstance(vty, VecType) and isinstance(ity, VecType) and isinstance(ity.elem, IntType)
            if not ity.elem.signed and ity.elem.bits < 64:
                idx64 = self._fresh_reg("sidx")
                self._emit(f"{idx64} = zext {ity.llvm_ir()} {idx_val} to <{vty.lanes} x i64>")
                idx_ir = f"<{vty.lanes} x i64> {idx64}"
            else:
                idx_ir = f"{ity.llvm_ir()} {idx_val}"
            ptrs = self._fresh_reg("sptrs")
            e_ir = vty.elem.llvm_ir()
            v_ir = vty.llvm_ir()
            m_ir = f"<{vty.lanes} x i1>"
            pvec_ir = f"<{vty.lanes} x ptr>"
            self._emit(f"{ptrs} = getelementptr inbounds {e_ir}, ptr {base_ptr}, {idx_ir}")
            suffix = llvm_intrinsic_type_suffix(vty)
            iname = f"@llvm.masked.scatter.{suffix}.v{vty.lanes}p0"
            self._declare_intrinsic(
                iname,
                f"declare void {iname}({v_ir}, {pvec_ir}, i32 immarg, {m_ir})",
            )
            self._emit(
                f"call void {iname}({v_ir} {val_vec}, {pvec_ir} {ptrs}, i32 {vty.elem.align()}, {m_ir} {mask_val})"
            )
            return ""

        if name == "ctz":
            assert isinstance(expr.args[0], Expr) and isinstance(res_ty, IntType)
            va = self._gen_expr(expr.args[0])
            t_ir = res_ty.llvm_ir()
            iname = f"@llvm.cttz.{t_ir}"
            self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir}, i1 immarg)")
            res = self._fresh_reg("ctz")
            self._emit(f"{res} = call {t_ir} {iname}({t_ir} {va}, i1 false)")
            return res

        if name == "clz":
            assert isinstance(expr.args[0], Expr) and isinstance(res_ty, IntType)
            va = self._gen_expr(expr.args[0])
            t_ir = res_ty.llvm_ir()
            iname = f"@llvm.ctlz.{t_ir}"
            self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir}, i1 immarg)")
            res = self._fresh_reg("clz")
            self._emit(f"{res} = call {t_ir} {iname}({t_ir} {va}, i1 false)")
            return res

        if name == "popcnt":
            assert isinstance(expr.args[0], Expr) and isinstance(res_ty, IntType)
            va = self._gen_expr(expr.args[0])
            t_ir = res_ty.llvm_ir()
            iname = f"@llvm.ctpop.{t_ir}"
            self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir})")
            res = self._fresh_reg("popcnt")
            self._emit(f"{res} = call {t_ir} {iname}({t_ir} {va})")
            return res

        if name == "bswap":
            assert isinstance(expr.args[0], Expr) and isinstance(res_ty, IntType)
            va = self._gen_expr(expr.args[0])
            t_ir = res_ty.llvm_ir()
            iname = f"@llvm.bswap.{t_ir}"
            self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir})")
            res = self._fresh_reg("bswap")
            self._emit(f"{res} = call {t_ir} {iname}({t_ir} {va})")
            return res

        if name == "bitreverse":
            assert isinstance(expr.args[0], Expr) and isinstance(res_ty, IntType)
            va = self._gen_expr(expr.args[0])
            t_ir = res_ty.llvm_ir()
            iname = f"@llvm.bitreverse.{t_ir}"
            self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir})")
            res = self._fresh_reg("brev")
            self._emit(f"{res} = call {t_ir} {iname}({t_ir} {va})")
            return res

        if name in ("rotl", "rotr"):
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr) and isinstance(res_ty, IntType)
            va = self._gen_expr(expr.args[0])
            vs = self._gen_expr(expr.args[1])
            t_ir = res_ty.llvm_ir()
            op = "fshl" if name == "rotl" else "fshr"
            iname = f"@llvm.{op}.{t_ir}"
            self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir}, {t_ir}, {t_ir})")
            res = self._fresh_reg(name)
            self._emit(f"{res} = call {t_ir} {iname}({t_ir} {va}, {t_ir} {va}, {t_ir} {vs})")
            return res

        if name == "gpu_shared":
            assert isinstance(expr.args[0], TypeNode)
            aty = self.checked.type_node_types[id(expr.args[0])]
            gname = f"@.shared.{len(self.intrinsics)}"
            align = max(16, aty.align())
            self._declare_intrinsic(gname, f"{gname} = internal addrspace(3) global {aty.llvm_ir()} undef, align {align}")
            res = self._fresh_reg("shared")
            self._emit(f"{res} = addrspacecast ptr addrspace(3) {gname} to ptr")
            return res

        if name == "gpu_barrier":
            iname = "@llvm.amdgcn.s.barrier" if self.is_amd_gpu else "@llvm.nvvm.barrier0"
            self._declare_intrinsic(iname, f"declare void {iname}()")
            if self.is_amd_gpu:  # its barrier only waits; the fences make the writes before it visible after it
                self._emit('fence syncscope("workgroup") seq_cst')
            self._emit(f"call void {iname}()")
            if self.is_amd_gpu:
                self._emit('fence syncscope("workgroup") seq_cst')
            return ""

        if name in GPU_INDEX_BUILTINS:
            assert isinstance(expr.args[0], IntLitExpr)
            dim = expr.args[0].value
            if name != "gpu_global_id":
                return self._gen_gpu_index(name, dim)
            group = self._gen_gpu_index("gpu_group_id", dim)
            size = self._gen_gpu_index("gpu_local_size", dim)
            local = self._gen_gpu_index("gpu_local_id", dim)
            base = self._fresh_reg("gbase")
            self._emit(f"{base} = mul i32 {group}, {size}")
            res = self._fresh_reg("gid")
            self._emit(f"{res} = add i32 {base}, {local}")
            return res

        if name == "fence":
            assert isinstance(expr.args[0], IdentExpr)
            ord_ir = self._llvm_ordering(expr.args[0].name)
            self._emit(f"fence {ord_ir}")
            return ""

        if name == "atomic_load":
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], IdentExpr)
            ptr = self._gen_expr(expr.args[0])
            ord_ir = self._llvm_ordering(expr.args[1].name)
            t_ir = self._llvm_val_type(res_ty)
            res = self._fresh_reg("ald")
            self._emit(f"{res} = load atomic {t_ir}, ptr {ptr} {ord_ir}, align {res_ty.align()}")
            return res

        if name == "atomic_store":
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr) and isinstance(expr.args[2], IdentExpr)
            ptr = self._gen_expr(expr.args[0])
            val = self._gen_expr(expr.args[1])
            pty = self.checked.expr_types[id(expr.args[0])]
            assert isinstance(pty, PtrType)
            ord_ir = self._llvm_ordering(expr.args[2].name)
            t_ir = self._llvm_val_type(pty.elem)
            self._emit(f"store atomic {t_ir} {val}, ptr {ptr} {ord_ir}, align {pty.elem.align()}")
            return ""

        if name in ("atomic_add", "atomic_sub", "atomic_xchg"):
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr) and isinstance(expr.args[2], IdentExpr)
            ptr = self._gen_expr(expr.args[0])
            val = self._gen_expr(expr.args[1])
            ord_ir = self._llvm_ordering(expr.args[2].name)
            rmw_op = {"atomic_add": "add", "atomic_sub": "sub", "atomic_xchg": "xchg"}[name]
            t_ir = self._llvm_val_type(res_ty)
            res = self._fresh_reg("armw")
            self._emit(f"{res} = atomicrmw {rmw_op} ptr {ptr}, {t_ir} {val} {ord_ir}, align {res_ty.align()}")
            return res

        if name == "atomic_cas":
            assert (
                isinstance(expr.args[0], Expr)
                and isinstance(expr.args[1], Expr)
                and isinstance(expr.args[2], Expr)
                and isinstance(expr.args[3], IdentExpr)
            )
            ptr = self._gen_expr(expr.args[0])
            exp_v = self._gen_expr(expr.args[1])
            des_v = self._gen_expr(expr.args[2])
            pty = self.checked.expr_types[id(expr.args[0])]
            assert isinstance(pty, PtrType)
            ord_ir = self._llvm_ordering(expr.args[3].name)
            fail_ord = "acquire" if ord_ir in ("acquire", "acq_rel") else ("seq_cst" if ord_ir == "seq_cst" else "monotonic")
            t_ir = self._llvm_val_type(pty.elem)
            pair = self._fresh_reg("cas.pair")
            ok = self._fresh_reg("cas.ok")
            self._emit(
                f"{pair} = cmpxchg ptr {ptr}, {t_ir} {exp_v}, {t_ir} {des_v} {ord_ir} {fail_ord}, align {pty.elem.align()}"
            )
            self._emit(f"{ok} = extractvalue {{ {t_ir}, i1 }} {pair}, 1")
            return ok

        if name == "shuffle":
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr)
            assert isinstance(res_ty, VecType)
            va = self._gen_expr(expr.args[0])
            vb = self._gen_expr(expr.args[1])
            idxs = [a.value for a in expr.args[2:]]  # type: ignore[union-attr]
            mask_str = ", ".join(f"i32 {idx}" for idx in idxs)
            v_ir = self.checked.expr_types[id(expr.args[0])].llvm_ir()
            res = self._fresh_reg("shuf")
            self._emit(f"{res} = shufflevector {v_ir} {va}, {v_ir} {vb}, <{res_ty.lanes} x i32> <{mask_str}>")
            return res

        if name in ("min", "max"):
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr)
            va = self._gen_expr(expr.args[0])
            vb = self._gen_expr(expr.args[1])
            t_ir = res_ty.llvm_ir()
            res = self._fresh_reg(name)
            if isinstance(res_ty, FloatType) or (isinstance(res_ty, VecType) and isinstance(res_ty.elem, FloatType)):
                suffix = llvm_intrinsic_type_suffix(res_ty)
                base = "minnum" if name == "min" else "maxnum"
                iname = f"@llvm.{base}.{suffix}"
                self._declare_intrinsic(iname, f"declare {t_ir} {iname}({t_ir}, {t_ir})")
                fmf = "fast " if (self.current_fn_sig and self.current_fn_sig.fastmath) else ""
                self._emit(f"{res} = call {fmf}{t_ir} {iname}({t_ir} {va}, {t_ir} {vb})")
                return res
            is_signed = (isinstance(res_ty, IntType) and res_ty.signed) or (
                isinstance(res_ty, VecType) and isinstance(res_ty.elem, IntType) and res_ty.elem.signed
            )
            pred = ("slt" if is_signed else "ult") if name == "min" else ("sgt" if is_signed else "ugt")
            cond_ty = f"<{res_ty.lanes} x i1>" if isinstance(res_ty, VecType) else "i1"
            cmp_r = self._fresh_reg("cmp")
            self._emit(f"{cmp_r} = icmp {pred} {t_ir} {va}, {vb}")
            self._emit(f"{res} = select {cond_ty} {cmp_r}, {t_ir} {va}, {t_ir} {vb}")
            return res

        if name == "select":
            cond, a, b = expr.args  # type: ignore[misc]
            vc = self._gen_expr(cond)
            cty = self.checked.expr_types[id(cond)]
            va = self._gen_expr(a)
            vb = self._gen_expr(b)
            t_ir = self._llvm_val_type(res_ty)
            res = self._fresh_reg("sel")
            self._emit(f"{res} = select {cty.llvm_ir()} {vc}, {t_ir} {va}, {t_ir} {vb}")
            return res

        if name == "ptr_add":
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr)
            ptr = self._gen_expr(expr.args[0])
            off = self._gen_expr(expr.args[1])
            pty = self.checked.expr_types[id(expr.args[0])]
            oty = self.checked.expr_types[id(expr.args[1])]
            assert isinstance(pty, PtrType) and isinstance(oty, IntType)
            off64 = self._to_i64(off, oty)
            res = self._fresh_reg("padd")
            self._emit(f"{res} = getelementptr inbounds {self._llvm_storage_type(pty.elem)}, ptr {ptr}, i64 {off64}")
            return res

        if name in ("add_nsw", "sub_nsw", "mul_nsw"):
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr)
            va = self._gen_expr(expr.args[0])
            vb = self._gen_expr(expr.args[1])
            op = name.split("_")[0]
            res = self._fresh_reg(name)
            self._emit(f"{res} = {op} nsw {res_ty.llvm_ir()} {va}, {vb}")
            return res

        if name == "cast":
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], TypeNode)
            val = self._gen_expr(expr.args[0])
            src_ty = self.checked.expr_types[id(expr.args[0])]
            return self._gen_cast(val, src_ty, res_ty)

        if name == "bitcast":
            assert isinstance(expr.args[0], Expr)
            val = self._gen_expr(expr.args[0])
            src_ty = self.checked.expr_types[id(expr.args[0])]
            if src_ty == res_ty:
                return val
            res = self._fresh_reg("bc")
            self._emit(f"{res} = bitcast {self._llvm_val_type(src_ty)} {val} to {self._llvm_val_type(res_ty)}")
            return res

        if name == "sizeof":
            assert isinstance(expr.args[0], TypeNode)
            target_ty = self.checked.type_node_types[id(expr.args[0])]
            return str(target_ty.size())

        if name == "alignof":
            assert isinstance(expr.args[0], TypeNode)
            target_ty = self.checked.type_node_types[id(expr.args[0])]
            return str(target_ty.align())

        if name == "offsetof":
            assert isinstance(expr.args[0], TypeNode) and isinstance(expr.args[1], IdentExpr)
            sty = self.checked.type_node_types[id(expr.args[0])]
            assert isinstance(sty, (StructType, UnionType))
            fl = sty.get_field(expr.args[1].name)
            assert fl is not None
            return str(fl.offset)

        if name in ("prefetch_r", "prefetch_w"):
            assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], IntLitExpr)
            ptr = self._gen_expr(expr.args[0])
            rw = 0 if name == "prefetch_r" else 1
            loc = expr.args[1].value
            self._declare_intrinsic("prefetch", "declare void @llvm.prefetch.p0(ptr nocapture readonly, i32 immarg, i32 immarg, i32 immarg)")
            self._emit(f"call void @llvm.prefetch.p0(ptr {ptr}, i32 {rw}, i32 {loc}, i32 1)")
            return ""

        if name == "assume":
            assert isinstance(expr.args[0], Expr)
            vc = self._gen_expr(expr.args[0])
            self._declare_intrinsic("assume", "declare void @llvm.assume(i1 noundef)")
            self._emit(f"call void @llvm.assume(i1 {vc})")
            return ""

        if name == "unreachable":
            self._emit("unreachable")
            self.terminated = True
            return ""

        # Local function pointer call
        slot = self._try_lookup_slot(name)
        if slot is not None and isinstance(slot.ty, FnPtrType):
            fn_ptr = self._load_from_ptr(slot.reg, slot.ty)
            arg_parts = [
                f"{self._llvm_val_type(pty)} {self._gen_expr(arg)}"
                for pty, arg in zip(slot.ty.params, expr.args)
                if isinstance(arg, Expr)
            ]
            if isinstance(slot.ty.ret, VoidType):
                self._emit(f"call void {fn_ptr}({', '.join(arg_parts)})")
                return ""
            res = self._fresh_reg("fcall")
            self._emit(f"{res} = call {self._llvm_val_type(slot.ty.ret)} {fn_ptr}({', '.join(arg_parts)})")
            return res

        # User / Extern function call
        sig = self.checked.fn_sigs[name]
        cc_str = "fastcc " if sig.cc == "fast" else ""
        arg_parts = []
        for idx, arg in enumerate(expr.args):
            assert isinstance(arg, Expr)
            val = self._gen_expr(arg)
            if idx < len(sig.params):
                pty = sig.params[idx][1]
            else:
                pty = self.checked.expr_types[id(arg)]
                # C varargs default promotion: f16/f32 -> f64
                if isinstance(pty, FloatType) and pty.bits < 64:
                    prom = self._fresh_reg("vafp")
                    self._emit(f"{prom} = fpext {pty.llvm_ir()} {val} to double")
                    val = prom
                    pty = FloatType(64)
            arg_parts.append(f"{self._llvm_val_type(pty)} {val}")
        if sig.is_variadic:
            fixed_tys = [self._llvm_val_type(pty) for _, pty in sig.params] + ["..."]
            fn_sig_ir = f"{self._llvm_val_type(sig.ret)} ({', '.join(fixed_tys)})"
        else:
            fn_sig_ir = self._llvm_val_type(sig.ret)
        if isinstance(sig.ret, VoidType):
            self._emit(f"call {cc_str}{fn_sig_ir} @{sig.name}({', '.join(arg_parts)})")
            return ""
        res = self._fresh_reg("call")
        self._emit(f"{res} = call {cc_str}{fn_sig_ir} @{sig.name}({', '.join(arg_parts)})")
        return res

    def _llvm_ordering(self, name: str) -> str:
        return "monotonic" if name == "relaxed" else name

    def _has_hw_bf16(self) -> bool:
        tl = self.target_triple.lower()
        if tl.startswith(("x86_64", "amd64")):
            if self.march is None or self.march == "native":
                return host_supports_avx512bf16()
            return self.march.lower() in AVX512_BF16_MARCHES
        return False

    def _emit_f32_to_bf16_soft(self, val: str, lanes: int | None) -> str:
        """Exact IEEE-754 round-to-nearest-even f32 -> bf16 without libcall (__truncsfbf2)."""
        if lanes is None:
            f_ir, i32_ir, i16_ir, bf_ir = "float", "i32", "i16", "bfloat"
            c16, c1, c7fff = "16", "1", "32767"
        else:
            f_ir = f"<{lanes} x float>"
            i32_ir = f"<{lanes} x i32>"
            i16_ir = f"<{lanes} x i16>"
            bf_ir = f"<{lanes} x bfloat>"
            c16 = "<" + ", ".join("i32 16" for _ in range(lanes)) + ">"
            c1 = "<" + ", ".join("i32 1" for _ in range(lanes)) + ">"
            c7fff = "<" + ", ".join("i32 32767" for _ in range(lanes)) + ">"
        u = self._fresh_reg("bfu")
        s1 = self._fresh_reg("bfs1")
        lsb = self._fresh_reg("bflsb")
        bias = self._fresh_reg("bfbias")
        rnd = self._fresh_reg("bfrnd")
        hi = self._fresh_reg("bfhi")
        t16 = self._fresh_reg("bft16")
        res = self._fresh_reg("bfres")
        self._emit(f"{u} = bitcast {f_ir} {val} to {i32_ir}")
        self._emit(f"{s1} = lshr {i32_ir} {u}, {c16}")
        self._emit(f"{lsb} = and {i32_ir} {s1}, {c1}")
        self._emit(f"{bias} = add {i32_ir} {lsb}, {c7fff}")
        self._emit(f"{rnd} = add {i32_ir} {u}, {bias}")
        self._emit(f"{hi} = lshr {i32_ir} {rnd}, {c16}")
        self._emit(f"{t16} = trunc {i32_ir} {hi} to {i16_ir}")
        self._emit(f"{res} = bitcast {i16_ir} {t16} to {bf_ir}")
        return res

    def _gen_cast(self, val: str, src: LaneType, dst: LaneType) -> str:
        if src == dst:
            return val
        if isinstance(src, EnumType):
            src = src.underlying
        if isinstance(dst, EnumType):
            dst = dst.underlying
        if src == dst:
            return val
        s_ir = self._llvm_val_type(src)
        d_ir = self._llvm_val_type(dst)
        elem = src.elem if isinstance(src, VecType) else src
        if (
            isinstance(elem, FloatType) and elem.is_bfloat
            and self.target_triple.lower().startswith(("aarch64", "arm64"))
        ):
            # Widen bf16 as the upper half of an f32. The backend of LLVM 18 fails on many uses of fpext from bfloat
            n = src.lanes if isinstance(src, VecType) else 0
            i16, i32, f32 = (f"<{n} x {t}>" if n else t for t in ("i16", "i32", "float"))
            by = "<" + ", ".join(["i32 16"] * n) + ">" if n else "16"
            bits, wide, high, f32_v = (self._fresh_reg(r) for r in ("bfbits", "bfwide", "bfhigh", "bff32"))
            self._emit(f"{bits} = bitcast {s_ir} {val} to {i16}")
            self._emit(f"{wide} = zext {i16} {bits} to {i32}")
            self._emit(f"{high} = shl {i32} {wide}, {by}")
            self._emit(f"{f32_v} = bitcast {i32} {high} to {f32}")
            return self._gen_cast(f32_v, VecType(FloatType(32), n) if n else FloatType(32), dst)
        res = self._fresh_reg("cast")
        if isinstance(src, IntType) and isinstance(dst, IntType):
            if src.bits == dst.bits:
                return val
            op = "trunc" if dst.bits < src.bits else ("sext" if src.signed else "zext")
            self._emit(f"{res} = {op} {s_ir} {val} to {d_ir}")
            return res
        if isinstance(src, BoolType) and isinstance(dst, IntType):
            self._emit(f"{res} = zext i1 {val} to {d_ir}")
            return res
        if isinstance(src, IntType) and isinstance(dst, BoolType):
            self._emit(f"{res} = icmp ne {s_ir} {val}, 0")
            return res
        if isinstance(src, IntType) and isinstance(dst, FloatType):
            op = "sitofp" if src.signed else "uitofp"
            self._emit(f"{res} = {op} {s_ir} {val} to {d_ir}")
            return res
        if isinstance(src, FloatType) and isinstance(dst, IntType):
            op = "fptosi" if dst.signed else "fptoui"
            self._emit(f"{res} = {op} {s_ir} {val} to {d_ir}")
            return res
        if isinstance(src, FloatType) and isinstance(dst, FloatType):
            if src.bits == dst.bits:
                # f16 <-> bf16 goes cleanly through float
                mid = self._fresh_reg("fmid")
                self._emit(f"{mid} = fpext {s_ir} {val} to float")
                if dst.is_bfloat and not self._has_hw_bf16():
                    return self._emit_f32_to_bf16_soft(mid, None)
                self._emit(f"{res} = fptrunc float {mid} to {d_ir}")
                return res
            if dst.is_bfloat and not self._has_hw_bf16():
                f32_v = val
                if src.bits == 64:
                    f32_v = self._fresh_reg("f64to32")
                    self._emit(f"{f32_v} = fptrunc double {val} to float")
                return self._emit_f32_to_bf16_soft(f32_v, None)
            op = "fpext" if dst.bits > src.bits else "fptrunc"
            self._emit(f"{res} = {op} {s_ir} {val} to {d_ir}")
            return res
        if isinstance(src, PtrType) and isinstance(dst, PtrType):
            return val
        if isinstance(src, PtrType) and isinstance(dst, IntType):
            self._emit(f"{res} = ptrtoint ptr {val} to {d_ir}")
            return res
        if isinstance(src, IntType) and isinstance(dst, PtrType):
            self._emit(f"{res} = inttoptr {s_ir} {val} to ptr")
            return res
        if isinstance(src, VecType) and isinstance(dst, VecType) and src.lanes == dst.lanes:
            se, de = src.elem, dst.elem
            if isinstance(se, IntType) and isinstance(de, IntType):
                if se.bits == de.bits:
                    return val
                op = "trunc" if de.bits < se.bits else ("sext" if se.signed else "zext")
                self._emit(f"{res} = {op} {s_ir} {val} to {d_ir}")
                return res
            if isinstance(se, IntType) and isinstance(de, FloatType):
                op = "sitofp" if se.signed else "uitofp"
                self._emit(f"{res} = {op} {s_ir} {val} to {d_ir}")
                return res
            if isinstance(se, FloatType) and isinstance(de, IntType):
                op = "fptosi" if de.signed else "fptoui"
                self._emit(f"{res} = {op} {s_ir} {val} to {d_ir}")
                return res
            if isinstance(se, FloatType) and isinstance(de, FloatType):
                if se.bits == de.bits:
                    mid = self._fresh_reg("vfmid")
                    m_ir = f"<{src.lanes} x float>"
                    self._emit(f"{mid} = fpext {s_ir} {val} to {m_ir}")
                    if de.is_bfloat and not self._has_hw_bf16():
                        return self._emit_f32_to_bf16_soft(mid, src.lanes)
                    self._emit(f"{res} = fptrunc {m_ir} {mid} to {d_ir}")
                    return res
                if de.is_bfloat and not self._has_hw_bf16():
                    f32_v = val
                    if se.bits == 64:
                        f32_v = self._fresh_reg("vf64to32")
                        self._emit(f"{f32_v} = fptrunc {s_ir} {val} to <{src.lanes} x float>")
                    return self._emit_f32_to_bf16_soft(f32_v, src.lanes)
                op = "fpext" if de.bits > se.bits else "fptrunc"
                self._emit(f"{res} = {op} {s_ir} {val} to {d_ir}")
                return res
        raise ValueError(f"unsupported cast from {src.pretty()} to {dst.pretty()}")
