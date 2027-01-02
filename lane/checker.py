"""Type checker and semantic analyzer for Lane v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .ast_nodes import (
    ArrayLitExpr,
    ArrayTypeNode,
    AssignStmt,
    BinaryExpr,
    BlockStmt,
    BoolLitExpr,
    BreakStmt,
    CallExpr,
    CompoundAssignStmt,
    ConstDecl,
    ContinueStmt,
    Expr,
    ExprStmt,
    ExternFnDecl,
    FieldExpr,
    FloatLitExpr,
    FnDecl,
    FnPtrTypeNode,
    IdentExpr,
    IfStmt,
    IndexExpr,
    IndirectCallExpr,
    IntLitExpr,
    LoopStmt,
    NamedTypeNode,
    NullLitExpr,
    Program,
    PtrTypeNode,
    ReturnStmt,
    Span,
    Stmt,
    StrLitExpr,
    StructLitExpr,
    SwitchStmt,
    TypeNode,
    UnaryExpr,
    VarDeclStmt,
    WhileStmt,
)
from .types import (
    ArrayType,
    BOOL,
    BoolType,
    GPU_TARGETS,
    EnumType,
    F32,
    F64,
    FloatType,
    FnPtrType,
    I32,
    I64,
    IntType,
    LaneType,
    MaskType,
    PRIMITIVE_TYPES,
    PtrType,
    StructType,
    U32,
    U64,
    U8,
    UnionType,
    VOID,
    VecType,
    VoidType,
    compute_struct_layout,
    compute_union_layout,
)


class TypeError_(Exception):
    def __init__(self, msg: str, span: Span) -> None:
        super().__init__(f"{span}: type error: {msg}")
        self.msg = msg
        self.span = span


# Work-item indices of a GPU kernel; each takes a literal dimension (0..2) and returns u32
GPU_INDEX_BUILTINS = ("gpu_global_id", "gpu_local_id", "gpu_local_size", "gpu_group_id", "gpu_group_count")


@dataclass(frozen=True)
class FnSig:
    name: str
    params: tuple[tuple[str, LaneType], ...]
    ret: LaneType
    is_extern: bool
    cc: str = "c"
    inline_mode: Optional[str] = None  # "always" | "never" | None
    hotness: Optional[str] = None  # "hot" | "cold" | None
    is_variadic: bool = False
    fastmath: bool = False
    fastmath_approx: bool = False
    exported: bool = False
    is_kernel: bool = False
    max_group_size: Optional[int] = None  # of a @kernel; None = not declared


@dataclass(frozen=True)
class ConstInfo:
    name: str
    ty: LaneType
    value: object  # int | float | bool | str | None | tuple[...]


@dataclass
class VarInfo:
    name: str
    ty: LaneType
    is_mut: bool


@dataclass
class CheckedProgram:
    program: Program
    structs: dict[str, StructType]
    fn_sigs: dict[str, FnSig]
    unions: dict[str, UnionType] = field(default_factory=dict)
    enums: dict[str, EnumType] = field(default_factory=dict)
    consts: dict[str, ConstInfo] = field(default_factory=dict)
    fn_uses_approx: set[str] = field(default_factory=set)
    dot_builtins: set[str] = field(default_factory=set)  # those of dot_bf16, dot_i8, matmul_i8 in use
    expr_types: dict[int, LaneType] = field(default_factory=dict)
    type_node_types: dict[int, LaneType] = field(default_factory=dict)
    resolved_switch_cases: dict[int, list[int]] = field(default_factory=dict)


class Checker:
    def __init__(self, program: Program, target_triple: str = "") -> None:
        self.program = program
        self.is_gpu_target = target_triple.lower().startswith(GPU_TARGETS)
        self.structs: dict[str, StructType] = {}
        self.unions: dict[str, UnionType] = {}
        self.enums: dict[str, EnumType] = {}
        self.consts: dict[str, ConstInfo] = {}
        self.fn_sigs: dict[str, FnSig] = {}
        self.fn_uses_approx: set[str] = set()
        self.dot_builtins: set[str] = set()
        self.expr_types: dict[int, LaneType] = {}
        self.type_node_types: dict[int, LaneType] = {}
        self.resolved_switch_cases: dict[int, list[int]] = {}
        self.scopes: list[dict[str, VarInfo]] = []
        self.current_fn: Optional[FnSig] = None
        self.loop_depth = 0

    def check(self) -> CheckedProgram:
        self._resolve_enums()
        self._resolve_structs()
        self._resolve_consts()
        self._resolve_fn_sigs()
        for fn in self.program.fns:
            self._check_fn(fn)
        return CheckedProgram(
            program=self.program,
            structs=self.structs,
            unions=self.unions,
            enums=self.enums,
            consts=self.consts,
            fn_sigs=self.fn_sigs,
            fn_uses_approx=self.fn_uses_approx,
            dot_builtins=self.dot_builtins,
            expr_types=self.expr_types,
            type_node_types=self.type_node_types,
            resolved_switch_cases=self.resolved_switch_cases,
        )

    def _resolve_enums(self) -> None:
        for ed in self.program.enums:
            if ed.name in self.enums or ed.name in PRIMITIVE_TYPES:
                raise TypeError_(f"duplicate or reserved enum name '{ed.name}'", ed.span)
            if len(ed.variants) == 0:
                raise TypeError_(f"enum '{ed.name}' must have at least one variant", ed.span)
            if ed.underlying_type is not None:
                uty = self._resolve_type(ed.underlying_type)
                if not isinstance(uty, IntType):
                    raise TypeError_(
                        f"enum '{ed.name}' underlying type must be integer, got {uty.pretty()}",
                        ed.underlying_type.span,
                    )
            else:
                uty = U32
            min_v = -(1 << (uty.bits - 1)) if uty.signed else 0
            max_v = ((1 << (uty.bits - 1)) - 1) if uty.signed else ((1 << uty.bits) - 1)
            next_val = 0
            seen_names: set[str] = set()
            variants: list[tuple[str, int]] = []
            for v in ed.variants:
                if v.name in seen_names:
                    raise TypeError_(f"duplicate variant '{v.name}' in enum '{ed.name}'", v.span)
                seen_names.add(v.name)
                val = v.value if v.value is not None else next_val
                if not (min_v <= val <= max_v):
                    raise TypeError_(
                        f"enum variant '{ed.name}.{v.name}' value {val} out of range for {uty.pretty()} ({min_v}..{max_v})",
                        v.span,
                    )
                variants.append((v.name, val))
                next_val = val + 1
            self.enums[ed.name] = EnumType(name=ed.name, underlying=uty, variants=tuple(variants))

    def _resolve_structs(self) -> None:
        decl_map: dict[str, tuple[str, object]] = {}
        for sd in self.program.structs:
            if sd.name in decl_map or sd.name in self.enums or sd.name in PRIMITIVE_TYPES:
                raise TypeError_(f"duplicate or reserved type name '{sd.name}'", sd.span)
            if sd.align is not None and (sd.align <= 0 or (sd.align & (sd.align - 1)) != 0):
                raise TypeError_(f"struct alignment must be a power of 2, got {sd.align}", sd.span)
            decl_map[sd.name] = ("struct", sd)
            self.structs[sd.name] = StructType(name=sd.name)

        for ud in self.program.unions:
            if ud.name in decl_map or ud.name in self.enums or ud.name in PRIMITIVE_TYPES:
                raise TypeError_(f"duplicate or reserved type name '{ud.name}'", ud.span)
            if ud.align is not None and (ud.align <= 0 or (ud.align & (ud.align - 1)) != 0):
                raise TypeError_(f"union alignment must be a power of 2, got {ud.align}", ud.span)
            if len(ud.fields) == 0:
                raise TypeError_(f"union '{ud.name}' must have at least one field", ud.span)
            decl_map[ud.name] = ("union", ud)
            self.unions[ud.name] = UnionType(name=ud.name)

        visiting: set[str] = set()

        def resolve_one(name: str) -> LaneType:
            kind, decl = decl_map[name]
            target = self.structs[name] if kind == "struct" else self.unions[name]
            if target.resolved:
                return target
            if name in visiting:
                raise TypeError_(f"cyclic {kind} value definition involving '{name}'", decl.span)  # type: ignore[attr-defined]
            visiting.add(name)
            raw_fields: list[tuple[str, LaneType]] = []
            seen: set[str] = set()
            for f in decl.fields:  # type: ignore[attr-defined]
                if f.name in seen:
                    raise TypeError_(f"duplicate field '{f.name}' in {kind} '{name}'", f.span)
                seen.add(f.name)
                fty = self._resolve_type(
                    f.type_node,
                    struct_resolver=resolve_one,
                    decl_map=decl_map,
                    by_value=True,
                )
                if isinstance(fty, VoidType):
                    raise TypeError_(f"field '{f.name}' cannot have type void", f.span)
                raw_fields.append((f.name, fty))
            visiting.remove(name)
            if kind == "struct":
                assert isinstance(target, StructType)
                return compute_struct_layout(name, raw_fields, decl.align, target=target)  # type: ignore[attr-defined]
            assert isinstance(target, UnionType)
            return compute_union_layout(name, raw_fields, decl.align, target=target)  # type: ignore[attr-defined]

        for sd in self.program.structs:
            resolve_one(sd.name)
        for ud in self.program.unions:
            resolve_one(ud.name)

    def _resolve_type(
        self,
        node: TypeNode,
        struct_resolver=None,
        decl_map=None,
        by_value: bool = False,
    ) -> LaneType:
        ty: LaneType
        if isinstance(node, NamedTypeNode):
            if node.name in PRIMITIVE_TYPES:
                ty = PRIMITIVE_TYPES[node.name]
            elif node.name in self.structs:
                st = self.structs[node.name]
                if by_value and struct_resolver is not None and not st.resolved:
                    ty = struct_resolver(node.name)
                else:
                    ty = st
            elif node.name in self.unions:
                ut = self.unions[node.name]
                if by_value and struct_resolver is not None and not ut.resolved:
                    ty = struct_resolver(node.name)
                else:
                    ty = ut
            elif node.name in self.enums:
                ty = self.enums[node.name]
            else:
                raise TypeError_(f"unknown type '{node.name}'", node.span)
        elif isinstance(node, PtrTypeNode):
            # Pointee type does not require by-value layout resolution (allows self-referential pointers)
            elem = self._resolve_type(node.elem, struct_resolver, decl_map, by_value=False)
            ty = PtrType(elem=elem, is_const=node.is_const, is_alias=node.is_alias)
        elif isinstance(node, ArrayTypeNode):
            if node.length <= 0:
                raise TypeError_(f"array length must be > 0, got {node.length}", node.span)
            elem = self._resolve_type(node.elem, struct_resolver, decl_map, by_value=by_value)
            if isinstance(elem, VoidType):
                raise TypeError_("array element cannot be void", node.span)
            ty = ArrayType(elem=elem, length=node.length)
        elif isinstance(node, FnPtrTypeNode):
            ptys = tuple(self._resolve_type(p, struct_resolver, decl_map, by_value=False) for p in node.param_types)
            for pty in ptys:
                if isinstance(pty, VoidType):
                    raise TypeError_("function pointer parameter cannot be void", node.span)
            rty = self._resolve_type(node.ret_type, struct_resolver, decl_map, by_value=False)
            ty = FnPtrType(params=ptys, ret=rty)
        else:
            raise TypeError_(f"unsupported type node {node}", node.span)
        self.type_node_types[id(node)] = ty
        return ty

    def _resolve_consts(self) -> None:
        for cd in self.program.consts:
            if (
                cd.name in self.consts
                or cd.name in self.structs
                or cd.name in self.unions
                or cd.name in self.enums
                or cd.name in PRIMITIVE_TYPES
            ):
                raise TypeError_(f"duplicate or reserved const name '{cd.name}'", cd.span)
            cty = self._resolve_type(cd.type_node)
            if isinstance(cty, VoidType):
                raise TypeError_("const cannot have type void", cd.span)
            if isinstance(cty, ArrayType) and not isinstance(cty.elem, (IntType, FloatType, BoolType, EnumType)):
                raise TypeError_(f"const array element must be scalar, got {cty.elem.pretty()}", cd.span)
            if not isinstance(cty, (IntType, FloatType, BoolType, EnumType, PtrType, ArrayType, VecType)):
                raise TypeError_(f"unsupported const type {cty.pretty()}", cd.span)
            ity = self._check_expr(cd.init, expected=cty)
            if not self._types_compatible_for_assign(cty, ity):
                raise TypeError_(
                    f"const '{cd.name}' expects {cty.pretty()}, got {ity.pretty()}",
                    cd.span,
                )
            val = self._eval_const_expr(cd.init, cty)
            self.consts[cd.name] = ConstInfo(name=cd.name, ty=cty, value=val)

    def _eval_const_expr(self, expr: Expr, expected_ty: LaneType) -> object:
        if isinstance(expr, IntLitExpr):
            return int(expr.value)
        if isinstance(expr, FloatLitExpr):
            return float(expr.value)
        if isinstance(expr, BoolLitExpr):
            return bool(expr.value)
        if isinstance(expr, StrLitExpr):
            return expr.value
        if isinstance(expr, NullLitExpr):
            return None
        if isinstance(expr, IdentExpr):
            if expr.name in self.consts:
                return self.consts[expr.name].value
            raise TypeError_(f"'{expr.name}' is not a compile-time constant", expr.span)
        if isinstance(expr, ArrayLitExpr):
            elem_ty = expected_ty.elem if isinstance(expected_ty, (ArrayType, VecType)) else self.expr_types[id(expr.elements[0])]
            return tuple(self._eval_const_expr(e, elem_ty) for e in expr.elements)
        if isinstance(expr, UnaryExpr):
            v = self._eval_const_expr(expr.operand, expected_ty)
            if expr.op == "-":
                if isinstance(v, tuple):
                    return tuple(-x for x in v)  # type: ignore[operator]
                return -v  # type: ignore[operator]
            if expr.op == "!":
                return not v
            if expr.op == "~":
                if isinstance(expected_ty, IntType):
                    mask = (1 << expected_ty.bits) - 1
                    res = (~int(v)) & mask  # type: ignore[arg-type]
                    if expected_ty.signed and res >= (1 << (expected_ty.bits - 1)):
                        res -= 1 << expected_ty.bits
                    return res
                return ~int(v)  # type: ignore[arg-type]
            raise TypeError_(f"unary '{expr.op}' is not allowed in const expression", expr.span)
        if isinstance(expr, BinaryExpr):
            lty = self.expr_types[id(expr.left)]
            lv = self._eval_const_expr(expr.left, lty)
            rv = self._eval_const_expr(expr.right, lty)
            op = expr.op
            if isinstance(lty, FloatType):
                lf, rf = float(lv), float(rv)  # type: ignore[arg-type]
                if op == "+": return lf + rf
                if op == "-": return lf - rf
                if op == "*": return lf * rf
                if op == "/": return lf / rf
                if op == "==": return lf == rf
                if op == "!=": return lf != rf
                if op == "<": return lf < rf
                if op == "<=": return lf <= rf
                if op == ">": return lf > rf
                if op == ">=": return lf >= rf
            elif isinstance(lty, IntType):
                li, ri = int(lv), int(rv)  # type: ignore[arg-type]
                mask = (1 << lty.bits) - 1
                def wrap(x: int) -> int:
                    r = x & mask
                    if lty.signed and r >= (1 << (lty.bits - 1)):
                        r -= 1 << lty.bits
                    return r
                if op == "+": return wrap(li + ri)
                if op == "-": return wrap(li - ri)
                if op == "*": return wrap(li * ri)
                if op == "/": return wrap(int(li / ri)) if lty.signed else wrap((li & mask) // (ri & mask))
                if op == "%": return wrap(li - int(li / ri) * ri) if lty.signed else wrap((li & mask) % (ri & mask))
                if op == "&": return wrap(li & ri)
                if op == "|": return wrap(li | ri)
                if op == "^": return wrap(li ^ ri)
                if op == "<<": return wrap(li << (ri & (lty.bits - 1)))
                if op == ">>": return wrap((li >> (ri & (lty.bits - 1))) if lty.signed else ((li & mask) >> (ri & (lty.bits - 1))))
                if op == "==": return li == ri
                if op == "!=": return li != ri
                if op == "<": return li < ri
                if op == "<=": return li <= ri
                if op == ">": return li > ri
                if op == ">=": return li >= ri
            elif isinstance(lty, BoolType):
                if op == "&&": return bool(lv) and bool(rv)
                if op == "||": return bool(lv) or bool(rv)
                if op == "==": return bool(lv) == bool(rv)
                if op == "!=": return bool(lv) != bool(rv)
            raise TypeError_(f"binary '{op}' is not supported in const expression", expr.span)
        if isinstance(expr, FieldExpr) and isinstance(expr.base, IdentExpr) and expr.base.name in self.enums:
            et = self.enums[expr.base.name]
            val = et.get_variant(expr.field)
            assert val is not None
            return val
        if isinstance(expr, CallExpr):
            if expr.callee == "sizeof":
                assert isinstance(expr.args[0], TypeNode)
                return self.type_node_types[id(expr.args[0])].size()
            if expr.callee == "alignof":
                assert isinstance(expr.args[0], TypeNode)
                return self.type_node_types[id(expr.args[0])].align()
            if expr.callee == "offsetof":
                assert isinstance(expr.args[0], TypeNode) and isinstance(expr.args[1], IdentExpr)
                sty = self.type_node_types[id(expr.args[0])]
                assert isinstance(sty, (StructType, UnionType))
                fl = sty.get_field(expr.args[1].name)
                assert fl is not None
                return fl.offset
            if expr.callee == "splat":
                assert isinstance(expected_ty, VecType) and isinstance(expr.args[1], Expr)
                sv = self._eval_const_expr(expr.args[1], expected_ty.elem)
                return tuple(sv for _ in range(expected_ty.lanes))
            if expr.callee == "cast":
                assert isinstance(expr.args[0], Expr)
                src_ty = self.expr_types[id(expr.args[0])]
                sv = self._eval_const_expr(expr.args[0], src_ty)
                if isinstance(expected_ty, (IntType, EnumType)):
                    return int(sv)  # type: ignore[arg-type]
                if isinstance(expected_ty, FloatType):
                    return float(sv)  # type: ignore[arg-type]
                if isinstance(expected_ty, BoolType):
                    return bool(sv)
        raise TypeError_("expression is not a compile-time constant", expr.span)

    def _resolve_fn_sigs(self) -> None:
        for ex in self.program.extern_fns:
            if ex.abi != "C":
                raise TypeError_(f'unsupported extern ABI "{ex.abi}" (only "C" supported)', ex.span)
            if ex.name in self.fn_sigs:
                raise TypeError_(f"duplicate function '{ex.name}'", ex.span)
            params = tuple((p.name, self._resolve_type(p.type_node)) for p in ex.params)
            ret = self._resolve_type(ex.ret_type)
            self.fn_sigs[ex.name] = FnSig(
                name=ex.name,
                params=params,
                ret=ret,
                is_extern=True,
                cc="c",
                is_variadic=ex.is_variadic,
            )

        for fn in self.program.fns:
            if fn.name in self.fn_sigs:
                raise TypeError_(f"duplicate function '{fn.name}'", fn.span)
            inline_mode = None
            hotness = None
            cc = "c"
            fastmath = False
            fastmath_approx = False
            exported = False
            is_kernel = False
            max_group_size = None
            for attr in fn.attrs:
                if attr.name == "inline":
                    if attr.arg not in ("always", "never"):
                        raise TypeError_("@inline requires 'always' or 'never'", attr.span)
                    inline_mode = attr.arg
                elif attr.name in ("hot", "cold"):
                    if attr.arg is not None:
                        raise TypeError_(f"@{attr.name} takes no arguments", attr.span)
                    hotness = attr.name
                elif attr.name == "cc":
                    if attr.arg not in ("c", "fast"):
                        raise TypeError_("@cc requires 'c' or 'fast'", attr.span)
                    cc = attr.arg
                elif attr.name == "fastmath":
                    if attr.arg is None:
                        fastmath = True
                    elif attr.arg == "approx":
                        fastmath = True
                        fastmath_approx = True
                    else:
                        raise TypeError_("@fastmath takes no arguments or 'approx'", attr.span)
                elif attr.name == "export":
                    if attr.arg is not None:
                        raise TypeError_("@export takes no arguments", attr.span)
                    exported = True
                elif attr.name == "kernel":
                    if attr.arg is not None:
                        max_group_size = int(attr.arg) if attr.arg.isdecimal() else 0
                        if not 1 <= max_group_size <= 1024:
                            raise TypeError_("@kernel takes the largest group size (1 to 1024) or no argument", attr.span)
                    if not self.is_gpu_target:
                        raise TypeError_("@kernel requires a GPU target (--target nvptx64-nvidia-cuda or amdgcn-amd-amdhsa)", attr.span)
                    is_kernel = True
                elif attr.name == "cfg":
                    pass
                else:
                    raise TypeError_(f"unknown function attribute @{attr.name}", attr.span)
            params = tuple((p.name, self._resolve_type(p.type_node)) for p in fn.params)
            ret = self._resolve_type(fn.ret_type)
            if is_kernel:
                if not isinstance(ret, VoidType):
                    raise TypeError_(f"@kernel function '{fn.name}' must return void", fn.span)
                if cc != "c" or inline_mode == "always":
                    raise TypeError_(f"@kernel function '{fn.name}' cannot use @cc(fast) or @inline(always)", fn.span)
            self.fn_sigs[fn.name] = FnSig(
                name=fn.name,
                params=params,
                ret=ret,
                is_extern=False,
                cc=cc,
                inline_mode=inline_mode,
                hotness=hotness,
                fastmath=fastmath,
                fastmath_approx=fastmath_approx,
                exported=exported,
                is_kernel=is_kernel,
                max_group_size=max_group_size,
            )

    def _push_scope(self) -> None:
        self.scopes.append({})

    def _pop_scope(self) -> None:
        self.scopes.pop()

    def _define_var(self, info: VarInfo, span: Span) -> None:
        if info.name in self.scopes[-1]:
            raise TypeError_(f"duplicate variable '{info.name}' in same scope", span)
        self.scopes[-1][info.name] = info

    def _lookup_var(self, name: str, span: Span) -> VarInfo:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        raise TypeError_(f"undefined variable '{name}'", span)

    def _check_fn(self, fn: FnDecl) -> None:
        sig = self.fn_sigs[fn.name]
        self.current_fn = sig
        self._push_scope()
        for pname, pty in sig.params:
            if isinstance(pty, VoidType):
                raise TypeError_(f"parameter '{pname}' cannot be void", fn.span)
            self._define_var(VarInfo(name=pname, ty=pty, is_mut=False), fn.span)
        self._check_block(fn.body)
        self._pop_scope()
        self.current_fn = None

    def _check_block(self, block: BlockStmt) -> None:
        self._push_scope()
        for stmt in block.stmts:
            self._check_stmt(stmt)
        self._pop_scope()

    def _types_compatible_for_assign(self, expected: LaneType, actual: LaneType) -> bool:
        if expected == actual:
            return True
        # Pointer constness / alias relaxation: *T -> *const T, *T -> *alias T, etc.
        if isinstance(expected, PtrType) and isinstance(actual, PtrType):
            if expected.elem != actual.elem:
                return False
            if actual.is_const and not expected.is_const:
                return False
            return True
        return False

    def _check_stmt(self, stmt: Stmt) -> None:
        if isinstance(stmt, BlockStmt):
            self._check_block(stmt)
        elif isinstance(stmt, VarDeclStmt):
            vty = self._resolve_type(stmt.type_node)
            if isinstance(vty, VoidType):
                raise TypeError_("variable cannot have type void", stmt.span)
            if stmt.init is not None:
                ity = self._check_expr(stmt.init, expected=vty)
                if not self._types_compatible_for_assign(vty, ity):
                    raise TypeError_(
                        f"cannot initialize '{stmt.name}' of type {vty.pretty()} with {ity.pretty()}",
                        stmt.span,
                    )
            self._define_var(VarInfo(name=stmt.name, ty=vty, is_mut=stmt.is_mut), stmt.span)
        elif isinstance(stmt, AssignStmt):
            tty = self._check_lvalue(stmt.target)
            vty = self._check_expr(stmt.value, expected=tty)
            if not self._types_compatible_for_assign(tty, vty):
                raise TypeError_(
                    f"cannot assign {vty.pretty()} to {tty.pretty()}",
                    stmt.span,
                )
        elif isinstance(stmt, CompoundAssignStmt):
            tty = self._check_lvalue(stmt.target)
            vty = self._check_expr(stmt.value, expected=tty)
            if tty != vty:
                raise TypeError_(
                    f"compound '{stmt.op}=' type mismatch: {tty.pretty()} vs {vty.pretty()} (no implicit conversions)",
                    stmt.span,
                )
            op = stmt.op
            if op in ("+", "-", "*", "/", "%"):
                if not (isinstance(tty, (IntType, FloatType)) or (isinstance(tty, VecType) and op != "%")):
                    raise TypeError_(f"compound '{op}=' not supported on {tty.pretty()}", stmt.span)
            elif op in ("&", "|", "^", "<<", ">>"):
                ok_mask = isinstance(tty, MaskType) and op in ("&", "|", "^")
                ok_int = isinstance(tty, IntType) or (isinstance(tty, VecType) and isinstance(tty.elem, IntType))
                if not (ok_mask or ok_int):
                    raise TypeError_(f"compound '{op}=' requires integer or mask type, got {tty.pretty()}", stmt.span)
        elif isinstance(stmt, IfStmt):
            cty = self._check_expr(stmt.cond, expected=BOOL)
            if not isinstance(cty, BoolType):
                raise TypeError_(f"if condition must be bool, got {cty.pretty()}", stmt.cond.span)
            self._check_block(stmt.then_block)
            if stmt.else_branch is not None:
                self._check_stmt(stmt.else_branch)
        elif isinstance(stmt, SwitchStmt):
            sty = self._check_expr(stmt.scrutinee)
            if not isinstance(sty, (IntType, EnumType)):
                raise TypeError_(f"switch scrutinee must be integer or enum, got {sty.pretty()}", stmt.scrutinee.span)
            seen_vals: set[int] = set()
            seen_default = False
            for case in stmt.cases:
                if not case.values:
                    if seen_default:
                        raise TypeError_("duplicate default arm in switch", case.span)
                    seen_default = True
                    self.resolved_switch_cases[id(case)] = []
                else:
                    resolved_vals: list[int] = []
                    for item in case.values:
                        if isinstance(item, tuple):
                            ename, vname = item
                            et = self.enums.get(ename)
                            if et is None:
                                raise TypeError_(f"unknown enum '{ename}' in switch case", case.span)
                            if isinstance(sty, EnumType) and sty.name != ename:
                                raise TypeError_(
                                    f"switch case '{ename}.{vname}' does not match scrutinee enum '{sty.name}'",
                                    case.span,
                                )
                            if isinstance(sty, IntType):
                                raise TypeError_(
                                    f"cannot match enum case '{ename}.{vname}' against integer scrutinee {sty.pretty()} (use cast)",
                                    case.span,
                                )
                            v = et.get_variant(vname)
                            if v is None:
                                raise TypeError_(f"enum '{ename}' has no variant '{vname}'", case.span)
                        else:
                            if isinstance(sty, EnumType):
                                raise TypeError_(
                                    f"switch on enum '{sty.name}' requires '{sty.name}.Variant' case labels, got integer {item}",
                                    case.span,
                                )
                            v = item
                        if v in seen_vals:
                            raise TypeError_(f"duplicate case value {v} in switch", case.span)
                        seen_vals.add(v)
                        resolved_vals.append(v)
                    self.resolved_switch_cases[id(case)] = resolved_vals
                self._check_block(case.body)
        elif isinstance(stmt, LoopStmt):
            self.loop_depth += 1
            self._check_block(stmt.body)
            self.loop_depth -= 1
        elif isinstance(stmt, WhileStmt):
            cty = self._check_expr(stmt.cond, expected=BOOL)
            if not isinstance(cty, BoolType):
                raise TypeError_(f"while condition must be bool, got {cty.pretty()}", stmt.cond.span)
            self.loop_depth += 1
            self._check_block(stmt.body)
            self.loop_depth -= 1
        elif isinstance(stmt, (BreakStmt, ContinueStmt)):
            if self.loop_depth <= 0:
                raise TypeError_("break/continue outside of loop", stmt.span)
        elif isinstance(stmt, ReturnStmt):
            assert self.current_fn is not None
            expected_ret = self.current_fn.ret
            if stmt.musttail:
                if not isinstance(stmt.value, (CallExpr, IndirectCallExpr)):
                    raise TypeError_("musttail return requires a direct or indirect function call", stmt.span)
            if stmt.value is None:
                if not isinstance(expected_ret, VoidType):
                    raise TypeError_(
                        f"missing return value for function returning {expected_ret.pretty()}",
                        stmt.span,
                    )
            else:
                vty = self._check_expr(stmt.value, expected=expected_ret)
                if not self._types_compatible_for_assign(expected_ret, vty):
                    raise TypeError_(
                        f"return type mismatch: expected {expected_ret.pretty()}, got {vty.pretty()}",
                        stmt.span,
                    )
        elif isinstance(stmt, ExprStmt):
            self._check_expr(stmt.expr)
        else:
            raise TypeError_(f"unhandled statement {stmt}", stmt.span)

    def _check_lvalue(self, expr: Expr) -> LaneType:
        if isinstance(expr, IdentExpr):
            for scope in reversed(self.scopes):
                if expr.name in scope:
                    var = scope[expr.name]
                    if not var.is_mut:
                        raise TypeError_(f"cannot assign to immutable binding '{expr.name}' (use var)", expr.span)
                    self.expr_types[id(expr)] = var.ty
                    return var.ty
            if expr.name in self.consts:
                raise TypeError_(f"cannot assign to module const '{expr.name}'", expr.span)
            raise TypeError_(f"undefined variable '{expr.name}'", expr.span)
        if isinstance(expr, UnaryExpr) and expr.op == "*":
            pty = self._check_expr(expr.operand)
            if not isinstance(pty, PtrType):
                raise TypeError_(f"cannot dereference non-pointer type {pty.pretty()}", expr.span)
            if pty.is_const:
                raise TypeError_(f"cannot write through const pointer {pty.pretty()}", expr.span)
            self.expr_types[id(expr)] = pty.elem
            return pty.elem
        if isinstance(expr, FieldExpr):
            bty = self._check_lvalue_or_ptr(expr.base)
            if isinstance(bty, PtrType):
                if bty.is_const:
                    raise TypeError_(f"cannot mutate field through const pointer {bty.pretty()}", expr.span)
                bty = bty.elem
            if not isinstance(bty, (StructType, UnionType)):
                raise TypeError_(f"field access on non-struct/union {bty.pretty()}", expr.span)
            fl = bty.get_field(expr.field)
            if fl is None:
                kind = "union" if isinstance(bty, UnionType) else "struct"
                raise TypeError_(f"{kind} '{bty.name}' has no field '{expr.field}'", expr.span)
            self.expr_types[id(expr)] = fl.ty
            return fl.ty
        if isinstance(expr, IndexExpr):
            bty = self._check_lvalue_or_ptr(expr.base)
            ity = self._check_expr(expr.index, expected=U64)
            if not isinstance(ity, IntType):
                raise TypeError_(f"index must be integer, got {ity.pretty()}", expr.index.span)
            if isinstance(bty, ArrayType):
                self.expr_types[id(expr)] = bty.elem
                return bty.elem
            if isinstance(bty, PtrType):
                if bty.is_const:
                    raise TypeError_(f"cannot write through const pointer {bty.pretty()}", expr.span)
                self.expr_types[id(expr)] = bty.elem
                return bty.elem
            raise TypeError_(f"cannot index type {bty.pretty()}", expr.span)
        raise TypeError_("invalid assignment target", expr.span)

    def _check_lvalue_or_ptr(self, expr: Expr) -> LaneType:
        # Pointers themselves can be immutable bindings (`let p: *f32 = ...`) while allowing `p[i] = v`
        if isinstance(expr, IdentExpr):
            var = self._lookup_var(expr.name, expr.span)
            if isinstance(var.ty, PtrType):
                self.expr_types[id(expr)] = var.ty
                return var.ty
        return self._check_lvalue(expr)

    def _check_expr(self, expr: Expr, expected: Optional[LaneType] = None) -> LaneType:
        ty = self._infer_expr(expr, expected=expected)
        self.expr_types[id(expr)] = ty
        return ty

    def _infer_expr(self, expr: Expr, expected: Optional[LaneType] = None) -> LaneType:
        if isinstance(expr, IntLitExpr):
            if isinstance(expected, IntType):
                return expected
            return I64
        if isinstance(expr, FloatLitExpr):
            if isinstance(expected, FloatType):
                return expected
            return F32
        if isinstance(expr, BoolLitExpr):
            return BOOL
        if isinstance(expr, StrLitExpr):
            return PtrType(elem=U8, is_const=True, is_alias=False)
        if isinstance(expr, NullLitExpr):
            if isinstance(expected, (PtrType, FnPtrType)):
                return expected
            return PtrType(elem=U8, is_const=True, is_alias=False)
        if isinstance(expr, ArrayLitExpr):
            if len(expr.elements) == 0:
                raise TypeError_("empty array/vector literal is not allowed", expr.span)
            if isinstance(expected, ArrayType):
                if len(expr.elements) != expected.length:
                    raise TypeError_(
                        f"array literal expects {expected.length} elements for {expected.pretty()}, got {len(expr.elements)}",
                        expr.span,
                    )
                for el in expr.elements:
                    ety = self._check_expr(el, expected=expected.elem)
                    if not self._types_compatible_for_assign(expected.elem, ety):
                        raise TypeError_(
                            f"array element expects {expected.elem.pretty()}, got {ety.pretty()}",
                            el.span,
                        )
                return expected
            if isinstance(expected, VecType):
                if len(expr.elements) != expected.lanes:
                    raise TypeError_(
                        f"vector literal expects {expected.lanes} lanes for {expected.pretty()}, got {len(expr.elements)}",
                        expr.span,
                    )
                for el in expr.elements:
                    ety = self._check_expr(el, expected=expected.elem)
                    if ety != expected.elem:
                        raise TypeError_(
                            f"vector lane expects {expected.elem.pretty()}, got {ety.pretty()}",
                            el.span,
                        )
                return expected
            first_ty = self._check_expr(expr.elements[0])
            for el in expr.elements[1:]:
                ety = self._check_expr(el, expected=first_ty)
                if not self._types_compatible_for_assign(first_ty, ety):
                    raise TypeError_(
                        f"inconsistent array literal element type: expected {first_ty.pretty()}, got {ety.pretty()}",
                        el.span,
                    )
            return ArrayType(elem=first_ty, length=len(expr.elements))
        if isinstance(expr, IdentExpr):
            for scope in reversed(self.scopes):
                if expr.name in scope:
                    return scope[expr.name].ty
            if expr.name in self.consts:
                return self.consts[expr.name].ty
            if expr.name in self.fn_sigs:
                sig = self.fn_sigs[expr.name]
                if sig.cc != "c":
                    raise TypeError_(
                        f"cannot take function pointer to @cc({sig.cc}) function '{expr.name}' (only C ABI fn pointers supported)",
                        expr.span,
                    )
                return FnPtrType(params=tuple(pty for _, pty in sig.params), ret=sig.ret)
            raise TypeError_(f"undefined variable or function '{expr.name}'", expr.span)

        if isinstance(expr, UnaryExpr):
            if expr.op == "&":
                # Address of lvalue (can also take address of immutable local or const array as *const T)
                if isinstance(expr.operand, IdentExpr):
                    for scope in reversed(self.scopes):
                        if expr.operand.name in scope:
                            v = scope[expr.operand.name]
                            self.expr_types[id(expr.operand)] = v.ty
                            return PtrType(elem=v.ty, is_const=not v.is_mut, is_alias=False)
                    if expr.operand.name in self.consts:
                        ci = self.consts[expr.operand.name]
                        if not isinstance(ci.ty, ArrayType):
                            raise TypeError_(f"cannot take address of scalar const '{ci.name}'", expr.span)
                        self.expr_types[id(expr.operand)] = ci.ty
                        return PtrType(elem=ci.ty, is_const=True, is_alias=False)
                    raise TypeError_(f"undefined variable '{expr.operand.name}'", expr.operand.span)
                if isinstance(expr.operand, IndexExpr) and isinstance(expr.operand.base, IdentExpr):
                    if not any(expr.operand.base.name in sc for sc in self.scopes) and expr.operand.base.name in self.consts:
                        oty = self._check_expr(expr.operand)
                        return PtrType(elem=oty, is_const=True, is_alias=False)
                oty = self._check_expr(expr.operand)
                return PtrType(elem=oty, is_const=False, is_alias=False)
            if expr.op == "*":
                pty = self._check_expr(expr.operand)
                if not isinstance(pty, PtrType):
                    raise TypeError_(f"cannot dereference {pty.pretty()}", expr.span)
                return pty.elem
            if expr.op == "-":
                oty = self._check_expr(expr.operand, expected=expected)
                if isinstance(oty, (IntType, FloatType, VecType)):
                    return oty
                raise TypeError_(f"cannot negate {oty.pretty()}", expr.span)
            if expr.op == "!":
                oty = self._check_expr(expr.operand, expected=expected if isinstance(expected, MaskType) else BOOL)
                if isinstance(oty, (BoolType, MaskType)):
                    return oty
                raise TypeError_(f"'!' requires bool or maskN, got {oty.pretty()}", expr.span)
            if expr.op == "~":
                oty = self._check_expr(expr.operand, expected=expected)
                if isinstance(oty, (IntType, MaskType)) or (isinstance(oty, VecType) and isinstance(oty.elem, IntType)):
                    return oty
                raise TypeError_(f"'~' requires integer or maskN, got {oty.pretty()}", expr.span)
            raise TypeError_(f"unknown unary op {expr.op}", expr.span)

        if isinstance(expr, BinaryExpr):
            op = expr.op
            if op in ("&&", "||"):
                lt = self._check_expr(expr.left, expected=BOOL)
                rt = self._check_expr(expr.right, expected=BOOL)
                if not isinstance(lt, BoolType) or not isinstance(rt, BoolType):
                    raise TypeError_(f"'{op}' requires bool operands", expr.span)
                return BOOL

            # Infer left/right with contextual literal typing
            lt: LaneType
            rt: LaneType
            if isinstance(expr.left, (IntLitExpr, FloatLitExpr, NullLitExpr)) and not isinstance(
                expr.right, (IntLitExpr, FloatLitExpr, NullLitExpr)
            ):
                rt = self._check_expr(expr.right, expected=expected if op not in ("==", "!=", "<", "<=", ">", ">=") else None)
                lt = self._check_expr(expr.left, expected=rt)
            else:
                lt = self._check_expr(expr.left, expected=expected if op not in ("==", "!=", "<", "<=", ">", ">=") else None)
                rt = self._check_expr(expr.right, expected=lt)

            if lt != rt:
                raise TypeError_(
                    f"binary '{op}' type mismatch: {lt.pretty()} vs {rt.pretty()} (no implicit conversions)",
                    expr.span,
                )

            if op in ("==", "!=", "<", "<=", ">", ">="):
                if isinstance(lt, VecType):
                    return MaskType(lt.lanes)
                if not isinstance(lt, (IntType, FloatType, BoolType, PtrType, EnumType)):
                    raise TypeError_(f"cannot compare type {lt.pretty()}", expr.span)
                return BOOL

            if op in ("+", "-", "*", "/", "%"):
                if isinstance(lt, (IntType, FloatType)):
                    return lt
                if isinstance(lt, VecType) and op != "%":
                    return lt
                raise TypeError_(f"arithmetic '{op}' not supported on {lt.pretty()}", expr.span)

            if op in ("&", "|", "^", "<<", ">>"):
                if isinstance(lt, MaskType) and op in ("&", "|", "^"):
                    return lt
                if isinstance(lt, IntType) or (isinstance(lt, VecType) and isinstance(lt.elem, IntType)):
                    return lt
                raise TypeError_(f"bitwise '{op}' requires integer or mask type, got {lt.pretty()}", expr.span)

            raise TypeError_(f"unknown binary op {op}", expr.span)

        if isinstance(expr, FieldExpr):
            if (
                isinstance(expr.base, IdentExpr)
                and expr.base.name in self.enums
                and not any(expr.base.name in sc for sc in self.scopes)
                and expr.base.name not in self.consts
            ):
                et = self.enums[expr.base.name]
                if et.get_variant(expr.field) is None:
                    raise TypeError_(f"enum '{et.name}' has no variant '{expr.field}'", expr.span)
                return et
            bty = self._check_expr(expr.base)
            if isinstance(bty, PtrType):
                bty = bty.elem
            if not isinstance(bty, (StructType, UnionType)):
                raise TypeError_(f"field access on non-struct/union {bty.pretty()}", expr.span)
            fl = bty.get_field(expr.field)
            if fl is None:
                kind = "union" if isinstance(bty, UnionType) else "struct"
                raise TypeError_(f"{kind} '{bty.name}' has no field '{expr.field}'", expr.span)
            return fl.ty

        if isinstance(expr, IndexExpr):
            bty = self._check_expr(expr.base)
            ity = self._check_expr(expr.index, expected=U64)
            if not isinstance(ity, IntType):
                raise TypeError_(f"index must be integer, got {ity.pretty()}", expr.index.span)
            if isinstance(bty, ArrayType):
                return bty.elem
            if isinstance(bty, PtrType):
                return bty.elem
            raise TypeError_(f"cannot index type {bty.pretty()}", expr.span)

        if isinstance(expr, StructLitExpr):
            st = self.structs.get(expr.struct_name)
            if st is not None:
                if len(expr.fields) != len(st.fields):
                    raise TypeError_(
                        f"struct '{st.name}' expects {len(st.fields)} fields, got {len(expr.fields)}",
                        expr.span,
                    )
                seen: set[str] = set()
                for fname, fexpr in expr.fields:
                    fl = st.get_field(fname)
                    if fl is None:
                        raise TypeError_(f"struct '{st.name}' has no field '{fname}'", fexpr.span)
                    if fname in seen:
                        raise TypeError_(f"duplicate field '{fname}' in struct literal", fexpr.span)
                    seen.add(fname)
                    vty = self._check_expr(fexpr, expected=fl.ty)
                    if not self._types_compatible_for_assign(fl.ty, vty):
                        raise TypeError_(
                            f"field '{fname}' expects {fl.ty.pretty()}, got {vty.pretty()}",
                            fexpr.span,
                        )
                return st
            ut = self.unions.get(expr.struct_name)
            if ut is not None:
                if len(expr.fields) != 1:
                    raise TypeError_(
                        f"union '{ut.name}' literal must initialize exactly 1 field, got {len(expr.fields)}",
                        expr.span,
                    )
                fname, fexpr = expr.fields[0]
                fl = ut.get_field(fname)
                if fl is None:
                    raise TypeError_(f"union '{ut.name}' has no field '{fname}'", fexpr.span)
                vty = self._check_expr(fexpr, expected=fl.ty)
                if not self._types_compatible_for_assign(fl.ty, vty):
                    raise TypeError_(
                        f"field '{fname}' expects {fl.ty.pretty()}, got {vty.pretty()}",
                        fexpr.span,
                    )
                return ut
            raise TypeError_(f"unknown struct or union '{expr.struct_name}'", expr.span)

        if isinstance(expr, CallExpr):
            return self._check_call(expr, expected=expected)

        if isinstance(expr, IndirectCallExpr):
            return self._check_indirect_call(expr)

        raise TypeError_(f"unhandled expression {expr}", expr.span)

    def _check_indirect_call(self, expr: IndirectCallExpr) -> LaneType:
        cty = self._check_expr(expr.callee_expr)
        if not isinstance(cty, FnPtrType):
            raise TypeError_(f"cannot call non-function type {cty.pretty()}", expr.span)
        if len(expr.args) != len(cty.params):
            raise TypeError_(
                f"function pointer expects {len(cty.params)} arguments, got {len(expr.args)}",
                expr.span,
            )
        for pty, arg in zip(cty.params, expr.args):
            aty = self._check_expr(arg, expected=pty)
            if not self._types_compatible_for_assign(pty, aty):
                raise TypeError_(
                    f"argument type mismatch in indirect call: expected {pty.pretty()}, got {aty.pretty()}",
                    arg.span,
                )
        return cty.ret

    def _check_call(self, expr: CallExpr, expected: Optional[LaneType]) -> LaneType:
        name = expr.callee

        # --- Builtin Intrinsics ---
        if name == "splat":
            if len(expr.args) != 2 or not isinstance(expr.args[0], TypeNode) or not isinstance(expr.args[1], Expr):
                raise TypeError_("splat expects (VecType, scalar)", expr.span)
            vty = self._resolve_type(expr.args[0])
            if not isinstance(vty, VecType):
                raise TypeError_(f"splat first arg must be vector type, got {vty.pretty()}", expr.span)
            sty = self._check_expr(expr.args[1], expected=vty.elem)
            if sty != vty.elem:
                raise TypeError_(f"splat scalar must be {vty.elem.pretty()}, got {sty.pretty()}", expr.span)
            return vty

        if name in ("load_aligned", "load_unaligned"):
            if len(expr.args) != 2 or not isinstance(expr.args[0], TypeNode) or not isinstance(expr.args[1], Expr):
                raise TypeError_(f"{name} expects (Type, ptr)", expr.span)
            rty = self._resolve_type(expr.args[0])
            pty = self._check_expr(expr.args[1])
            if not isinstance(pty, PtrType):
                raise TypeError_(f"{name} second arg must be pointer, got {pty.pretty()}", expr.span)
            return rty

        if name in ("store_aligned", "store_unaligned", "store_nt"):
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], Expr):
                raise TypeError_(f"{name} expects (ptr, value)", expr.span)
            pty = self._check_expr(expr.args[0])
            if not isinstance(pty, PtrType):
                raise TypeError_(f"{name} first arg must be pointer, got {pty.pretty()}", expr.span)
            if pty.is_const:
                raise TypeError_(f"{name} cannot write through const pointer {pty.pretty()}", expr.span)
            self._check_expr(expr.args[1])
            return VOID

        if name == "compress_store":
            if (
                len(expr.args) != 3
                or not isinstance(expr.args[0], Expr)
                or not isinstance(expr.args[1], Expr)
                or not isinstance(expr.args[2], Expr)
            ):
                raise TypeError_("compress_store expects (ptr, vec, mask)", expr.span)
            pty = self._check_expr(expr.args[0])
            if not isinstance(pty, PtrType):
                raise TypeError_(f"compress_store first arg must be pointer, got {pty.pretty()}", expr.span)
            if pty.is_const:
                raise TypeError_(f"compress_store cannot write through const pointer {pty.pretty()}", expr.span)
            vty = self._check_expr(expr.args[1])
            if not isinstance(vty, VecType):
                raise TypeError_(f"compress_store second arg must be vector, got {vty.pretty()}", expr.span)
            mty = self._check_expr(expr.args[2], expected=MaskType(vty.lanes))
            if not isinstance(mty, MaskType) or mty.lanes != vty.lanes:
                raise TypeError_(
                    f"compress_store mask must be mask{vty.lanes} for {vty.pretty()}, got {mty.pretty()}",
                    expr.span,
                )
            return VOID

        if name == "gather":
            if (
                len(expr.args) != 5
                or not isinstance(expr.args[0], TypeNode)
                or not all(isinstance(a, Expr) for a in expr.args[1:])
            ):
                raise TypeError_("gather expects (VecType, base_ptr, indices_vec, mask, passthru_vec)", expr.span)
            vty = self._resolve_type(expr.args[0])
            if not isinstance(vty, VecType):
                raise TypeError_(f"gather first arg must be vector type, got {vty.pretty()}", expr.span)
            pty = self._check_expr(expr.args[1])  # type: ignore[arg-type]
            if not isinstance(pty, PtrType) or pty.elem != vty.elem:
                raise TypeError_(
                    f"gather base pointer must be *{vty.elem.pretty()} or *const {vty.elem.pretty()}, got {pty.pretty()}",
                    expr.args[1].span,
                )
            ity = self._check_expr(expr.args[2])  # type: ignore[arg-type]
            if not (isinstance(ity, VecType) and isinstance(ity.elem, IntType) and ity.lanes == vty.lanes):
                raise TypeError_(
                    f"gather indices must be {vty.lanes}-lane integer vector, got {ity.pretty()}",
                    expr.args[2].span,
                )
            mty = self._check_expr(expr.args[3], expected=MaskType(vty.lanes))  # type: ignore[arg-type]
            if not isinstance(mty, MaskType) or mty.lanes != vty.lanes:
                raise TypeError_(
                    f"gather mask must be mask{vty.lanes}, got {mty.pretty()}",
                    expr.args[3].span,
                )
            pass_ty = self._check_expr(expr.args[4], expected=vty)  # type: ignore[arg-type]
            if pass_ty != vty:
                raise TypeError_(
                    f"gather passthru must be {vty.pretty()}, got {pass_ty.pretty()}",
                    expr.args[4].span,
                )
            return vty

        if name == "scatter":
            if len(expr.args) != 4 or not all(isinstance(a, Expr) for a in expr.args):
                raise TypeError_("scatter expects (base_ptr, indices_vec, values_vec, mask)", expr.span)
            pty = self._check_expr(expr.args[0])  # type: ignore[arg-type]
            if not isinstance(pty, PtrType):
                raise TypeError_(f"scatter first arg must be pointer, got {pty.pretty()}", expr.args[0].span)
            if pty.is_const:
                raise TypeError_(f"scatter cannot write through const pointer {pty.pretty()}", expr.args[0].span)
            vty = self._check_expr(expr.args[2])  # type: ignore[arg-type]
            if not isinstance(vty, VecType) or pty.elem != vty.elem:
                raise TypeError_(
                    f"scatter values must be vector of {pty.elem.pretty()}, got {vty.pretty()}",
                    expr.args[2].span,
                )
            ity = self._check_expr(expr.args[1])  # type: ignore[arg-type]
            if not (isinstance(ity, VecType) and isinstance(ity.elem, IntType) and ity.lanes == vty.lanes):
                raise TypeError_(
                    f"scatter indices must be {vty.lanes}-lane integer vector, got {ity.pretty()}",
                    expr.args[1].span,
                )
            mty = self._check_expr(expr.args[3], expected=MaskType(vty.lanes))  # type: ignore[arg-type]
            if not isinstance(mty, MaskType) or mty.lanes != vty.lanes:
                raise TypeError_(
                    f"scatter mask must be mask{vty.lanes}, got {mty.pretty()}",
                    expr.args[3].span,
                )
            return VOID

        if name == "fma":
            if len(expr.args) != 3:
                raise TypeError_("fma expects 3 arguments (a, b, c)", expr.span)
            assert all(isinstance(a, Expr) for a in expr.args)
            a, b, c = expr.args  # type: ignore[misc]
            ta = self._check_expr(a, expected=expected)
            tb = self._check_expr(b, expected=ta)
            tc = self._check_expr(c, expected=ta)
            if not (ta == tb == tc):
                raise TypeError_(f"fma operands must have identical types, got {ta.pretty()}, {tb.pretty()}, {tc.pretty()}", expr.span)
            if not (isinstance(ta, FloatType) or (isinstance(ta, VecType) and isinstance(ta.elem, FloatType))):
                raise TypeError_(f"fma requires float or float vector, got {ta.pretty()}", expr.span)
            return ta

        if name == "dot_bf16":
            if len(expr.args) != 3 or not all(isinstance(a, Expr) for a in expr.args):
                raise TypeError_("dot_bf16 expects (acc_f32xN, a_bf16x2N, b_bf16x2N)", expr.span)
            acc_e, a_e, b_e = expr.args  # type: ignore[misc]
            t_acc = self._check_expr(acc_e, expected=expected)
            if not (isinstance(t_acc, VecType) and t_acc.elem == F32 and t_acc.lanes in (4, 8, 16)):
                raise TypeError_(
                    f"dot_bf16 accumulator must be f32x4, f32x8, or f32x16, got {t_acc.pretty()}",
                    acc_e.span,
                )
            bf_ty = VecType(FloatType(16, is_bfloat=True), t_acc.lanes * 2)
            ta = self._check_expr(a_e, expected=bf_ty)
            tb = self._check_expr(b_e, expected=bf_ty)
            if ta != bf_ty or tb != bf_ty:
                raise TypeError_(
                    f"dot_bf16 inputs for {t_acc.pretty()} must both be {bf_ty.pretty()}, got {ta.pretty()} and {tb.pretty()}",
                    expr.span,
                )
            self.dot_builtins.add(name)
            return t_acc

        if name == "lookup16":
            want_lk = (VecType(IntType(8, True), 16), VecType(IntType(8, False), 16))
            if len(expr.args) != 2 or not all(isinstance(a, Expr) for a in expr.args):
                raise TypeError_("lookup16 expects (table_i8x16, index_u8x16)", expr.span)
            got_lk = [self._check_expr(a, expected=w) for a, w in zip(expr.args, want_lk)]  # type: ignore[arg-type]
            if tuple(got_lk) != want_lk:
                raise TypeError_(f"lookup16 expects (i8x16, u8x16), got ({', '.join(t.pretty() for t in got_lk)})", expr.span)
            return want_lk[0]

        if name in ("dot_i8", "matmul_i8"):
            if len(expr.args) != 3 or not all(isinstance(a, Expr) for a in expr.args):
                raise TypeError_(f"{name} expects (acc_i32x4, a_i8x16, b_i8x16)", expr.span)
            want = (VecType(IntType(32, True), 4), VecType(IntType(8, True), 16), VecType(IntType(8, True), 16))
            got = [self._check_expr(a, expected=w) for a, w in zip(expr.args, want)]  # type: ignore[arg-type]
            if tuple(got) != want:
                raise TypeError_(
                    f"{name} expects (i32x4, i8x16, i8x16), got ({', '.join(t.pretty() for t in got)})", expr.span
                )
            self.dot_builtins.add(name)
            return want[0]

        if name in ("sqrt", "rsqrt_approx", "rcp_approx"):
            if len(expr.args) != 1 or not isinstance(expr.args[0], Expr):
                raise TypeError_(f"{name} expects 1 argument", expr.span)
            ta = self._check_expr(expr.args[0], expected=expected)
            if not (isinstance(ta, FloatType) or (isinstance(ta, VecType) and isinstance(ta.elem, FloatType))):
                raise TypeError_(f"{name} requires float or float vector, got {ta.pretty()}", expr.span)
            if name in ("rsqrt_approx", "rcp_approx") and self.current_fn is not None:
                self.fn_uses_approx.add(self.current_fn.name)
            return ta

        if name in ("hsum", "hmin", "hmax"):
            if len(expr.args) != 1 or not isinstance(expr.args[0], Expr):
                raise TypeError_(f"{name} expects (vector)", expr.span)
            vt = self._check_expr(expr.args[0])
            if not isinstance(vt, VecType):
                raise TypeError_(f"{name} requires vector type, got {vt.pretty()}", expr.span)
            return vt.elem

        if name == "extract":
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], Expr):
                raise TypeError_("extract expects (vec_or_mask, lane_index)", expr.span)
            vt = self._check_expr(expr.args[0])
            if not isinstance(vt, (VecType, MaskType)):
                raise TypeError_(f"extract first arg must be vector or mask, got {vt.pretty()}", expr.span)
            it = self._check_expr(expr.args[1], expected=U32)
            if not isinstance(it, IntType):
                raise TypeError_(f"extract index must be integer, got {it.pretty()}", expr.args[1].span)
            if isinstance(expr.args[1], IntLitExpr) and not (0 <= expr.args[1].value < vt.lanes):
                raise TypeError_(f"extract lane index {expr.args[1].value} out of range 0..{vt.lanes - 1}", expr.args[1].span)
            return vt.elem if isinstance(vt, VecType) else BOOL

        if name == "insert":
            if (
                len(expr.args) != 3
                or not isinstance(expr.args[0], Expr)
                or not isinstance(expr.args[1], Expr)
                or not isinstance(expr.args[2], Expr)
            ):
                raise TypeError_("insert expects (vec_or_mask, lane_index, value)", expr.span)
            vt = self._check_expr(expr.args[0], expected=expected)
            if not isinstance(vt, (VecType, MaskType)):
                raise TypeError_(f"insert first arg must be vector or mask, got {vt.pretty()}", expr.span)
            it = self._check_expr(expr.args[1], expected=U32)
            if not isinstance(it, IntType):
                raise TypeError_(f"insert index must be integer, got {it.pretty()}", expr.args[1].span)
            if isinstance(expr.args[1], IntLitExpr) and not (0 <= expr.args[1].value < vt.lanes):
                raise TypeError_(f"insert lane index {expr.args[1].value} out of range 0..{vt.lanes - 1}", expr.args[1].span)
            elem_ty = vt.elem if isinstance(vt, VecType) else BOOL
            val_ty = self._check_expr(expr.args[2], expected=elem_ty)
            if val_ty != elem_ty:
                raise TypeError_(f"insert value expects {elem_ty.pretty()}, got {val_ty.pretty()}", expr.args[2].span)
            return vt

        if name == "abs":
            if len(expr.args) != 1 or not isinstance(expr.args[0], Expr):
                raise TypeError_("abs expects 1 argument", expr.span)
            ta = self._check_expr(expr.args[0], expected=expected)
            if isinstance(ta, (FloatType, IntType)) or isinstance(ta, VecType):
                return ta
            raise TypeError_(f"abs requires numeric scalar or vector, got {ta.pretty()}", expr.span)

        if name in ("any", "all"):
            if len(expr.args) != 1 or not isinstance(expr.args[0], Expr):
                raise TypeError_(f"{name} expects (maskN)", expr.span)
            mt = self._check_expr(expr.args[0])
            if not isinstance(mt, MaskType):
                raise TypeError_(f"{name} requires maskN, got {mt.pretty()}", expr.span)
            return BOOL

        if name == "bitmask":
            if len(expr.args) != 1 or not isinstance(expr.args[0], Expr):
                raise TypeError_("bitmask expects (maskN)", expr.span)
            mt = self._check_expr(expr.args[0])
            if not isinstance(mt, MaskType):
                raise TypeError_(f"bitmask requires maskN, got {mt.pretty()}", expr.span)
            return U64 if mt.lanes > 32 else U32

        if name in ("ctz", "clz", "popcnt", "bswap", "bitreverse"):
            if len(expr.args) != 1 or not isinstance(expr.args[0], Expr):
                raise TypeError_(f"{name} expects (int)", expr.span)
            ta = self._check_expr(expr.args[0], expected=expected)
            if not isinstance(ta, IntType):
                raise TypeError_(f"{name} requires integer type, got {ta.pretty()}", expr.span)
            if name == "bswap" and ta.bits not in (16, 32, 64):
                raise TypeError_(f"bswap requires 16/32/64-bit integer, got {ta.pretty()}", expr.span)
            return ta

        if name in ("rotl", "rotr"):
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], Expr):
                raise TypeError_(f"{name} expects (int, shift)", expr.span)
            ta = self._check_expr(expr.args[0], expected=expected)
            if not isinstance(ta, IntType):
                raise TypeError_(f"{name} requires integer type, got {ta.pretty()}", expr.span)
            tb = self._check_expr(expr.args[1], expected=ta)
            if tb != ta:
                raise TypeError_(f"{name} shift type must match value ({ta.pretty()}), got {tb.pretty()}", expr.args[1].span)
            return ta

        if name == "fence":
            if len(expr.args) != 1 or not isinstance(expr.args[0], IdentExpr):
                raise TypeError_("fence expects (ordering: acquire|release|acq_rel|seq_cst)", expr.span)
            if expr.args[0].name not in ("acquire", "release", "acq_rel", "seq_cst"):
                raise TypeError_(f"invalid fence ordering '{expr.args[0].name}'", expr.args[0].span)
            return VOID

        if name == "atomic_load":
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], IdentExpr):
                raise TypeError_("atomic_load expects (ptr, ordering)", expr.span)
            pty = self._check_expr(expr.args[0])
            if not isinstance(pty, PtrType) or not isinstance(pty.elem, (IntType, PtrType)):
                raise TypeError_(f"atomic_load requires pointer to integer or pointer, got {pty.pretty()}", expr.span)
            if expr.args[1].name not in ("relaxed", "acquire", "seq_cst"):
                raise TypeError_(f"invalid atomic_load ordering '{expr.args[1].name}'", expr.args[1].span)
            return pty.elem

        if name == "atomic_store":
            if (
                len(expr.args) != 3
                or not isinstance(expr.args[0], Expr)
                or not isinstance(expr.args[1], Expr)
                or not isinstance(expr.args[2], IdentExpr)
            ):
                raise TypeError_("atomic_store expects (ptr, value, ordering)", expr.span)
            pty = self._check_expr(expr.args[0])
            if not isinstance(pty, PtrType) or not isinstance(pty.elem, (IntType, PtrType)):
                raise TypeError_(f"atomic_store requires pointer to integer or pointer, got {pty.pretty()}", expr.span)
            if pty.is_const:
                raise TypeError_(f"atomic_store cannot write through const pointer {pty.pretty()}", expr.span)
            vty = self._check_expr(expr.args[1], expected=pty.elem)
            if not self._types_compatible_for_assign(pty.elem, vty):
                raise TypeError_(f"atomic_store value mismatch: expected {pty.elem.pretty()}, got {vty.pretty()}", expr.span)
            if expr.args[2].name not in ("relaxed", "release", "seq_cst"):
                raise TypeError_(f"invalid atomic_store ordering '{expr.args[2].name}'", expr.args[2].span)
            return VOID

        if name in ("atomic_add", "atomic_sub", "atomic_xchg"):
            if (
                len(expr.args) != 3
                or not isinstance(expr.args[0], Expr)
                or not isinstance(expr.args[1], Expr)
                or not isinstance(expr.args[2], IdentExpr)
            ):
                raise TypeError_(f"{name} expects (ptr, value, ordering)", expr.span)
            pty = self._check_expr(expr.args[0])
            if not isinstance(pty, PtrType) or not isinstance(pty.elem, IntType):
                raise TypeError_(f"{name} requires pointer to integer, got {pty.pretty()}", expr.span)
            if pty.is_const:
                raise TypeError_(f"{name} cannot write through const pointer {pty.pretty()}", expr.span)
            vty = self._check_expr(expr.args[1], expected=pty.elem)
            if vty != pty.elem:
                raise TypeError_(f"{name} value mismatch: expected {pty.elem.pretty()}, got {vty.pretty()}", expr.span)
            if expr.args[2].name not in ("relaxed", "acquire", "release", "acq_rel", "seq_cst"):
                raise TypeError_(f"invalid {name} ordering '{expr.args[2].name}'", expr.args[2].span)
            return pty.elem

        if name == "atomic_cas":
            if (
                len(expr.args) != 4
                or not isinstance(expr.args[0], Expr)
                or not isinstance(expr.args[1], Expr)
                or not isinstance(expr.args[2], Expr)
                or not isinstance(expr.args[3], IdentExpr)
            ):
                raise TypeError_("atomic_cas expects (ptr, expected, desired, ordering)", expr.span)
            pty = self._check_expr(expr.args[0])
            if not isinstance(pty, PtrType) or not isinstance(pty.elem, (IntType, PtrType)):
                raise TypeError_(f"atomic_cas requires pointer to integer or pointer, got {pty.pretty()}", expr.span)
            if pty.is_const:
                raise TypeError_(f"atomic_cas cannot write through const pointer {pty.pretty()}", expr.span)
            ety = self._check_expr(expr.args[1], expected=pty.elem)
            dty = self._check_expr(expr.args[2], expected=pty.elem)
            if not self._types_compatible_for_assign(pty.elem, ety) or not self._types_compatible_for_assign(pty.elem, dty):
                raise TypeError_(f"atomic_cas operand type mismatch for {pty.elem.pretty()}", expr.span)
            if expr.args[3].name not in ("relaxed", "acquire", "release", "acq_rel", "seq_cst"):
                raise TypeError_(f"invalid atomic_cas ordering '{expr.args[3].name}'", expr.args[3].span)
            return BOOL

        if name == "shuffle":
            if len(expr.args) < 3 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], Expr):
                raise TypeError_("shuffle expects (vecA, vecB, lane_idx...)", expr.span)
            va = self._check_expr(expr.args[0])
            vb = self._check_expr(expr.args[1], expected=va)
            if not isinstance(va, VecType) or va != vb:
                raise TypeError_(f"shuffle requires two identical vector types, got {va.pretty()}, {vb.pretty()}", expr.span)
            indices = expr.args[2:]
            # The number of indices decides the result width
            res = VecType(va.elem, len(indices))
            if res not in PRIMITIVE_TYPES.values():
                raise TypeError_(
                    f"shuffle with {len(indices)} lane indices needs {res.pretty()}, which is not a supported vector type",
                    expr.span,
                )
            for idx_arg in indices:
                if not isinstance(idx_arg, IntLitExpr) or not (0 <= idx_arg.value < va.lanes * 2):
                    raise TypeError_(f"shuffle lane index must be integer literal in 0..{va.lanes * 2 - 1}", expr.span)
            return res

        if name in ("min", "max"):
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], Expr):
                raise TypeError_(f"{name} expects 2 arguments", expr.span)
            ta = self._check_expr(expr.args[0], expected=expected)
            tb = self._check_expr(expr.args[1], expected=ta)
            if ta != tb:
                raise TypeError_(f"{name} operand type mismatch: {ta.pretty()} vs {tb.pretty()}", expr.span)
            return ta

        if name == "select":
            if len(expr.args) != 3:
                raise TypeError_("select expects (cond_or_mask, a, b)", expr.span)
            assert all(isinstance(a, Expr) for a in expr.args)
            cond, a, b = expr.args  # type: ignore[misc]
            ta = self._check_expr(a, expected=expected)
            tb = self._check_expr(b, expected=ta)
            if ta != tb:
                raise TypeError_(f"select branch types mismatch: {ta.pretty()} vs {tb.pretty()}", expr.span)
            cond_expected = MaskType(ta.lanes) if isinstance(ta, VecType) else BOOL
            ct = self._check_expr(cond, expected=cond_expected)
            if isinstance(ct, BoolType):
                return ta
            if isinstance(ct, MaskType):
                if not isinstance(ta, VecType) or ta.lanes != ct.lanes:
                    raise TypeError_(
                        f"lane-wise select with {ct.pretty()} requires {ct.lanes}-lane vector, got {ta.pretty()}",
                        expr.span,
                    )
                return ta
            raise TypeError_(f"select condition must be bool or maskN, got {ct.pretty()}", cond.span)

        if name == "ptr_add":
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], Expr):
                raise TypeError_("ptr_add expects (ptr, offset)", expr.span)
            pty = self._check_expr(expr.args[0])
            if not isinstance(pty, PtrType):
                raise TypeError_(f"ptr_add first arg must be pointer, got {pty.pretty()}", expr.span)
            oty = self._check_expr(expr.args[1], expected=U64)
            if not isinstance(oty, IntType):
                raise TypeError_(f"ptr_add offset must be integer, got {oty.pretty()}", expr.span)
            return pty

        if name in ("add_nsw", "sub_nsw", "mul_nsw"):
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], Expr):
                raise TypeError_(f"{name} expects 2 signed integer arguments", expr.span)
            ta = self._check_expr(expr.args[0], expected=expected)
            tb = self._check_expr(expr.args[1], expected=ta)
            if ta != tb or not isinstance(ta, IntType) or not ta.signed:
                raise TypeError_(f"{name} requires matching signed integers, got {ta.pretty()}, {tb.pretty()}", expr.span)
            return ta

        if name in ("cast", "bitcast"):
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], TypeNode):
                raise TypeError_(f"{name} expects (expr, TargetType)", expr.span)
            src_ty = self._check_expr(expr.args[0])
            dst_ty = self._resolve_type(expr.args[1])
            if name == "bitcast" and src_ty.size() != dst_ty.size():
                raise TypeError_(
                    f"bitcast requires equal sizes: {src_ty.pretty()} ({src_ty.size()}B) vs {dst_ty.pretty()} ({dst_ty.size()}B)",
                    expr.span,
                )
            if name == "cast" and (isinstance(src_ty, VecType) or isinstance(dst_ty, VecType)):
                if not (isinstance(src_ty, VecType) and isinstance(dst_ty, VecType) and src_ty.lanes == dst_ty.lanes):
                    raise TypeError_(
                        f"vector cast requires matching lane counts: {src_ty.pretty()} -> {dst_ty.pretty()}",
                        expr.span,
                    )
            return dst_ty

        if name in ("sizeof", "alignof"):
            if len(expr.args) != 1 or not isinstance(expr.args[0], TypeNode):
                raise TypeError_(f"{name} expects (Type)", expr.span)
            self._resolve_type(expr.args[0])
            return expected if isinstance(expected, IntType) else U64

        if name == "offsetof":
            if len(expr.args) != 2 or not isinstance(expr.args[0], TypeNode) or not isinstance(expr.args[1], IdentExpr):
                raise TypeError_("offsetof expects (StructOrUnionType, field_name)", expr.span)
            sty = self._resolve_type(expr.args[0])
            if not isinstance(sty, (StructType, UnionType)):
                raise TypeError_(f"offsetof requires struct or union type, got {sty.pretty()}", expr.span)
            fl = sty.get_field(expr.args[1].name)
            if fl is None:
                raise TypeError_(f"type '{sty.name}' has no field '{expr.args[1].name}'", expr.span)
            return expected if isinstance(expected, IntType) else U64

        if name in ("prefetch_r", "prefetch_w"):
            if len(expr.args) != 2 or not isinstance(expr.args[0], Expr) or not isinstance(expr.args[1], IntLitExpr):
                raise TypeError_(f"{name} expects (ptr, locality_int_0_to_3)", expr.span)
            pty = self._check_expr(expr.args[0])
            if not isinstance(pty, PtrType):
                raise TypeError_(f"{name} first arg must be pointer, got {pty.pretty()}", expr.span)
            loc = expr.args[1].value
            if not (0 <= loc <= 3):
                raise TypeError_(f"{name} locality must be 0..3, got {loc}", expr.span)
            return VOID

        if name == "assume":
            if len(expr.args) != 1 or not isinstance(expr.args[0], Expr):
                raise TypeError_("assume expects (bool)", expr.span)
            ct = self._check_expr(expr.args[0], expected=BOOL)
            if not isinstance(ct, BoolType):
                raise TypeError_(f"assume requires bool, got {ct.pretty()}", expr.span)
            return VOID

        if name == "unreachable":
            if len(expr.args) != 0:
                raise TypeError_("unreachable takes no arguments", expr.span)
            return VOID

        if name in GPU_INDEX_BUILTINS:
            if not self.is_gpu_target:
                raise TypeError_(f"{name} requires a GPU target (--target nvptx64-nvidia-cuda or amdgcn-amd-amdhsa)", expr.span)
            if len(expr.args) != 1 or not isinstance(expr.args[0], IntLitExpr) or not 0 <= expr.args[0].value <= 2:
                raise TypeError_(f"{name} expects (dimension: literal 0, 1 or 2)", expr.span)
            return U32

        if name == "gpu_shared":
            if not self.is_gpu_target:
                raise TypeError_(f"{name} requires a GPU target (--target nvptx64-nvidia-cuda or amdgcn-amd-amdhsa)", expr.span)
            if len(expr.args) != 1 or not isinstance(expr.args[0], TypeNode):
                raise TypeError_("gpu_shared expects (array type)", expr.span)
            aty = self._resolve_type(expr.args[0])
            if not isinstance(aty, ArrayType):
                raise TypeError_(f"gpu_shared requires an array type such as [f32; 256], got {aty.pretty()}", expr.span)
            return PtrType(elem=aty.elem)

        if name == "gpu_barrier":
            if not self.is_gpu_target:
                raise TypeError_(f"{name} requires a GPU target (--target nvptx64-nvidia-cuda or amdgcn-amd-amdhsa)", expr.span)
            if expr.args:
                raise TypeError_("gpu_barrier takes no arguments", expr.span)
            return VOID

        # --- Local function pointer variable call ---
        for scope in reversed(self.scopes):
            if name in scope:
                vty = scope[name].ty
                if not isinstance(vty, FnPtrType):
                    raise TypeError_(f"cannot call variable '{name}' of non-function type {vty.pretty()}", expr.span)
                if len(expr.args) != len(vty.params):
                    raise TypeError_(
                        f"function pointer '{name}' expects {len(vty.params)} arguments, got {len(expr.args)}",
                        expr.span,
                    )
                for pty, arg in zip(vty.params, expr.args):
                    if not isinstance(arg, Expr):
                        raise TypeError_("unexpected type argument in function pointer call", expr.span)
                    aty = self._check_expr(arg, expected=pty)
                    if not self._types_compatible_for_assign(pty, aty):
                        raise TypeError_(
                            f"argument type mismatch in call to '{name}': expected {pty.pretty()}, got {aty.pretty()}",
                            arg.span,
                        )
                return vty.ret

        # --- User / Extern Functions ---
        sig = self.fn_sigs.get(name)
        if sig is None:
            raise TypeError_(f"undefined function '{name}'", expr.span)
        if sig.is_kernel:
            raise TypeError_(f"@kernel function '{name}' can only be launched from the host", expr.span)
        if sig.is_variadic:
            if len(expr.args) < len(sig.params):
                raise TypeError_(
                    f"variadic function '{name}' expects at least {len(sig.params)} arguments, got {len(expr.args)}",
                    expr.span,
                )
        elif len(expr.args) != len(sig.params):
            raise TypeError_(
                f"function '{name}' expects {len(sig.params)} arguments, got {len(expr.args)}",
                expr.span,
            )
        for idx, arg in enumerate(expr.args):
            if not isinstance(arg, Expr):
                raise TypeError_("unexpected type argument in function call", expr.span)
            if idx < len(sig.params):
                pty = sig.params[idx][1]
                aty = self._check_expr(arg, expected=pty)
                if not self._types_compatible_for_assign(pty, aty):
                    raise TypeError_(
                        f"argument type mismatch in call to '{name}': expected {pty.pretty()}, got {aty.pretty()}",
                        arg.span,
                    )
            else:
                self._check_expr(arg)
        return sig.ret
