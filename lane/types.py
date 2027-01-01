"""Type system and exact memory layout computation for Lane v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field


GPU_TARGETS = ("nvptx", "amdgcn")  # prefixes of the target triples that can have @kernel functions


class LaneType:
    def llvm_ir(self) -> str:
        raise NotImplementedError

    def size(self) -> int:
        raise NotImplementedError

    def align(self) -> int:
        raise NotImplementedError

    def pretty(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class VoidType(LaneType):
    def llvm_ir(self) -> str:
        return "void"

    def size(self) -> int:
        return 0

    def align(self) -> int:
        return 1

    def pretty(self) -> str:
        return "void"


@dataclass(frozen=True)
class BoolType(LaneType):
    def llvm_ir(self) -> str:
        return "i1"

    def llvm_storage_ir(self) -> str:
        return "i8"

    def size(self) -> int:
        return 1

    def align(self) -> int:
        return 1

    def pretty(self) -> str:
        return "bool"


@dataclass(frozen=True)
class IntType(LaneType):
    bits: int
    signed: bool
    is_uptr: bool = False

    def llvm_ir(self) -> str:
        return f"i{self.bits}"

    def size(self) -> int:
        return self.bits // 8

    def align(self) -> int:
        return self.bits // 8

    def pretty(self) -> str:
        if self.is_uptr:
            return "uptr"
        prefix = "i" if self.signed else "u"
        return f"{prefix}{self.bits}"


@dataclass(frozen=True)
class FloatType(LaneType):
    bits: int  # 16, 32, or 64
    is_bfloat: bool = False

    def llvm_ir(self) -> str:
        if self.is_bfloat:
            return "bfloat"
        if self.bits == 16:
            return "half"
        return "float" if self.bits == 32 else "double"

    def size(self) -> int:
        return self.bits // 8

    def align(self) -> int:
        return self.bits // 8

    def pretty(self) -> str:
        if self.is_bfloat:
            return "bf16"
        return f"f{self.bits}"


@dataclass(frozen=True)
class VecType(LaneType):
    elem: IntType | FloatType
    lanes: int

    def llvm_ir(self) -> str:
        return f"<{self.lanes} x {self.elem.llvm_ir()}>"

    def size(self) -> int:
        return self.elem.size() * self.lanes

    def align(self) -> int:
        return self.size()

    def pretty(self) -> str:
        return f"{self.elem.pretty()}x{self.lanes}"


@dataclass(frozen=True)
class MaskType(LaneType):
    lanes: int

    def llvm_ir(self) -> str:
        return f"<{self.lanes} x i1>"

    def size(self) -> int:
        return max(1, (self.lanes + 7) // 8)

    def align(self) -> int:
        return self.size()

    def pretty(self) -> str:
        return f"mask{self.lanes}"


@dataclass(frozen=True)
class PtrType(LaneType):
    elem: LaneType
    is_const: bool = False
    is_alias: bool = False

    def llvm_ir(self) -> str:
        return "ptr"

    def size(self) -> int:
        return 8

    def align(self) -> int:
        return 8

    def pretty(self) -> str:
        parts = ["*"]
        if self.is_const:
            parts.append("const ")
        if self.is_alias:
            parts.append("alias ")
        parts.append(self.elem.pretty())
        return "".join(parts)


@dataclass(frozen=True)
class ArrayType(LaneType):
    elem: LaneType
    length: int

    def llvm_ir(self) -> str:
        et = self.elem.llvm_storage_ir() if isinstance(self.elem, BoolType) else self.elem.llvm_ir()
        return f"[{self.length} x {et}]"

    def size(self) -> int:
        return self.elem.size() * self.length

    def align(self) -> int:
        return self.elem.align()

    def pretty(self) -> str:
        return f"[{self.elem.pretty()}; {self.length}]"


@dataclass(frozen=True)
class FnPtrType(LaneType):
    params: tuple[LaneType, ...]
    ret: LaneType

    def llvm_ir(self) -> str:
        return "ptr"

    def size(self) -> int:
        return 8

    def align(self) -> int:
        return 8

    def pretty(self) -> str:
        ps = ", ".join(p.pretty() for p in self.params)
        return f"fn({ps}) -> {self.ret.pretty()}"


@dataclass(frozen=True)
class FieldLayout:
    name: str
    ty: LaneType
    offset: int
    size: int
    padding_before: int
    llvm_index: int


@dataclass
class StructType(LaneType):
    name: str
    fields: tuple[FieldLayout, ...] = ()
    total_size: int = 0
    alignment: int = 1
    tail_padding: int = 0
    llvm_member_types: tuple[str, ...] = ()
    resolved: bool = False

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StructType) and self.name == other.name

    def __hash__(self) -> int:
        return hash(("StructType", self.name))

    def llvm_ir(self) -> str:
        return f"%struct.{self.name}"

    def size(self) -> int:
        return self.total_size

    def align(self) -> int:
        return self.alignment

    def pretty(self) -> str:
        return self.name

    def total_padding(self) -> int:
        return sum(f.padding_before for f in self.fields) + self.tail_padding

    def get_field(self, name: str) -> FieldLayout | None:
        for f in self.fields:
            if f.name == name:
                return f
        return None


@dataclass
class UnionType(LaneType):
    name: str
    fields: tuple[FieldLayout, ...] = ()
    total_size: int = 0
    alignment: int = 1
    resolved: bool = False

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UnionType) and self.name == other.name

    def __hash__(self) -> int:
        return hash(("UnionType", self.name))

    def llvm_ir(self) -> str:
        return f"%union.{self.name}"

    def size(self) -> int:
        return self.total_size

    def align(self) -> int:
        return self.alignment

    def pretty(self) -> str:
        return self.name

    def get_field(self, name: str) -> FieldLayout | None:
        for f in self.fields:
            if f.name == name:
                return f
        return None


@dataclass(frozen=True)
class EnumType(LaneType):
    name: str
    underlying: IntType
    variants: tuple[tuple[str, int], ...] = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, EnumType) and self.name == other.name

    def __hash__(self) -> int:
        return hash(("EnumType", self.name))

    def llvm_ir(self) -> str:
        return self.underlying.llvm_ir()

    def size(self) -> int:
        return self.underlying.size()

    def align(self) -> int:
        return self.underlying.align()

    def pretty(self) -> str:
        return self.name

    def get_variant(self, name: str) -> int | None:
        for vname, val in self.variants:
            if vname == name:
                return val
        return None


def compute_union_layout(
    name: str,
    raw_fields: list[tuple[str, LaneType]],
    explicit_align: int | None,
    target: UnionType | None = None,
) -> UnionType:
    """Compute C-compatible untagged union layout (all fields at offset 0)."""
    max_size = 0
    max_align = 1
    field_layouts: list[FieldLayout] = []
    for fname, fty in raw_fields:
        fa = fty.align()
        fs = fty.size()
        if fa > max_align:
            max_align = fa
        if fs > max_size:
            max_size = fs
        field_layouts.append(
            FieldLayout(
                name=fname,
                ty=fty,
                offset=0,
                size=fs,
                padding_before=0,
                llvm_index=0,
            )
        )
    if explicit_align is not None and explicit_align > max_align:
        max_align = explicit_align
    total_size = align_up(max(max_size, 1), max_align)
    ut = target if target is not None else UnionType(name=name)
    ut.fields = tuple(field_layouts)
    ut.total_size = total_size
    ut.alignment = max_align
    ut.resolved = True
    return ut


def align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def compute_struct_layout(
    name: str,
    raw_fields: list[tuple[str, LaneType]],
    explicit_align: int | None,
    target: StructType | None = None,
) -> StructType:
    """Compute exact C-order struct layout with explicit padding members for LLVM IR."""
    offset = 0
    max_align = 1
    field_layouts: list[FieldLayout] = []
    llvm_members: list[str] = []

    for fname, fty in raw_fields:
        fa = fty.align()
        fs = fty.size()
        max_align = max(max_align, fa)
        aligned_off = align_up(offset, fa)
        pad = aligned_off - offset
        if pad > 0:
            llvm_members.append(f"[{pad} x i8]")
        llvm_idx = len(llvm_members)
        llvm_ty = fty.llvm_storage_ir() if isinstance(fty, BoolType) else fty.llvm_ir()
        llvm_members.append(llvm_ty)
        field_layouts.append(
            FieldLayout(
                name=fname,
                ty=fty,
                offset=aligned_off,
                size=fs,
                padding_before=pad,
                llvm_index=llvm_idx,
            )
        )
        offset = aligned_off + fs

    final_align = max_align
    if explicit_align is not None:
        final_align = max(final_align, explicit_align)

    total_size = align_up(offset, final_align)
    tail_pad = total_size - offset
    if tail_pad > 0:
        llvm_members.append(f"[{tail_pad} x i8]")
    if not llvm_members:
        llvm_members.append("i8")
        total_size = max(total_size, 1)

    st = target if target is not None else StructType(name=name)
    st.fields = tuple(field_layouts)
    st.total_size = total_size
    st.alignment = final_align
    st.tail_padding = tail_pad
    st.llvm_member_types = tuple(llvm_members)
    st.resolved = True
    return st


# --- Builtin Type Table ---

VOID = VoidType()
BOOL = BoolType()
I8 = IntType(8, True)
I16 = IntType(16, True)
I32 = IntType(32, True)
I64 = IntType(64, True)
U8 = IntType(8, False)
U16 = IntType(16, False)
U32 = IntType(32, False)
U64 = IntType(64, False)
UPTR = IntType(64, False, is_uptr=True)
F16 = FloatType(16)
BF16 = FloatType(16, is_bfloat=True)
F32 = FloatType(32)
F64 = FloatType(64)

F16X4 = VecType(F16, 4)
F16X8 = VecType(F16, 8)
F16X16 = VecType(F16, 16)
F16X32 = VecType(F16, 32)
BF16X4 = VecType(BF16, 4)
BF16X8 = VecType(BF16, 8)
BF16X16 = VecType(BF16, 16)
BF16X32 = VecType(BF16, 32)
F32X4 = VecType(F32, 4)
F32X8 = VecType(F32, 8)
F32X16 = VecType(F32, 16)
F64X2 = VecType(F64, 2)
F64X4 = VecType(F64, 4)
F64X8 = VecType(F64, 8)
I32X4 = VecType(I32, 4)
I32X8 = VecType(I32, 8)
I32X16 = VecType(I32, 16)
I64X2 = VecType(I64, 2)
I64X4 = VecType(I64, 4)
I64X8 = VecType(I64, 8)
U32X4 = VecType(U32, 4)
U32X8 = VecType(U32, 8)
U32X16 = VecType(U32, 16)
U64X2 = VecType(U64, 2)
U64X4 = VecType(U64, 4)
U64X8 = VecType(U64, 8)
I8X16 = VecType(I8, 16)
I8X32 = VecType(I8, 32)
I8X64 = VecType(I8, 64)
U8X16 = VecType(U8, 16)
U8X32 = VecType(U8, 32)
U8X64 = VecType(U8, 64)

MASK2 = MaskType(2)
MASK4 = MaskType(4)
MASK8 = MaskType(8)
MASK16 = MaskType(16)
MASK32 = MaskType(32)
MASK64 = MaskType(64)

PRIMITIVE_TYPES: dict[str, LaneType] = {
    "void": VOID,
    "bool": BOOL,
    "i8": I8,
    "i16": I16,
    "i32": I32,
    "i64": I64,
    "u8": U8,
    "u16": U16,
    "u32": U32,
    "u64": U64,
    "uptr": UPTR,
    "f16": F16,
    "bf16": BF16,
    "f32": F32,
    "f64": F64,
    "f16x4": F16X4,
    "f16x8": F16X8,
    "f16x16": F16X16,
    "f16x32": F16X32,
    "bf16x4": BF16X4,
    "bf16x8": BF16X8,
    "bf16x16": BF16X16,
    "bf16x32": BF16X32,
    "f32x4": F32X4,
    "f32x8": F32X8,
    "f32x16": F32X16,
    "f64x2": F64X2,
    "f64x4": F64X4,
    "f64x8": F64X8,
    "i32x4": I32X4,
    "i32x8": I32X8,
    "i32x16": I32X16,
    "i64x2": I64X2,
    "i64x4": I64X4,
    "i64x8": I64X8,
    "u32x4": U32X4,
    "u32x8": U32X8,
    "u32x16": U32X16,
    "u64x2": U64X2,
    "u64x4": U64X4,
    "u64x8": U64X8,
    "i8x16": I8X16,
    "i8x32": I8X32,
    "i8x64": I8X64,
    "u8x16": U8X16,
    "u8x32": U8X32,
    "u8x64": U8X64,
    "mask2": MASK2,
    "mask4": MASK4,
    "mask8": MASK8,
    "mask16": MASK16,
    "mask32": MASK32,
    "mask64": MASK64,
}
