"""AST definitions for Lane v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Span:
    line: int
    col: int
    file: str = ""

    def __str__(self) -> str:
        if self.file:
            return f"{self.file}:{self.line}:{self.col}"
        return f"{self.line}:{self.col}"


# --- Type Syntax Nodes ---


@dataclass
class TypeNode:
    span: Span


@dataclass
class NamedTypeNode(TypeNode):
    name: str


@dataclass
class PtrTypeNode(TypeNode):
    elem: TypeNode
    is_const: bool = False
    is_alias: bool = False


@dataclass
class ArrayTypeNode(TypeNode):
    elem: TypeNode
    length: int


@dataclass
class FnPtrTypeNode(TypeNode):
    param_types: list[TypeNode]
    ret_type: TypeNode


# --- Top-Level Declarations ---


@dataclass
class ImportDecl:
    path: str
    span: Span
    attrs: list[Attr] = field(default_factory=list)


@dataclass
class Attr:
    name: str
    arg: Optional[str]
    span: Span


@dataclass
class FieldDecl:
    name: str
    type_node: TypeNode
    span: Span


@dataclass
class StructDecl:
    name: str
    align: Optional[int]
    fields: list[FieldDecl]
    span: Span
    attrs: list[Attr] = field(default_factory=list)


@dataclass
class UnionDecl:
    name: str
    align: Optional[int]
    fields: list[FieldDecl]
    span: Span
    attrs: list[Attr] = field(default_factory=list)


@dataclass
class EnumVariantDecl:
    name: str
    value: Optional[int]
    span: Span


@dataclass
class EnumDecl:
    name: str
    underlying_type: Optional[TypeNode]
    variants: list[EnumVariantDecl]
    span: Span
    attrs: list[Attr] = field(default_factory=list)


@dataclass
class Param:
    name: str
    type_node: TypeNode
    span: Span


@dataclass
class FnDecl:
    name: str
    params: list[Param]
    ret_type: TypeNode
    body: BlockStmt
    attrs: list[Attr]
    span: Span


@dataclass
class ExternFnDecl:
    name: str
    abi: str
    params: list[Param]
    ret_type: TypeNode
    span: Span
    is_variadic: bool = False
    attrs: list[Attr] = field(default_factory=list)


@dataclass
class ConstDecl:
    name: str
    type_node: TypeNode
    init: Expr
    span: Span
    attrs: list[Attr] = field(default_factory=list)


@dataclass
class Program:
    imports: list[ImportDecl] = field(default_factory=list)
    structs: list[StructDecl] = field(default_factory=list)
    unions: list[UnionDecl] = field(default_factory=list)
    enums: list[EnumDecl] = field(default_factory=list)
    consts: list[ConstDecl] = field(default_factory=list)
    extern_fns: list[ExternFnDecl] = field(default_factory=list)
    fns: list[FnDecl] = field(default_factory=list)


# --- Statements ---


@dataclass
class Stmt:
    span: Span


@dataclass
class BlockStmt(Stmt):
    stmts: list[Stmt]


@dataclass
class VarDeclStmt(Stmt):
    name: str
    is_mut: bool  # False = let, True = var
    type_node: TypeNode
    init: Optional[Expr]


@dataclass
class AssignStmt(Stmt):
    target: Expr
    value: Expr


@dataclass
class CompoundAssignStmt(Stmt):
    target: Expr
    op: str  # "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"
    value: Expr


@dataclass
class IfStmt(Stmt):
    cond: Expr
    branch_hint: Optional[str]  # "likely", "unlikely", or None
    then_block: BlockStmt
    else_branch: Optional[Stmt]  # BlockStmt or IfStmt or None


@dataclass
class SwitchCase:
    values: list[int | tuple[str, str]]  # empty list means `default`; tuple is (EnumName, VariantName)
    body: BlockStmt
    span: Span


@dataclass
class SwitchStmt(Stmt):
    scrutinee: Expr
    cases: list[SwitchCase]


@dataclass
class LoopStmt(Stmt):
    body: BlockStmt


@dataclass
class WhileStmt(Stmt):
    cond: Expr
    branch_hint: Optional[str]
    body: BlockStmt


@dataclass
class BreakStmt(Stmt):
    pass


@dataclass
class ContinueStmt(Stmt):
    pass


@dataclass
class ReturnStmt(Stmt):
    value: Optional[Expr]
    musttail: bool = False


@dataclass
class ExprStmt(Stmt):
    expr: Expr


# --- Expressions ---


@dataclass
class Expr:
    span: Span


@dataclass
class IntLitExpr(Expr):
    value: int


@dataclass
class FloatLitExpr(Expr):
    value: float


@dataclass
class BoolLitExpr(Expr):
    value: bool


@dataclass
class StrLitExpr(Expr):
    value: str


@dataclass
class NullLitExpr(Expr):
    pass


@dataclass
class ArrayLitExpr(Expr):
    elements: list[Expr]


@dataclass
class IdentExpr(Expr):
    name: str


@dataclass
class UnaryExpr(Expr):
    op: str  # "-", "!", "~", "*", "&"
    operand: Expr


@dataclass
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass
class CallExpr(Expr):
    callee: str
    args: list[Expr | TypeNode]


@dataclass
class IndirectCallExpr(Expr):
    callee_expr: Expr
    args: list[Expr]


@dataclass
class FieldExpr(Expr):
    base: Expr
    field: str


@dataclass
class IndexExpr(Expr):
    base: Expr
    index: Expr


@dataclass
class StructLitExpr(Expr):
    struct_name: str
    fields: list[tuple[str, Expr]]
