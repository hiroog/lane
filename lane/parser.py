"""Recursive-descent + Pratt parser for Lane v0.1."""

from __future__ import annotations

from typing import Optional

from .ast_nodes import (
    ArrayLitExpr,
    ArrayTypeNode,
    AssignStmt,
    Attr,
    BinaryExpr,
    BlockStmt,
    BoolLitExpr,
    BreakStmt,
    CallExpr,
    CompoundAssignStmt,
    ConstDecl,
    ContinueStmt,
    EnumDecl,
    EnumVariantDecl,
    Expr,
    ExprStmt,
    ExternFnDecl,
    FieldDecl,
    FieldExpr,
    FloatLitExpr,
    FnDecl,
    FnPtrTypeNode,
    IdentExpr,
    IfStmt,
    ImportDecl,
    IndexExpr,
    IndirectCallExpr,
    IntLitExpr,
    LoopStmt,
    NamedTypeNode,
    NullLitExpr,
    Param,
    Program,
    PtrTypeNode,
    ReturnStmt,
    Span,
    Stmt,
    StrLitExpr,
    StructDecl,
    StructLitExpr,
    SwitchCase,
    SwitchStmt,
    TypeNode,
    UnaryExpr,
    UnionDecl,
    VarDeclStmt,
    WhileStmt,
)
from .lexer import Token, tokenize


class ParseError(Exception):
    def __init__(self, msg: str, span: Span) -> None:
        super().__init__(f"{span}: parse error: {msg}")
        self.msg = msg
        self.span = span


TYPE_ARG_BUILTINS: dict[str, set[int]] = {
    "splat": {0},
    "load_aligned": {0},
    "load_unaligned": {0},
    "gather": {0},
    "cast": {1},
    "bitcast": {1},
    "sizeof": {0},
    "alignof": {0},
    "offsetof": {0},
    "gpu_shared": {0},
}

COMPOUND_ASSIGN_OPS: dict[str, str] = {
    "PLUS_ASSIGN": "+",
    "MINUS_ASSIGN": "-",
    "STAR_ASSIGN": "*",
    "SLASH_ASSIGN": "/",
    "PERCENT_ASSIGN": "%",
    "AMP_ASSIGN": "&",
    "PIPE_ASSIGN": "|",
    "CARET_ASSIGN": "^",
    "SHL_ASSIGN": "<<",
    "SHR_ASSIGN": ">>",
}

PRECEDENCE: dict[str, int] = {
    "OROR": 1,
    "ANDAND": 2,
    "PIPE": 3,
    "CARET": 4,
    "AMP": 5,
    "EQ": 6,
    "NE": 6,
    "LT": 7,
    "LE": 7,
    "GT": 7,
    "GE": 7,
    "SHL": 8,
    "SHR": 8,
    "PLUS": 9,
    "MINUS": 9,
    "STAR": 10,
    "SLASH": 10,
    "PERCENT": 10,
}


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def match(self, *kinds: str) -> Optional[Token]:
        if self.cur().kind in kinds:
            return self.advance()
        return None

    def expect(self, kind: str, desc: str | None = None) -> Token:
        tok = self.cur()
        if tok.kind != kind:
            expected = desc or kind
            raise ParseError(f"expected {expected}, got {tok.kind} ({tok.value!r})", tok.span)
        return self.advance()

    # --- Top level ---

    def _validate_non_fn_attrs(self, attrs: list[Attr], kind: str) -> None:
        for a in attrs:
            if a.name != "cfg":
                raise ParseError(f"attribute @{a.name} is not allowed before {kind} (only @cfg is allowed)", a.span)

    def parse_program(self) -> Program:
        prog = Program()
        while self.cur().kind != "EOF":
            attrs = self.parse_attrs()
            tok = self.cur()
            if tok.kind == "IMPORT":
                self._validate_non_fn_attrs(attrs, "import")
                prog.imports.append(self.parse_import(attrs))
            elif tok.kind == "STRUCT":
                self._validate_non_fn_attrs(attrs, "struct")
                prog.structs.append(self.parse_struct(attrs))
            elif tok.kind == "UNION":
                self._validate_non_fn_attrs(attrs, "union")
                prog.unions.append(self.parse_union(attrs))
            elif tok.kind == "ENUM":
                self._validate_non_fn_attrs(attrs, "enum")
                prog.enums.append(self.parse_enum(attrs))
            elif tok.kind == "CONST":
                self._validate_non_fn_attrs(attrs, "const")
                prog.consts.append(self.parse_const_decl(attrs))
            elif tok.kind == "EXTERN":
                self._validate_non_fn_attrs(attrs, "extern fn")
                prog.extern_fns.append(self.parse_extern_fn(attrs))
            elif tok.kind == "FN":
                prog.fns.append(self.parse_fn(attrs))
            else:
                raise ParseError(f"expected top-level declaration, got {tok.kind} ({tok.value!r})", tok.span)
        return prog

    def parse_import(self, attrs: list[Attr]) -> ImportDecl:
        imp_tok = self.expect("IMPORT")
        path_tok = self.expect("STRING", "import path string")
        self.expect("SEMI", "';'")
        return ImportDecl(path=path_tok.value, span=imp_tok.span, attrs=attrs)

    def parse_attrs(self) -> list[Attr]:
        attrs: list[Attr] = []
        while self.cur().kind == "AT":
            at_tok = self.advance()
            name_tok = self.expect("IDENT", "attribute name")
            arg: Optional[str] = None
            if self.match("LPAREN"):
                if name_tok.value == "kernel" and self.cur().kind == "INT":
                    arg = str(self.advance().value)
                else:
                    arg = self.expect("IDENT", "attribute argument").value
                self.expect("RPAREN", "')'")
            if name_tok.value == "cfg" and not arg:
                raise ParseError("@cfg requires a target predicate, e.g. @cfg(windows) or @cfg(posix)", at_tok.span)
            attrs.append(Attr(name=name_tok.value, arg=arg, span=at_tok.span))
        return attrs

    def parse_struct(self, attrs: list[Attr]) -> StructDecl:
        st_tok = self.expect("STRUCT")
        explicit_align: Optional[int] = None
        if self.match("ALIGN"):
            self.expect("LPAREN")
            val_tok = self.expect("INT", "alignment integer")
            explicit_align = int(val_tok.value, 0)
            self.expect("RPAREN")
        name_tok = self.expect("IDENT", "struct name")
        self.expect("LBRACE")
        fields: list[FieldDecl] = []
        while self.cur().kind != "RBRACE":
            f_tok = self.expect("IDENT", "field name")
            self.expect("COLON")
            fty = self.parse_type()
            fields.append(FieldDecl(name=f_tok.value, type_node=fty, span=f_tok.span))
            if not self.match("COMMA"):
                break
        self.expect("RBRACE")
        return StructDecl(name=name_tok.value, align=explicit_align, fields=fields, span=st_tok.span, attrs=attrs)

    def parse_union(self, attrs: list[Attr]) -> UnionDecl:
        un_tok = self.expect("UNION")
        explicit_align: Optional[int] = None
        if self.match("ALIGN"):
            self.expect("LPAREN")
            val_tok = self.expect("INT", "alignment integer")
            explicit_align = int(val_tok.value, 0)
            self.expect("RPAREN")
        name_tok = self.expect("IDENT", "union name")
        self.expect("LBRACE")
        fields: list[FieldDecl] = []
        while self.cur().kind != "RBRACE":
            f_tok = self.expect("IDENT", "field name")
            self.expect("COLON")
            fty = self.parse_type()
            fields.append(FieldDecl(name=f_tok.value, type_node=fty, span=f_tok.span))
            if not self.match("COMMA"):
                break
        self.expect("RBRACE")
        return UnionDecl(name=name_tok.value, align=explicit_align, fields=fields, span=un_tok.span, attrs=attrs)

    def parse_enum(self, attrs: list[Attr]) -> EnumDecl:
        en_tok = self.expect("ENUM")
        name_tok = self.expect("IDENT", "enum name")
        underlying: Optional[TypeNode] = None
        if self.match("COLON"):
            underlying = self.parse_type()
        self.expect("LBRACE")
        variants: list[EnumVariantDecl] = []
        while self.cur().kind != "RBRACE":
            v_tok = self.expect("IDENT", "enum variant name")
            val: Optional[int] = None
            if self.match("ASSIGN"):
                neg = bool(self.match("MINUS"))
                num_tok = self.expect("INT", "enum variant integer value")
                n = int(num_tok.value, 0)
                val = -n if neg else n
            variants.append(EnumVariantDecl(name=v_tok.value, value=val, span=v_tok.span))
            if not self.match("COMMA"):
                break
        self.expect("RBRACE")
        return EnumDecl(name=name_tok.value, underlying_type=underlying, variants=variants, span=en_tok.span, attrs=attrs)

    def parse_const_decl(self, attrs: list[Attr]) -> ConstDecl:
        c_tok = self.expect("CONST")
        name_tok = self.expect("IDENT", "const name")
        self.expect("COLON")
        ty = self.parse_type()
        self.expect("ASSIGN", "'='")
        init = self.parse_expr()
        self.expect("SEMI", "';'")
        return ConstDecl(name=name_tok.value, type_node=ty, init=init, span=c_tok.span, attrs=attrs)

    def parse_extern_fn(self, attrs: list[Attr]) -> ExternFnDecl:
        ex_tok = self.expect("EXTERN")
        abi_tok = self.expect("STRING", 'ABI string (e.g. "C")')
        self.expect("FN")
        name_tok = self.expect("IDENT", "function name")
        params, is_variadic = self.parse_params(allow_variadic=True)
        self.expect("ARROW", "'->'")
        ret_type = self.parse_type()
        self.expect("SEMI", "';'")
        return ExternFnDecl(
            name=name_tok.value,
            abi=abi_tok.value,
            params=params,
            ret_type=ret_type,
            span=ex_tok.span,
            is_variadic=is_variadic,
            attrs=attrs,
        )

    def parse_fn(self, attrs: list[Attr]) -> FnDecl:
        fn_tok = self.expect("FN")
        name_tok = self.expect("IDENT", "function name")
        params, _ = self.parse_params(allow_variadic=False)
        self.expect("ARROW", "'->'")
        ret_type = self.parse_type()
        body = self.parse_block()
        return FnDecl(
            name=name_tok.value,
            params=params,
            ret_type=ret_type,
            body=body,
            attrs=attrs,
            span=fn_tok.span,
        )

    def parse_params(self, allow_variadic: bool = False) -> tuple[list[Param], bool]:
        self.expect("LPAREN")
        params: list[Param] = []
        is_variadic = False
        while self.cur().kind != "RPAREN":
            if allow_variadic and self.match("ELLIPSIS"):
                is_variadic = True
                break
            p_tok = self.expect("IDENT", "parameter name")
            self.expect("COLON")
            pty = self.parse_type()
            params.append(Param(name=p_tok.value, type_node=pty, span=p_tok.span))
            if not self.match("COMMA"):
                break
        self.expect("RPAREN")
        return params, is_variadic

    # --- Types ---

    def parse_type(self) -> TypeNode:
        tok = self.cur()
        if tok.kind == "STAR":
            self.advance()
            is_const = bool(self.match("CONST"))
            is_alias = bool(self.match("ALIAS"))
            elem = self.parse_type()
            return PtrTypeNode(span=tok.span, elem=elem, is_const=is_const, is_alias=is_alias)
        if tok.kind == "LBRACKET":
            self.advance()
            elem = self.parse_type()
            self.expect("SEMI", "';'")
            len_tok = self.expect("INT", "array length")
            length = int(len_tok.value, 0)
            self.expect("RBRACKET")
            return ArrayTypeNode(span=tok.span, elem=elem, length=length)
        if tok.kind == "FN":
            self.advance()
            self.expect("LPAREN")
            param_types: list[TypeNode] = []
            while self.cur().kind != "RPAREN":
                param_types.append(self.parse_type())
                if not self.match("COMMA"):
                    break
            self.expect("RPAREN")
            self.expect("ARROW", "'->'")
            ret_type = self.parse_type()
            return FnPtrTypeNode(span=tok.span, param_types=param_types, ret_type=ret_type)
        if tok.kind == "IDENT":
            self.advance()
            return NamedTypeNode(span=tok.span, name=tok.value)
        raise ParseError(f"expected type, got {tok.kind} ({tok.value!r})", tok.span)

    # --- Statements ---

    def parse_block(self) -> BlockStmt:
        lb = self.expect("LBRACE")
        stmts: list[Stmt] = []
        while self.cur().kind != "RBRACE":
            stmts.append(self.parse_stmt())
        self.expect("RBRACE")
        return BlockStmt(span=lb.span, stmts=stmts)

    def parse_stmt(self) -> Stmt:
        tok = self.cur()
        if tok.kind in ("LET", "VAR"):
            return self.parse_var_decl()
        if tok.kind == "IF":
            return self.parse_if()
        if tok.kind == "SWITCH":
            return self.parse_switch()
        if tok.kind == "LOOP":
            return self.parse_loop()
        if tok.kind == "WHILE":
            return self.parse_while()
        if tok.kind == "BREAK":
            self.advance()
            self.expect("SEMI")
            return BreakStmt(span=tok.span)
        if tok.kind == "CONTINUE":
            self.advance()
            self.expect("SEMI")
            return ContinueStmt(span=tok.span)
        if tok.kind == "MUSTTAIL":
            self.advance()
            self.expect("RETURN")
            val = self.parse_expr()
            self.expect("SEMI")
            return ReturnStmt(span=tok.span, value=val, musttail=True)
        if tok.kind == "RETURN":
            self.advance()
            if self.match("SEMI"):
                return ReturnStmt(span=tok.span, value=None, musttail=False)
            val = self.parse_expr()
            self.expect("SEMI")
            return ReturnStmt(span=tok.span, value=val, musttail=False)
        if tok.kind == "LBRACE":
            return self.parse_block()

        expr = self.parse_expr()
        if self.match("ASSIGN"):
            rhs = self.parse_expr()
            self.expect("SEMI")
            return AssignStmt(span=tok.span, target=expr, value=rhs)
        if self.cur().kind in COMPOUND_ASSIGN_OPS:
            op_tok = self.advance()
            rhs = self.parse_expr()
            self.expect("SEMI")
            return CompoundAssignStmt(
                span=op_tok.span,
                target=expr,
                op=COMPOUND_ASSIGN_OPS[op_tok.kind],
                value=rhs,
            )
        self.expect("SEMI")
        return ExprStmt(span=tok.span, expr=expr)

    def parse_var_decl(self) -> VarDeclStmt:
        kw = self.advance()
        is_mut = kw.kind == "VAR"
        name_tok = self.expect("IDENT", "variable name")
        self.expect("COLON")
        ty = self.parse_type()
        init: Optional[Expr] = None
        if self.match("ASSIGN"):
            init = self.parse_expr()
        elif not is_mut:
            raise ParseError("let binding must have an initializer", name_tok.span)
        self.expect("SEMI")
        return VarDeclStmt(span=kw.span, name=name_tok.value, is_mut=is_mut, type_node=ty, init=init)

    def parse_if(self) -> IfStmt:
        if_tok = self.expect("IF")
        hint: Optional[str] = None
        if self.cur().kind == "AT":
            self.advance()
            h_tok = self.expect("IDENT", "branch hint (likely or unlikely)")
            if h_tok.value not in ("likely", "unlikely"):
                raise ParseError(f"unknown branch hint @{h_tok.value}", h_tok.span)
            hint = h_tok.value
        cond = self.parse_expr(allow_struct_lit=False)
        then_block = self.parse_block()
        else_branch: Optional[Stmt] = None
        if self.match("ELSE"):
            if self.cur().kind == "IF":
                else_branch = self.parse_if()
            else:
                else_branch = self.parse_block()
        return IfStmt(
            span=if_tok.span,
            cond=cond,
            branch_hint=hint,
            then_block=then_block,
            else_branch=else_branch,
        )

    def parse_loop(self) -> LoopStmt:
        lp = self.expect("LOOP")
        body = self.parse_block()
        return LoopStmt(span=lp.span, body=body)

    def parse_while(self) -> WhileStmt:
        wh = self.expect("WHILE")
        hint: Optional[str] = None
        if self.cur().kind == "AT":
            self.advance()
            h_tok = self.expect("IDENT", "branch hint (likely or unlikely)")
            if h_tok.value not in ("likely", "unlikely"):
                raise ParseError(f"unknown branch hint @{h_tok.value}", h_tok.span)
            hint = h_tok.value
        cond = self.parse_expr(allow_struct_lit=False)
        body = self.parse_block()
        return WhileStmt(span=wh.span, cond=cond, branch_hint=hint, body=body)

    def parse_switch(self) -> SwitchStmt:
        sw = self.expect("SWITCH")
        scrutinee = self.parse_expr(allow_struct_lit=False)
        self.expect("LBRACE")
        cases: list[SwitchCase] = []
        while self.cur().kind != "RBRACE":
            tok = self.cur()
            if tok.kind == "CASE":
                self.advance()
                vals: list[int | tuple[str, str]] = []
                while True:
                    if self.cur().kind == "IDENT":
                        enum_tok = self.advance()
                        self.expect("DOT", "'.'")
                        var_tok = self.expect("IDENT", "enum variant name")
                        vals.append((enum_tok.value, var_tok.value))
                    else:
                        neg = bool(self.match("MINUS"))
                        v_tok = self.expect("INT", "integer or enum case label")
                        v = int(v_tok.value, 0)
                        vals.append(-v if neg else v)
                    if not self.match("COMMA"):
                        break
                self.expect("COLON")
                body = self.parse_block()
                cases.append(SwitchCase(values=vals, body=body, span=tok.span))
            elif tok.kind == "DEFAULT":
                self.advance()
                self.expect("COLON")
                body = self.parse_block()
                cases.append(SwitchCase(values=[], body=body, span=tok.span))
            else:
                raise ParseError(f"expected 'case' or 'default' in switch, got {tok.kind}", tok.span)
        self.expect("RBRACE")
        return SwitchStmt(span=sw.span, scrutinee=scrutinee, cases=cases)

    # --- Expressions (Pratt) ---

    def parse_expr(self, min_prec: int = 1, allow_struct_lit: bool = True) -> Expr:
        left = self.parse_unary(allow_struct_lit=allow_struct_lit)
        while True:
            tok = self.cur()
            prec = PRECEDENCE.get(tok.kind, 0)
            if prec < min_prec:
                break
            op_tok = self.advance()
            right = self.parse_expr(prec + 1, allow_struct_lit=allow_struct_lit)
            left = BinaryExpr(span=op_tok.span, op=op_tok.value, left=left, right=right)
        return left

    def parse_unary(self, allow_struct_lit: bool = True) -> Expr:
        tok = self.cur()
        if tok.kind in ("MINUS", "BANG", "TILDE", "STAR", "AMP"):
            self.advance()
            operand = self.parse_unary(allow_struct_lit=allow_struct_lit)
            return UnaryExpr(span=tok.span, op=tok.value, operand=operand)
        return self.parse_postfix(allow_struct_lit=allow_struct_lit)

    def parse_postfix(self, allow_struct_lit: bool = True) -> Expr:
        expr = self.parse_primary(allow_struct_lit=allow_struct_lit)
        while True:
            if self.match("DOT"):
                f_tok = self.expect("IDENT", "field name")
                expr = FieldExpr(span=f_tok.span, base=expr, field=f_tok.value)
            elif self.match("LBRACKET"):
                idx = self.parse_expr()
                self.expect("RBRACKET")
                expr = IndexExpr(span=idx.span, base=expr, index=idx)
            elif self.cur().kind == "LPAREN":
                lp = self.advance()
                args: list[Expr] = []
                while self.cur().kind != "RPAREN":
                    args.append(self.parse_expr())
                    if not self.match("COMMA"):
                        break
                self.expect("RPAREN")
                expr = IndirectCallExpr(span=lp.span, callee_expr=expr, args=args)
            else:
                break
        return expr

    def parse_primary(self, allow_struct_lit: bool = True) -> Expr:
        tok = self.cur()
        if tok.kind == "INT":
            self.advance()
            return IntLitExpr(span=tok.span, value=int(tok.value, 0))
        if tok.kind == "FLOAT":
            self.advance()
            return FloatLitExpr(span=tok.span, value=float(tok.value))
        if tok.kind == "TRUE":
            self.advance()
            return BoolLitExpr(span=tok.span, value=True)
        if tok.kind == "FALSE":
            self.advance()
            return BoolLitExpr(span=tok.span, value=False)
        if tok.kind == "STRING":
            self.advance()
            return StrLitExpr(span=tok.span, value=tok.value)
        if tok.kind == "NULL":
            self.advance()
            return NullLitExpr(span=tok.span)
        if tok.kind == "LBRACKET":
            self.advance()
            elems: list[Expr] = []
            while self.cur().kind != "RBRACKET":
                elems.append(self.parse_expr())
                if not self.match("COMMA"):
                    break
            self.expect("RBRACKET")
            return ArrayLitExpr(span=tok.span, elements=elems)
        if tok.kind == "LPAREN":
            self.advance()
            inner = self.parse_expr()
            self.expect("RPAREN")
            return inner
        if tok.kind == "IDENT":
            self.advance()
            # Function / builtin call
            if self.match("LPAREN"):
                args: list[Expr | TypeNode] = []
                type_positions = TYPE_ARG_BUILTINS.get(tok.value, set())
                arg_idx = 0
                while self.cur().kind != "RPAREN":
                    if arg_idx in type_positions:
                        args.append(self.parse_type())
                    else:
                        args.append(self.parse_expr())
                    arg_idx += 1
                    if not self.match("COMMA"):
                        break
                self.expect("RPAREN")
                return CallExpr(span=tok.span, callee=tok.value, args=args)
            # Struct literal: Name { field: val, ... }
            if allow_struct_lit and self.cur().kind == "LBRACE":
                self.advance()
                fields: list[tuple[str, Expr]] = []
                while self.cur().kind != "RBRACE":
                    f_tok = self.expect("IDENT", "field name")
                    self.expect("COLON")
                    f_val = self.parse_expr()
                    fields.append((f_tok.value, f_val))
                    if not self.match("COMMA"):
                        break
                self.expect("RBRACE")
                return StructLitExpr(span=tok.span, struct_name=tok.value, fields=fields)
            return IdentExpr(span=tok.span, name=tok.value)

        raise ParseError(f"unexpected token {tok.kind} ({tok.value!r}) in expression", tok.span)


def parse_source(source: str, filename: str = "") -> Program:
    tokens = tokenize(source, filename=filename)
    return Parser(tokens).parse_program()
