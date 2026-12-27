"""Lexer for Lane v0.1."""

from __future__ import annotations

from dataclasses import dataclass

from .ast_nodes import Span


class LexError(Exception):
    def __init__(self, msg: str, span: Span) -> None:
        super().__init__(f"{span}: lex error: {msg}")
        self.msg = msg
        self.span = span


KEYWORDS = {
    "fn",
    "extern",
    "import",
    "struct",
    "union",
    "enum",
    "align",
    "let",
    "var",
    "const",
    "alias",
    "if",
    "else",
    "switch",
    "case",
    "default",
    "loop",
    "while",
    "break",
    "continue",
    "return",
    "musttail",
    "true",
    "false",
    "null",
}

THREE_CHAR_OPS = {
    "...": "ELLIPSIS",
    "<<=": "SHL_ASSIGN",
    ">>=": "SHR_ASSIGN",
}

TWO_CHAR_OPS = {
    "->": "ARROW",
    "==": "EQ",
    "!=": "NE",
    "<=": "LE",
    ">=": "GE",
    "&&": "ANDAND",
    "||": "OROR",
    "<<": "SHL",
    ">>": "SHR",
    "+=": "PLUS_ASSIGN",
    "-=": "MINUS_ASSIGN",
    "*=": "STAR_ASSIGN",
    "/=": "SLASH_ASSIGN",
    "%=": "PERCENT_ASSIGN",
    "&=": "AMP_ASSIGN",
    "|=": "PIPE_ASSIGN",
    "^=": "CARET_ASSIGN",
}

SINGLE_CHAR_TOKENS = {
    "(": "LPAREN",
    ")": "RPAREN",
    "{": "LBRACE",
    "}": "RBRACE",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ",": "COMMA",
    ":": "COLON",
    ";": "SEMI",
    ".": "DOT",
    "@": "AT",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "&": "AMP",
    "|": "PIPE",
    "^": "CARET",
    "~": "TILDE",
    "!": "BANG",
    "=": "ASSIGN",
    "<": "LT",
    ">": "GT",
}


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    span: Span


def tokenize(source: str, filename: str = "") -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(source)
    line = 1
    col = 1

    def advance() -> str:
        nonlocal i, line, col
        ch = source[i]
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
        return ch

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in " \t\r\n":
            advance()
            continue

        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                advance()
            continue

        # Block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_span = Span(line, col, filename)
            advance()
            advance()
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                advance()
            if i + 1 >= n:
                raise LexError("unterminated block comment", start_span)
            advance()
            advance()
            continue

        start_span = Span(line, col, filename)

        # Char literal ('a', '\n', '\0', '\'', '\\', '\t', '\r') -> exact byte INT token (0..255)
        if ch == "'":
            advance()
            if i >= n:
                raise LexError("unterminated character literal", start_span)
            c = advance()
            if c == "'":
                raise LexError("empty character literal", start_span)
            if c == "\\":
                if i >= n:
                    raise LexError("unterminated escape sequence in character literal", start_span)
                esc = advance()
                esc_map = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"', "0": "\0"}
                if esc not in esc_map:
                    raise LexError(f"unknown escape \\{esc} in character literal", Span(line, col, filename))
                val_ch = esc_map[esc]
            else:
                val_ch = c
            if i >= n or source[i] != "'":
                raise LexError("unterminated or multi-character literal", start_span)
            advance()  # closing single quote
            code = ord(val_ch)
            if code > 255:
                raise LexError("character literal must be a single ASCII/byte value (0..255)", start_span)
            tokens.append(Token("INT", str(code), start_span))
            continue

        # String literal
        if ch == '"':
            advance()
            chars: list[str] = []
            while i < n and source[i] != '"':
                c = advance()
                if c == "\\":
                    if i >= n:
                        raise LexError("unterminated escape sequence", start_span)
                    esc = advance()
                    esc_map = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "0": "\0"}
                    if esc not in esc_map:
                        raise LexError(f"unknown escape \\{esc}", Span(line, col, filename))
                    chars.append(esc_map[esc])
                else:
                    chars.append(c)
            if i >= n:
                raise LexError("unterminated string literal", start_span)
            advance()  # closing quote
            tokens.append(Token("STRING", "".join(chars), start_span))
            continue

        # Numbers (hex, binary, int, float)
        if ch.isdigit():
            buf: list[str] = []
            is_float = False
            if ch == "0" and i + 1 < n and source[i + 1] in ("x", "X"):
                buf.append(advance())
                buf.append(advance())
                digits = 0
                while i < n and (source[i] in "0123456789abcdefABCDEF_"):
                    c = advance()
                    if c != "_":
                        buf.append(c)
                        digits += 1
                if digits == 0:
                    raise LexError("invalid hexadecimal literal", start_span)
                tokens.append(Token("INT", "".join(buf), start_span))
                continue

            if ch == "0" and i + 1 < n and source[i + 1] in ("b", "B"):
                buf.append(advance())
                buf.append(advance())
                digits = 0
                while i < n and (source[i] in "01_"):
                    c = advance()
                    if c != "_":
                        buf.append(c)
                        digits += 1
                if digits == 0:
                    raise LexError("invalid binary literal", start_span)
                tokens.append(Token("INT", "".join(buf), start_span))
                continue

            while i < n and (source[i].isdigit() or source[i] == "_"):
                c = advance()
                if c != "_":
                    buf.append(c)

            if i < n and source[i] == "." and i + 1 < n and source[i + 1].isdigit():
                is_float = True
                buf.append(advance())
                while i < n and (source[i].isdigit() or source[i] == "_"):
                    c = advance()
                    if c != "_":
                        buf.append(c)

            if i < n and source[i] in ("e", "E"):
                is_float = True
                buf.append(advance())
                if i < n and source[i] in ("+", "-"):
                    buf.append(advance())
                while i < n and source[i].isdigit():
                    buf.append(advance())

            tokens.append(Token("FLOAT" if is_float else "INT", "".join(buf), start_span))
            continue

        # Identifiers / keywords
        if ch.isalpha() or ch == "_":
            buf = []
            while i < n and (source[i].isalnum() or source[i] == "_"):
                buf.append(advance())
            word = "".join(buf)
            kind = word.upper() if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, start_span))
            continue

        # Three-char operators (..., <<=, >>=)
        if i + 2 < n:
            tri = source[i : i + 3]
            if tri in THREE_CHAR_OPS:
                advance()
                advance()
                advance()
                tokens.append(Token(THREE_CHAR_OPS[tri], tri, start_span))
                continue

        # Two-char operators
        if i + 1 < n:
            pair = source[i : i + 2]
            if pair in TWO_CHAR_OPS:
                advance()
                advance()
                tokens.append(Token(TWO_CHAR_OPS[pair], pair, start_span))
                continue

        # Single-char tokens
        if ch in SINGLE_CHAR_TOKENS:
            advance()
            tokens.append(Token(SINGLE_CHAR_TOKENS[ch], ch, start_span))
            continue

        raise LexError(f"unexpected character {ch!r}", start_span)

    tokens.append(Token("EOF", "", Span(line, col, filename)))
    return tokens
