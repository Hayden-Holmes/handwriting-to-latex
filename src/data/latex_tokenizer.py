import re

LATEX_CMD = re.compile(r"\\[a-zA-Z]+")
NUMBER = re.compile(r"\d+")
SYMBOL = re.compile(r"[=+\-^_(){}]")

def tokenize_latex(expr: str):
    tokens = []
    i = 0
    while i < len(expr):
        if expr[i].isspace():
            i += 1
            continue

        m = LATEX_CMD.match(expr, i)
        if m:
            tokens.append(m.group())
            i = m.end()
            continue

        m = NUMBER.match(expr, i)
        if m:
            tokens.append(m.group())
            i = m.end()
            continue

        if SYMBOL.match(expr[i]):
            tokens.append(expr[i])
            i += 1
            continue

        # fallback single char
        tokens.append(expr[i])
        i += 1

    return tokens
