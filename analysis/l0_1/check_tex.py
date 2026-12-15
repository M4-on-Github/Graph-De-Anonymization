#!/usr/bin/env python3
"""Static checks of a logbook entry that cannot be compiled here (Python 3.6, stdlib).

    python3 analysis/l0_1/check_tex.py overleaf_writeups/experiments/exp_L0_1.tex

Checks, after stripping comments (an unescaped % starts one):
  1. braces balance ({ } counted, \\{ \\} skipped);
  2. every \\begin{X} has a matching \\end{X}, in order;
  3. every row of a tabular has as many cells as its column spec (\\multicolumn{n} counts n);
  4. no unescaped _ outside math, no unescaped & outside a tabular, and no unescaped
     % after text on a line (a % there would silently comment out the rest).
Prints one line per problem and exits 1 if there is any.
"""
import re
import sys

ESC = re.compile(r"\\[{}%&_$#]")


def strip_comment(line):
    out, i = [], 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2])
            i += 2
            continue
        if line[i] == "%":
            break
        out.append(line[i])
        i += 1
    return "".join(out)


def braced(text, i):
    """The content of the brace group that starts at text[i] (nested braces allowed)."""
    if i >= len(text) or text[i] != "{":
        return ""
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "{"
        depth -= text[j] == "}"
        if depth == 0:
            return text[i + 1:j]
    return text[i + 1:]


def spec_columns(spec):
    spec = re.sub(r"@\{[^}]*\}", "", spec)
    spec = re.sub(r"[pmb]\{[^}]*\}", "X", spec)
    return len(re.findall(r"[lrcX]", spec))


def main(path):
    problems = []
    lines = open(path).read().split("\n")
    body = [strip_comment(l) for l in lines]
    # 4c. % after text on a line.
    for n, l in enumerate(lines, 1):
        s = ESC.sub("", l)
        k = s.find("%")
        if k > 0 and s[:k].strip():
            problems.append("%d: unescaped %% after text" % n)
    # 1. braces.
    depth = 0
    for n, l in enumerate(body, 1):
        s = ESC.sub("", l).replace("\\\\", "")
        for ch in s:
            depth += ch == "{"
            depth -= ch == "}"
            if depth < 0:
                problems.append("%d: closing brace without opening" % n)
                depth = 0
    if depth:
        problems.append("end: %d unclosed brace(s)" % depth)
    # 2. environments, 3. tables, 4. _ and &.
    stack, table = [], None
    for n, l in enumerate(body, 1):
        for m in re.finditer(r"\\(begin|end)\{(\w+\*?)\}", l):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env, n))
                if env in ("tabular", "longtable"):
                    table = {"cols": spec_columns(braced(l, m.end())), "start": n, "buf": ""}
            else:
                if not stack or stack[-1][0] != env:
                    problems.append("%d: \\end{%s} does not match %s" % (n, env, stack[-1] if stack else "nothing"))
                else:
                    stack.pop()
                if env in ("tabular", "longtable"):
                    table = None
        s = ESC.sub("", l)
        nomath = re.sub(r"\$[^$]*\$", "", s)
        if "_" in nomath:
            problems.append("%d: unescaped _ outside math" % n)
        if table is None:
            if "&" in nomath:
                problems.append("%d: & outside a table" % n)
            continue
        if re.search(r"\\begin\{tabular", l):
            continue
        table["buf"] += " " + s
        while "\\\\" in table["buf"]:
            row, table["buf"] = table["buf"].split("\\\\", 1)
            row = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", row).strip()
            if not row:
                continue
            cells = 1 + row.count("&")
            for mc in re.finditer(r"\\multicolumn\{(\d+)\}", row):
                cells += int(mc.group(1)) - 1
            if cells != table["cols"]:
                problems.append("%d: row has %d cells, spec has %d" % (n, cells, table["cols"]))
    for env, n in stack:
        problems.append("%d: \\begin{%s} never ended" % (n, env))
    for p in problems:
        print(p)
    print("%s: %d problem(s)" % (path, len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
