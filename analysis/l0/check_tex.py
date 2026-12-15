#!/usr/bin/env python3
"""Check logbook entry exp_L0.tex without compiling it.

Checks: braces balance (\\{ \\} \\% are escaped, comments stripped); every \\begin{X} has its \\end{X};
every tabular row has as many & as its header; no unescaped _ & # in text outside math, tables and
comments; no % that cuts a text line; every \\tcap has Fields and Reading; every decimal number in
the text is a value of l0_facts.tsv; every text line with a decimal number has a "% source:" comment
directly above it. Python 3.6, standard library only.
Usage: python3 analysis/l0/check_tex.py [path/to/exp_L0.tex]
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TEX = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "overleaf_writeups", "experiments", "exp_L0.tex")
TSV = os.path.join(HERE, "l0_facts.tsv")

raw = open(TEX, encoding="utf-8").read().split("\n")
problems = []


def strip_comment(line):
    """Text of a line before its first unescaped %."""
    m = re.search(r"(?<!\\)%", line)
    return line[:m.start()] if m else line


def is_comment(line):
    return line.lstrip().startswith("%")


text = [strip_comment(l) for l in raw]

# 1. braces
depth = 0
for i, l in enumerate(text, 1):
    s = l.replace("\\{", "").replace("\\}", "")
    for ch in s:
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            problems.append("line %d: closing brace without opening" % i)
            depth = 0
if depth:
    problems.append("braces unbalanced at end of file: depth %d" % depth)

# 2. environments
stack = []
for i, l in enumerate(text, 1):
    for kind, env in re.findall(r"\\(begin|end)\{([^}]+)\}", l):
        if kind == "begin":
            stack.append((env, i))
        elif not stack or stack[-1][0] != env:
            problems.append("line %d: \\end{%s} does not match %s" % (i, env, stack[-1] if stack else "nothing"))
        else:
            stack.pop()
for env, i in stack:
    problems.append("line %d: \\begin{%s} never closed" % (i, env))

# 3. table rows; collect table line numbers
in_tab, header, tab_lines = False, None, set()
for i, l in enumerate(text, 1):
    if re.search(r"\\begin\{tabular\}", l):
        in_tab, header = True, None
        continue
    if re.search(r"\\end\{tabular\}", l):
        in_tab = False
        continue
    if not in_tab:
        continue
    tab_lines.add(i)
    body = l.strip()
    if not body or re.match(r"\\(toprule|midrule|bottomrule)\s*$", body):
        continue
    n = len(re.findall(r"(?<!\\)&", body))
    if not body.endswith("\\\\"):
        problems.append("line %d: table row does not end with \\\\" % i)
    if header is None:
        header = n
    elif n != header:
        problems.append("line %d: %d & in row, header has %d" % (i, n, header))

# 4. unescaped characters in text, and % that cuts a text line
for i, (l, r) in enumerate(zip(text, raw), 1):
    if i in tab_lines:
        continue
    s = re.sub(r"\$[^$]*\$", "", l)
    s = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?", "", s)
    for ch in "_&#":
        if re.search(r"(?<!\\)" + re.escape(ch), s):
            problems.append("line %d: unescaped %s in text" % (i, ch))
    if not is_comment(r) and l.strip() and len(l) < len(r) and not l.rstrip().endswith("\\\\"):
        problems.append("line %d: a %% cuts this text line" % i)

# 5. every \tcap has Fields and Reading before the next \tcap
caps = [i for i, l in enumerate(text) if "\\tcap{" in l] + [len(text)]
for a, b in zip(caps, caps[1:]):
    chunk = "\n".join(text[a:b])
    for need in ("\\textbf{Fields:}", "\\textbf{Reading:}"):
        if need not in chunk:
            problems.append("line %d: table %s has no %s" % (a + 1, re.search(r"\\tcap\{([^}]*)\}", text[a]).group(1), need))

# 6. decimal numbers against the TSV, and a source comment directly above
facts = open(TSV, encoding="utf-8").read()
norm_facts = facts.replace(",", "")
tsv_nums = [float(x) for x in re.findall(r"\d+\.\d+", norm_facts)]


def in_tsv(bare):
    """A number is in the TSV if it occurs there or if a TSV value rounds to it at its printed precision."""
    if bare in norm_facts:
        return True
    k = len(bare.split(".")[1])
    return any(abs(round(v, k) - float(bare)) < 1e-12 for v in tsv_nums)


rx = re.compile(r"(?<![\w.])[+-]?\d[\d{},]*\.\d+(?!\s*cm)")
unmatched = []
for i, (l, r) in enumerate(zip(text, raw), 1):
    if is_comment(r):
        continue
    nums = [n.replace("{,}", "").replace(",", "").lstrip("+") for n in rx.findall(l)]
    nums = [n for n in nums if not re.match(r"^20\d\d", n)]
    for n in nums:
        bare = n.lstrip("-")
        if not in_tsv(bare):
            unmatched.append("line %d: %s" % (i, n))
    if nums:
        j = i - 2
        while j >= 0 and not raw[j].strip():
            j -= 1
        if j < 0 or not raw[j].lstrip().startswith("% source:"):
            problems.append("line %d: number(s) %s without a source comment directly above" % (i, ",".join(nums[:3])))

for p in problems:
    print("PROBLEM", p)
for u in unmatched:
    print("NOT IN TSV", u)
print("%d problems, %d numbers not found in the TSV" % (len(problems), len(unmatched)))
sys.exit(1 if problems or unmatched else 0)
