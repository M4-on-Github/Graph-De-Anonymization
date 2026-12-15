"""Static checks of a logbook entry that cannot be compiled here (Python 3.6, stdlib).

Usage: python3 check_tex.py [path/to/exp_L1_2.tex]

Checks, after removing comments (an unescaped %) and escaped characters (\\{ \\} \\% \\& \\_ \\$ \\#):
  1. braces balance, and never go below zero;
  2. every \\begin{X} has its matching \\end{X}, in order;
  3. in every tabular, each row (ending in \\\\) has as many & as the column spec has columns minus one;
  4. no unescaped _ outside math, and no unescaped & outside tabular;
  5. $ signs pair up on every line.
Also checks that every number-bearing body line has a "% source:" comment within the
3 lines above it (a reminder, printed as a warning).
Prints each problem; exits 1 if a hard check fails.
"""
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else (
    "/home/mmyatmau/Graph-De-Anonymization/overleaf_writeups/experiments/exp_L1_2.tex")
raw = open(path).read().split("\n")
problems = []


def strip_comment(ln):
    out, i = [], 0
    while i < len(ln):
        if ln[i] == "\\" and i + 1 < len(ln):
            out.append(ln[i:i + 2])
            i += 2
            continue
        if ln[i] == "%":
            break
        out.append(ln[i])
        i += 1
    return "".join(out)


body = [strip_comment(ln) for ln in raw]
unesc = [re.sub(r"\\[\\{}%&$#_]", "", ln) for ln in body]

# 1. braces
depth = 0
for n, ln in enumerate(unesc, 1):
    for ch in ln:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth < 0:
            problems.append("line %d: brace depth below zero" % n)
            depth = 0
if depth:
    problems.append("braces unbalanced at end: depth %d" % depth)

# 2. environments
stack = []
for n, ln in enumerate(body, 1):
    for m in re.finditer(r"\\(begin|end)\{(\w+\*?)\}", ln):
        kind, name = m.groups()
        if kind == "begin":
            stack.append((name, n))
        elif not stack or stack[-1][0] != name:
            problems.append("line %d: \\end{%s} does not match %s" % (n, name, stack[-1:] or "nothing"))
        else:
            stack.pop()
if stack:
    problems.append("unclosed environments: %s" % stack)

# 3. tabular columns
in_tab, ncols = False, 0
for n, ln in enumerate(unesc, 1):
    m = re.search(r"\\begin\{tabular\}\{(.*)\}", ln)
    if m:
        spec = re.sub(r"@\{[^}]*\}", "", m.group(1))
        spec = re.sub(r"p\{[^}]*\}", "p", spec)
        ncols = len(re.findall(r"[lcrp]", spec))
        in_tab = True
        continue
    if "\\end{tabular}" in ln:
        in_tab = False
        continue
    if in_tab and ln.rstrip().endswith("\\\\"):
        k = ln.count("&")
        if k != ncols - 1:
            problems.append("line %d: %d & in a %d-column row" % (n, k, ncols))
    if not in_tab and "&" in ln:
        problems.append("line %d: unescaped & outside a tabular" % n)

# 4. underscores outside math; 5. dollar pairing
for n, ln in enumerate(unesc, 1):
    if ln.count("$") % 2:
        problems.append("line %d: odd number of $" % n)
    outside = re.sub(r"\$[^$]*\$", "", ln)
    outside = re.sub(r"\\(documentclass|subfile|begin|end|tcap)\{[^}]*\}", "", outside)
    if "_" in outside:
        problems.append("line %d: unescaped _ outside math" % n)

# source-comment reminder
for n, ln in enumerate(body, 1):
    if not re.search(r"\d", ln) or ln.strip().startswith("\\") and not re.search(r"\d\.\d|\d{2}", ln):
        continue
    if re.match(r"\s*\\(documentclass|begin|end|tcap|entry|item \\hd\{Author)", ln):
        continue
    if not any(raw[j].lstrip().startswith("% source:") for j in range(max(0, n - 4), n - 1)):
        print("warning: line %d has digits and no source comment in the 3 lines above" % n)

for p in problems:
    print("PROBLEM:", p)
print("checked %s: %d problems" % (path, len(problems)))
sys.exit(1 if problems else 0)
