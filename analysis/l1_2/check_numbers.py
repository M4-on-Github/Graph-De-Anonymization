"""List numbers in the body of exp_L1_2.tex (comments removed) that do not occur in l1_2_numbers.tsv.

Python 3.6, stdlib. A number matches if it equals a TSV value, a shortening of one (prefix of a
hash, rounding of a float to the shown digits), or a part of a TSV value (a time, a date, a pid).
The unmatched list is for reading by hand: structural numbers (table ids, years, step counts)
are expected there.
"""
import re
import sys

tex = sys.argv[1] if len(sys.argv) > 1 else (
    "/home/mmyatmau/Graph-De-Anonymization/overleaf_writeups/experiments/exp_L1_2.tex")
tsv = __file__.replace("check_numbers.py", "l1_2_numbers.tsv")
lines = [ln.split("\t") for ln in open(tsv).read().splitlines()[1:]]
values = [c[1] for c in lines]
blob = " ".join(c[0] + " " + c[1] for c in lines)  # keys hold job ids and pair names
floats = []
for v in values:
    try:
        floats.append(float(v))
    except ValueError:
        pass


def known(tok):
    t = tok.replace("{,}", "").replace(",", "")
    if t in blob:
        return True
    try:
        x = float(t)
    except ValueError:
        return False
    d = len(t.split(".")[1]) if "." in t else 0
    return any(abs(round(f, d) - x) < 1e-12 for f in floats)


out = []
for n, ln in enumerate(open(tex).read().split("\n"), 1):
    body = re.sub(r"(?<!\\)%.*", "", ln).replace("{,}", ",")
    body = re.sub(r"\\[a-zA-Z]+|[{}]", " ", body)
    for tok in re.findall(r"\d[\d{},]*(?:\.\d+)?(?:e-?\d+)?|[0-9a-f]{8}", body):
        tok = tok.rstrip(",")
        if not known(tok):
            out.append((n, tok))
for n, tok in out:
    print("line %d: %s" % (n, tok))
print("%d numbers not found in the TSV" % len(out))
