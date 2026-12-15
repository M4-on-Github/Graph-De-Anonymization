"""Logbook audit of 2026-12-15, part 1: which SLURM jobs of this project does the logbook name?

Input : sacct_project.psv (this folder): the project's rows of
        `sacct -u <user> -S 2026-09-01 -X -n -P -o JobID,JobName,State,Start,End,Elapsed,AllocTRES,NodeList`,
        read on 2026-12-15, with a header line. Times are local (UTC-4 until 2026-11-01, then UTC-5).
        The logbook .tex files (path below).
Output: jobs_table.tsv (job, name, first start, tasks, states, LOGGED or NOT_NAMED) and a summary on stdout.
A job counts as named if its 5-digit id, or a range that holds it, is in the logbook text. Read-only. Python 3.6.
"""
import re, glob, collections, os
HERE = os.path.dirname(os.path.abspath(__file__))
LB = os.path.join(os.path.dirname(os.path.dirname(HERE)), "overleaf_writeups")
text = "\n".join(open(f).read() for pat in ("*.tex", "methods/*.tex", "experiments/*.tex")
                 for f in glob.glob(os.path.join(LB, pat)))
named = set(int(x) for x in re.findall(r"(?<![\d.,{])(\d{5})(?!\d)", text))
for a, b in re.findall(r"(?<!\d)(\d{5})\s*(?:--|-|to)\s*(\d{5})(?!\d)", text):
    if 0 < int(b) - int(a) < 400:
        named.update(range(int(a), int(b) + 1))
jobs = collections.OrderedDict()
for line in open(os.path.join(HERE, "sacct_project.psv")).read().split("\n")[1:]:
    p = line.split("|")
    if len(p) < 8:
        continue
    base = int(re.match(r"\d+", p[0]).group(0))
    j = jobs.setdefault(base, dict(name=p[1], start=p[3], states=collections.Counter(), n=0))
    j["states"][p[2].split()[0]] += 1
    j["n"] += 1
    j["start"] = min(j["start"], p[3])
with open(os.path.join(HERE, "jobs_table.tsv"), "w") as out:
    out.write("job\tname\tfirst_start_local\ttasks\tstates\tin_logbook\n")
    for b, j in jobs.items():
        out.write("%d\t%s\t%s\t%d\t%s\t%s\n" % (b, j["name"], j["start"], j["n"],
                  ", ".join("%s %d" % kv for kv in sorted(j["states"].items())), "LOGGED" if b in named else "NOT_NAMED"))
print("project jobs: %d, named in the logbook: %d, not named: %d" % (
    len(jobs), sum(b in named for b in jobs), sum(b not in named for b in jobs)))
for b, j in jobs.items():
    if b not in named:
        print("  not named:", b, j["name"], j["start"], dict(j["states"]))
