"""Logbook audit of 2026-12-15, part 2: map run records to SLURM jobs through the run ids printed in the job logs.

Input : the job logs in LOGS (file names end in <jobid>[_<task>].out|.err|.log), results/runs/index.jsonl,
        jobs_table.tsv (output of jobs_vs_logbook.py).
Output: job_records.tsv (job, name, in_logbook, log files, pairs, records in the index by kind,
        run ids printed in the logs that are not in the index) and a summary on stdout.
        A run id printed in the logs of two jobs is counted for both. Read-only. Python 3.6.
"""
import re, json, os, collections
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
LOGS = "/data/mmyatmau/Graph-De-Anonymization/logs"
idx = {}
for l in open(os.path.join(REPO, "results", "runs", "index.jsonl")):
    r = json.loads(l)
    idx[r["run_id"]] = r
tab = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "jobs_table.tsv"))][1:]
name = {t[0]: t[1] for t in tab}
logged = {t[0]: t[5] for t in tab}
RID = re.compile(r"\d{8}T\d{4}Z_[A-Za-z0-9.\-]+(?:_[A-Za-z0-9.\-]+)*?_[0-9a-f]{8}")
per = collections.defaultdict(lambda: dict(kinds=collections.Counter(), pairs=set(), orph=set(), rids=set(), files=0))
seen = set()
for f in sorted(os.listdir(LOGS)):
    m = re.search(r"(?<!\d)(\d{5})(?:[_.-]\d+)?\.(?:out|err|log)$", f)
    if not m or not os.path.isfile(os.path.join(LOGS, f)):
        continue
    d = per[m.group(1)]
    d["files"] += 1
    for rid in set(RID.findall(open(os.path.join(LOGS, f), errors="replace").read())):
        if rid in idx:
            if rid not in d["rids"]:
                d["rids"].add(rid)
                d["kinds"][idx[rid]["kind"]] += 1
                d["pairs"].add(idx[rid]["pair"])
            seen.add(rid)
        else:
            d["orph"].add(rid)
with open(os.path.join(HERE, "job_records.tsv"), "w") as out:
    out.write("job\tname\tin_logbook\tlog_files\trecords\tpairs\trecords_by_kind\tprinted_ids_not_in_index\n")
    for j in sorted(per):
        d = per[j]
        out.write("%s\t%s\t%s\t%d\t%d\t%s\t%s\t%d\n" % (j, name.get(j, "?"), logged.get(j, "?"), d["files"],
                  sum(d["kinds"].values()), " ".join(sorted(d["pairs"])),
                  "; ".join("%s %d" % kv for kv in sorted(d["kinds"].items())), len(d["orph"])))
print("jobs with logs: %d; index records found in a log: %d of %d" % (len(per), len(seen), len(idx)))
