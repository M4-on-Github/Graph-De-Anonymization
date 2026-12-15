#!/usr/bin/env python3
"""Extract every number of logbook entry L0.1 (the first cluster runs, 2026-10-08).

Written 2026-12-15, after the fact. Python 3.6, standard library only.
Reads job logs, manifests, the scheduler extract and the six run records of
2026-10-08; writes TSV and JSON files next to this script. Rerun it and diff the
outputs to check that nothing changed.

    python3 analysis/l0_1/extract_l0_1.py            # from the repo root
    python3 analysis/l0_1/extract_l0_1.py --make-sacct-subset <sacct.psv>

The scheduler extract (`sacct_l0_1.psv`) is the subset of a `sacct` dump for the
job ids of this entry. Its times are local (EDT, UTC-4 on 2026-10-08); this
script converts them to UTC.

Inputs (not in git): the job logs in LOGS and the outputs under
runs/report1_divergence/. Inputs in git: results/runs/<run_id>/record.json.
"""
import argparse
import collections
import datetime
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
LOGS = "/data/mmyatmau/Graph-De-Anonymization/logs"
SACCT = os.path.join(HERE, "sacct_l0_1.psv")

# Batch jobs of this entry, in submission order.
JOBS = [49915, 49917, 49920, 49921, 49922, 49985, 50101, 50138, 50139, 50140,
        50141, 50142, 50186, 50187, 50199, 50200]
# Jobs in the same id range that are not batch jobs of this entry: interactive
# shells, and four jobs of another project (their rows are not kept in sacct_l0_1.psv).
OTHER = [49911, 49912, 49913, 49914, 50128, 50129, 50130, 50131, 50154, 50155,
         50198]
COMMITS = ["26e58ba", "4b950cb", "cbc2ae7", "8965046", "0369ca4", "bd93891",
           "f779dfb", "9ba649a", "180b0dd", "67e18e1", "b8ff665", "e81419e",
           "dcedd7d"]
EDT = datetime.timedelta(hours=4)

SB_MANIFEST = os.path.join(LOGS, "report1_sb_20261008T044233Z.json")
SF_MANIFEST_49922 = os.path.join(LOGS, "report1_sf_20261008T044233Z.json")
SF_MANIFEST_50101 = os.path.join(LOGS, "report1_sf_20261008T051826Z.json")

SUITE = [  # (job, method, log glob)
    (50139, "adv_gd_full", "adv_gd_full_20261008T060850Z_50139_*.out"),
    (50140, "ablation_no_adv", "adv_gd_ablation_20261008T060850Z_50140_*.out"),
    (50141, "structural_fingerprint", "baseline_structural_20261008T060850Z_50141_*.out"),
    (50142, "isorank", "baseline_isorank_20261008T060850Z_50142_*.out"),
    (50186, "centrality_rank", "baseline_centrality_rank_20261008T070754Z_50186_*.out"),
    (50187, "composite_centrality", "ours_composite_centrality_20261008T070754Z_50187_*.out"),
]
SUITE_BETAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def utc(local):
    if not local or local in ("Unknown", "None"):
        return ""
    t = datetime.datetime.strptime(local, "%Y-%m-%dT%H:%M:%S") + EDT
    return t.strftime("%Y-%m-%d %H:%M:%S")


def task_of(path):
    return int(re.search(r"_(\d+)\.(out|err)$", path).group(1))


def write_tsv(name, header, rows):
    with open(os.path.join(HERE, name), "w") as fh:
        fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join("" if v is None else str(v) for v in r) + "\n")


def grep_lines(path, patterns):
    """First match (line number, match) of each named regex in a log file."""
    found = {}
    with open(path, errors="replace") as fh:
        for n, line in enumerate(fh, 1):
            for key, rx in patterns.items():
                if key in found and not key.startswith("all_"):
                    continue
                m = rx.search(line)
                if m:
                    if key.startswith("all_"):
                        found.setdefault(key, []).append((n, m))
                    else:
                        found[key] = (n, m)
    return found


HEADER = {
    "job": re.compile(r"^ Job\s+: (\d+) \(task (\d+)\)"),
    "node": re.compile(r"^ Node\s+: (\S+)"),
    "commit": re.compile(r"^ Commit\s+: (\S+)"),
    "manifest": re.compile(r"^ Manifest: (\S+)"),
}
ERRLINE = re.compile(r"^([A-Za-z_][\w.]*(Error|Exception)): (.*)$")
CANCEL = re.compile(r"slurmstepd: error: \*\*\* JOB (\d+) ON (\S+) CANCELLED AT (\S+) \*\*\*")


def last_error(path):
    """(line number, text) of the last exception line or cancel line."""
    out = None
    if not os.path.exists(path):
        return None
    with open(path, errors="replace") as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if ERRLINE.match(line) or CANCEL.search(line):
                out = (n, line.strip())
    return out


# ---------------------------------------------------------------- scheduler
def read_sacct():
    rows = []
    with open(SACCT) as fh:
        for line in fh:
            f = line.rstrip("\n").split("|")
            if len(f) < 8:
                continue
            rows.append(dict(zip(["jobid", "name", "state", "start", "end",
                                  "elapsed", "tres", "node"], f)))
    return rows


def jobs_table(sacct):
    by = collections.OrderedDict((j, []) for j in JOBS + OTHER)
    for r in sacct:
        if "." in r["jobid"]:
            continue
        base = int(re.match(r"(\d+)", r["jobid"]).group(1))
        if base in by:
            by[base].append(r)
    out = []
    for j, rs in by.items():
        states = collections.Counter(re.sub(r" by \d+", "", r["state"]) for r in rs)
        starts = [r["start"] for r in rs if r["start"] not in ("Unknown", "None", "")]
        ends = [r["end"] for r in rs if r["end"] not in ("Unknown", "None", "")]
        nodes = sorted(set(r["node"] for r in rs if r["node"] != "None assigned"))
        tasks = [r["jobid"] for r in rs]
        out.append([j, rs[0]["name"] if rs else "", len(tasks),
                    "; ".join("%s %d" % kv for kv in sorted(states.items())),
                    utc(min(starts)) if starts else "", utc(max(ends)) if ends else "",
                    ",".join(nodes), "in entry" if j in JOBS else "other"])
    write_tsv("jobs.tsv", ["job", "name", "array_rows", "states", "first_start_utc",
                           "last_end_utc", "nodes", "scope"], out)
    return by


def task_state(by, job):
    st = {}
    for r in by[job]:
        # "49922_[29%24]" is a task that was still pending when the array was
        # cancelled; sacct prints it with the throttle in brackets.
        m = re.match(r"\d+_\[?(\d+)(%\d+\])?$", r["jobid"])
        if m:
            st[int(m.group(1))] = (re.sub(r" by \d+", "", r["state"]), r["node"],
                                   utc(r["start"]), utc(r["end"]))
    return st


# ---------------------------------------------------------------- seed-based
SB_PAT = dict(HEADER)
SB_PAT["acc"] = re.compile(
    r"^task (\d+) accuracy ([\d.]+)% \((\d+)/(\d+)\)  record (\S+)")
SB_PAT["done"] = re.compile(r"^ Cell (\d+) done")
SB_ERR = re.compile(r"truth ([\d,]+)  train ([\d,]+)  theta ([\d.]+)")


def seed_based(by):
    man = json.load(open(SB_MANIFEST))
    st = task_state(by, 49921)
    rows, cells = [], []
    for c in man["cells"]:
        t = c["task_id"]
        out = os.path.join(LOGS, "gda_sb_49921_%d.out" % t)
        err = os.path.join(LOGS, "gda_sb_49921_%d.err" % t)
        g = grep_lines(out, SB_PAT)
        e = grep_lines(err, {"te": SB_ERR})
        n_acc, m = g["acc"]
        assert int(m.group(1)) == t
        acc, cor, ntest, rid = float(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)
        truth = int(e["te"][1].group(1).replace(",", ""))
        train = int(e["te"][1].group(2).replace(",", ""))
        # The printed accuracy is correct_heldout / n_test (report1_cell.py
        # _score); n_test = truth - train. Check both against the log.
        assert ntest == truth - train, (t, ntest, truth, train)
        assert abs(100.0 * cor / ntest - acc) < 1e-3, (t, acc, cor, ntest)
        state = st[t]
        err_last = last_error(err)
        row = [t, c["beta_nominal"], c["beta_generated"], c["pair_seed"],
               c["train_portion"], c["theta"], c["seed_draw"],
               g["commit"][1].group(1), g["node"][1].group(1), state[0],
               state[2], state[3], acc, cor, ntest, truth, train, rid,
               "yes" if "done" in g else "no",
               err_last[1] if err_last else "",
               "gda_sb_49921_%d.out:%d" % (t, n_acc)]
        rows.append(row)
        cells.append(dict(t=t, beta=c["beta_nominal"], seed=c["pair_seed"],
                          train=c["train_portion"], theta=c["theta"],
                          acc=acc, state=state[0], rid=rid))
    write_tsv("sb_cells.tsv",
              ["task", "beta_nominal", "beta_generated", "pair_seed",
               "train_portion", "theta", "seed_draw", "commit", "node",
               "slurm_state", "start_utc", "end_utc", "accuracy_pct",
               "correct_heldout", "n_test", "n_truth", "n_train", "record_id",
               "done_banner", "error_line_in_err", "source"], rows)
    # Table: mean over pair seeds for each (beta, train, theta) condition.
    conds = []
    for c in cells:
        k = (c["train"], c["theta"])
        if k not in conds:
            conds.append(k)
    trows = []
    for b in sorted(set(c["beta"] for c in cells)):
        for k in conds:
            sel = [c for c in cells if c["beta"] == b and (c["train"], c["theta"]) == k]
            accs = [c["acc"] for c in sel]
            nf = sum(1 for c in sel if c["state"] != "COMPLETED")
            trows.append([b, k[0], k[1], len(sel), nf,
                          "%.2f" % (sum(accs) / len(accs)), "%.2f" % min(accs),
                          "%.2f" % max(accs), "%.2f" % (max(accs) - min(accs)),
                          ",".join(str(c["t"]) for c in sel)])
    write_tsv("sb_table.tsv", ["beta_nominal", "train_portion", "theta", "n_cells",
                               "n_slurm_failed", "mean_acc_pct", "min_acc_pct",
                               "max_acc_pct", "range_pp", "tasks"], trows)
    return cells, man


# ---------------------------------------------------------------- seed-free
SF_ALONE = re.compile(
    r"^  (\S+) ranking alone: (\d+) correct of ([\d,]+) \(([\d.]+)%\)  record (\S+)")
SF_INT = re.compile(r"^  (\S+) top-(\d+) integrated: ([\d.]+|None)%  record (\S+)")


def seed_free(by):
    man49922 = json.load(open(SF_MANIFEST_49922))["cells"]
    st = task_state(by, 49922)
    rows = []
    for c in man49922:
        t = c["task_id"]
        out = os.path.join(LOGS, "gda_sf_49922_%d.out" % t)
        g = grep_lines(out, HEADER) if os.path.exists(out) else {}
        e = last_error(os.path.join(LOGS, "gda_sf_49922_%d.err" % t))
        s = st.get(t, ("", "", "", ""))
        rows.append([t, c["method"], c["beta_nominal"], s[0], s[1], s[2], s[3],
                     g["commit"][1].group(1) if "commit" in g else "",
                     "yes" if os.path.exists(out) else "no",
                     e[1] if e else "",
                     ("gda_sf_49922_%d.err:%d" % (t, e[0])) if e else ""])
    write_tsv("sf49922_tasks.tsv", ["task", "method", "beta_nominal", "slurm_state",
                                    "node", "start_utc", "end_utc", "commit",
                                    "log_exists", "error_or_cancel_line", "source"], rows)

    man = json.load(open(SF_MANIFEST_50101))["cells"]
    st = task_state(by, 50101)
    rows = []
    for c in man:
        t = c["task_id"]
        out = os.path.join(LOGS, "gda_sf_50101_%d.out" % t)
        pat = dict(HEADER)
        pat["alone"] = SF_ALONE
        pat["all_int"] = SF_INT
        pat["done"] = SB_PAT["done"]
        g = grep_lines(out, pat)
        n_al, m = g["alone"]
        assert m.group(1) == c["method"], (t, m.group(1), c["method"])
        cnt, ntru, pct = int(m.group(2)), int(m.group(3).replace(",", "")), float(m.group(4))
        assert abs(100.0 * cnt / ntru - pct) < 1e-3, (t, cnt, ntru, pct)
        ints = {int(mm.group(2)): (n, mm.group(3), mm.group(4)) for n, mm in g.get("all_int", [])}
        s = st[t]
        row = [t, c["method"], c["beta_nominal"], c["beta_generated"], c["pair_seed"],
               c["theta"], g["commit"][1].group(1), g["node"][1].group(1), s[0],
               s[2], s[3], cnt, ntru, pct, m.group(5)]
        srcs = ["gda_sf_50101_%d.out:%d" % (t, n_al)]
        for k in c["top_ks"]:
            if k in ints:
                row += [ints[k][1], ints[k][2]]
                srcs.append("%d" % ints[k][0])
            else:
                row += ["not printed", ""]
        row += ["yes" if "done" in g else "no", ",".join(srcs)]
        rows.append(row)
    hdr = ["task", "method", "beta_nominal", "beta_generated", "pair_seed", "theta",
           "commit", "node", "slurm_state", "start_utc", "end_utc",
           "alone_correct", "alone_n_truth", "alone_pct", "alone_record"]
    for k in man[0]["top_ks"]:
        hdr += ["int_top%d_pct" % k, "int_top%d_record" % k]
    hdr += ["done_banner", "source_lines"]
    write_tsv("sf_cells.tsv", hdr, rows)
    return rows, hdr


# ---------------------------------------------------------------- Adv-GD suite
SU_PAT = dict(HEADER)
SU_PAT.update({
    "pair": re.compile(r"^pair (\S+)  beta=([\d.]+)"),
    "anch_adv": re.compile(r"^  anchors \(ours\)\s+(\d+)/(\d+)  precision ([\d.]+)"),
    "anch_bl": re.compile(r"^  anchors (\d+)/(\d+)  precision ([\d.]+)"),
    "deanon": re.compile(r"^  de-anonymized\s+([\d,]+)/([\d,]+) mapped  chi ([\d.]+)  gamma ([\d.]+)"),
    "record": re.compile(r"^  record (\S+)"),
    "restart": re.compile(r"^  restart 1/\d+  \(seed (\d+)\)"),
    "gpu": re.compile(r"Found GPU0 (.+?) which is of compute capability \(CC\) ([\d.]+)"),
    "secs": re.compile(r"^  (\d+)s total"),
    "all_cr": re.compile(r"^  \[(\w+)\] (pure|integrated) chi ([\d.]+)  gamma ([\d.]+)"),
})


def suite(by):
    rows, crrows = [], []
    for job, method, pattern in SUITE:
        st = task_state(by, job)
        files = sorted(glob.glob(os.path.join(LOGS, pattern)), key=task_of)
        assert len(files) == len(st), (job, len(files), len(st))
        n_align = 4 if job == 50139 else 1
        for f in files:
            t = task_of(f)
            g = grep_lines(f, SU_PAT)
            e = last_error(f)
            s = st[t]
            beta = SUITE_BETAS[t // n_align]
            align = t % n_align if job in (50139, 50140) else ""
            pair = g["pair"][1].group(1) if "pair" in g else ""
            an = g.get("anch_adv") or g.get("anch_bl")
            de = g.get("deanon")
            rows.append([job, t, method, beta, pair, align,
                         g["restart"][1].group(1) if "restart" in g else "",
                         g["node"][1].group(1), g["commit"][1].group(1), s[0], s[2], s[3],
                         ("%s %s" % (g["gpu"][1].group(1), g["gpu"][1].group(2))) if "gpu" in g else "",
                         an[1].group(1) if an else "", an[1].group(2) if an else "",
                         an[1].group(3) if an else "",
                         de[1].group(1) if de else "", de[1].group(2) if de else "",
                         de[1].group(3) if de else "", de[1].group(4) if de else "",
                         g["secs"][1].group(1) if "secs" in g else "",
                         g["record"][1].group(1) if "record" in g else "",
                         e[1] if e else "",
                         "%s:%s" % (os.path.basename(f),
                                    (de[0] if de else (e[0] if e else "")))])
            if job == 50186:
                for n, m in g.get("all_cr", []):
                    crrows.append([t, beta, m.group(1), m.group(2), m.group(3),
                                   m.group(4), "%s:%d" % (os.path.basename(f), n)])
    write_tsv("suite_cells.tsv",
              ["job", "task", "method", "beta_nominal", "pair", "align_seed_by_cell_order",
               "first_restart_seed_in_log", "node", "commit", "slurm_state", "start_utc",
               "end_utc", "gpu_warning", "anchors_correct", "anchors_found",
               "anchor_precision", "correct", "mapped", "chi", "gamma", "seconds",
               "record_id", "error_line", "source"], rows)
    write_tsv("centrality_rank_cells.tsv",
              ["task", "beta_nominal", "measure", "mode", "chi", "gamma", "source"], crrows)
    return rows, crrows


# ---------------------------------------------------------------- run records
def records():
    rows = []
    for d in sorted(glob.glob(os.path.join(REPO, "results", "runs", "20261008*"))):
        r = json.load(open(os.path.join(d, "record.json")))
        added = subprocess.check_output(
            ["git", "-C", REPO, "log", "--format=%h %ad", "--date=iso",
             "--diff-filter=A", "--", os.path.relpath(os.path.join(d, "record.json"), REPO)]
        ).decode().strip()
        met = r.get("metrics") or {}
        rows.append([r["run_id"], r["kind"], r["status"], r["status_exit"],
                     r["started_utc"], r["env"].get("platform"), r["env"].get("host"),
                     r["git"]["head"], r["note"],
                     met.get("anchors_correct", ""), met.get("anchors_found", ""),
                     met.get("chi", ""), added])
    write_tsv("records_20261008.tsv",
              ["run_id", "kind", "status", "status_exit", "started_utc", "platform",
               "host", "git_head", "note", "anchors_correct", "anchors_found", "chi",
               "git_commit_that_added_it"], rows)
    idx = os.path.join(REPO, "results", "runs", "index.jsonl")
    n_idx = sum(1 for line in open(idx) if '"run_id": "20261008' in line)
    return rows, n_idx


# ---------------------------------------------------------------- mapping files
def orphans(sb_cells, sf_rows, sf_hdr):
    sb_ids = set(c["rid"] for c in sb_cells)
    cols = [i for i, h in enumerate(sf_hdr) if h.startswith("int_") and h.endswith("_record")]
    sf_ids = set(r[i] for r in sf_rows for i in cols)
    files = sorted(glob.glob(os.path.join(REPO, "runs", "report1_divergence", "*",
                                          "out_mapping_*.txt")))
    rows = []
    for p in files:
        rid = re.search(r"out_mapping_(.+)\.txt$", p).group(1)
        src = "seed_based 49921" if rid in sb_ids else (
            "seed_free integrated 50101" if rid in sf_ids else "no log names it")
        rec = os.path.isdir(os.path.join(REPO, "results", "runs", rid))
        rows.append([os.path.relpath(p, REPO), rid, src, "yes" if rec else "no"])
    write_tsv("mapping_files.tsv", ["path", "run_id", "named_in_log_of", "record_dir_exists"], rows)
    return rows


def builds_and_pairs():
    """Container builds (49915, 49985) and pair generation (49917, 49920, 50138)."""
    pat = {
        "sif": re.compile(r"^ (?:Built|SIF)\s+: (\S+)"),
        "hash": re.compile(r"^ Hash\s+: (\S+)"),
        "all_pkg": re.compile(r"^(networkx|numpy|scipy|matplotlib|torch) (\S+)$"),
        "pip": re.compile(r"^\+ pip install (.*)$"),
    }
    rows = []
    for job in (49915, 49985):
        for ext in ("out", "err"):
            p = os.path.join(LOGS, "build_gda_%d.%s" % (job, ext))
            if not os.path.exists(p):
                continue
            g = grep_lines(p, pat)
            for k in ("sif", "hash", "pip"):
                if k in g:
                    rows.append([job, k, g[k][1].group(1), "build_gda_%d.%s:%d" % (job, ext, g[k][0])])
            for n, m in g.get("all_pkg", []):
                rows.append([job, "pkg " + m.group(1), m.group(2), "build_gda_%d.%s:%d" % (job, ext, n)])
    e = open(os.path.join(LOGS, "gda_generate_49917.err")).read().strip()
    rows.append([49917, "error", e, "gda_generate_49917.err:1"])
    write_tsv("builds.tsv", ["job", "field", "value", "source"], rows)

    prx = re.compile(r"^(runs/\S+?)(?:/labeled_dev)?\s+\|V\^a cap V\^u\|=([\d,]+)\s+E\^a=([\d,]+) "
                     r"E\^u=([\d,]+)\s+overlap ([\d.]+) vs predicted ([\d.]+)")
    rows = []
    for job, log in ((49920, "gda_generate_49920.out"), (50138, "adv_gd_gen_20261008T060850Z.out")):
        with open(os.path.join(LOGS, log)) as fh:
            for n, line in enumerate(fh, 1):
                m = prx.match(line)
                if m:
                    rows.append([job, m.group(1), m.group(2), m.group(3), m.group(4),
                                 m.group(5), m.group(6), "%s:%d" % (log, n)])
                elif line.startswith("  have runs/"):
                    rows.append([job, line.split()[1], "", "", "", "", "existing pair reused",
                                 "%s:%d" % (log, n)])
    write_tsv("pairs.tsv", ["job", "pair_dir", "matchable", "edges_a", "edges_u",
                            "overlap", "overlap_predicted", "source"], rows)


def tex_rows():
    """LaTeX table rows for the entry, built from the TSVs above (no new numbers)."""
    def tsv(name):
        lines = open(os.path.join(HERE, name)).read().splitlines()
        hdr = lines[0].split("\t")
        return [dict(zip(hdr, line.split("\t"))) for line in lines[1:]]
    out = []
    # Seed-based: mean over pair seeds; superscript = SLURM-failed cells in the mean.
    sb = tsv("sb_table.tsv")
    order = [("0.05", "0.5"), ("0.1", "0.5"), ("0.2", "0.5"), ("0.4", "0.5"),
             ("0.2", "0.1"), ("0.2", "0.3"), ("0.2", "0.7"), ("0.2", "0.9")]
    out.append("% Table seed-based (sb_table.tsv)")
    for b in ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5"]:
        cells = []
        for tr, th in order:
            r = [x for x in sb if x["beta_nominal"] == b and x["train_portion"] == tr
                 and x["theta"] == th][0]
            v = r["mean_acc_pct"]
            if r["n_slurm_failed"] != "0":
                v += "$^{%s}$" % r["n_slurm_failed"]
            cells.append(v)
        out.append("%s & %s \\\\" % (b, " & ".join(cells)))
    # Seed-free 50101.
    out.append("% Table seed-free (sf_cells.tsv)")
    names = {"pagerank": "PageRank", "eigen": "eigenvector", "degree": "degree",
             "k-core": "k-core", "k-truss": "k-truss"}
    for r in tsv("sf_cells.tsv"):
        out.append("%s & %s & %s / %s (%s) & %s & %s & %s & %s \\\\" % (
            names[r["method"]], r["beta_nominal"], r["alone_correct"],
            "{:,}".format(int(r["alone_n_truth"])).replace(",", "{,}"), r["alone_pct"],
            r["int_top25_pct"], r["int_top50_pct"], r["int_top100_pct"], r["int_top150_pct"]))
    # Suite: chi / gamma by method and beta.
    out.append("% Table suite (suite_cells.tsv)")
    su = tsv("suite_cells.tsv")
    for method in ["adv_gd_full", "ablation_no_adv", "structural_fingerprint", "isorank",
                   "composite_centrality"]:
        cells = []
        for b in ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5"]:
            rs = [r for r in su if r["method"] == method and r["beta_nominal"] == b]
            done = [r for r in rs if r["slurm_state"] == "COMPLETED"]
            if done:
                cells.append(" ".join("%s / %s" % (r["chi"], r["gamma"]) for r in done))
            else:
                cells.append("failed")
        out.append("%s & %s \\\\" % (method.replace("_", "\\_"), " & ".join(cells)))
    out.append("% Table centrality_rank (centrality_rank_cells.tsv)")
    cr = tsv("centrality_rank_cells.tsv")
    for meas in ["degree", "eigenvector", "k_core", "k_truss", "pagerank"]:
        for mode in ["pure", "integrated"]:
            cells = []
            for b in ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5"]:
                rs = [r for r in cr if r["measure"] == meas and r["mode"] == mode
                      and r["beta_nominal"] == b]
                cells.append("%s / %s" % (rs[0]["chi"], rs[0]["gamma"]) if rs else "failed")
            out.append("%s & %s & %s \\\\" % (meas.replace("_", "\\_"), mode, " & ".join(cells)))
    with open(os.path.join(HERE, "tex_rows.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")


def derived(sb_cells, by):
    """Numbers the entry states in its readings, computed from the TSVs above."""
    def tsv(name):
        lines = open(os.path.join(HERE, name)).read().splitlines()
        hdr = lines[0].split("\t")
        return [dict(zip(hdr, line.split("\t"))) for line in lines[1:]]
    d = collections.OrderedDict()
    pr = [r for r in tsv("pairs.tsv") if r["overlap"]]
    d["max_abs_overlap_minus_predicted"] = round(
        max(abs(float(r["overlap"]) - float(r["overlap_predicted"])) for r in pr), 4)
    # Spread over theta (train 0.2) of the pair-seed means, per beta.
    sb = tsv("sb_table.tsv")
    th = {}
    for r in sb:
        if r["train_portion"] == "0.2":
            th.setdefault(r["beta_nominal"], []).append(float(r["mean_acc_pct"]))
    d["theta_spread_pp_by_beta"] = dict((b, round(max(v) - min(v), 2)) for b, v in th.items())
    d["max_range_over_pair_seeds_pp"] = max(float(r["range_pp"]) for r in sb)
    # Seed-based: timing of the SLURM-failed tasks.
    st = task_state(by, 49921)
    ok_end = max(v[3] for v in st.values() if v[0] == "COMPLETED")
    bad = [v[3] for v in st.values() if v[0] != "COMPLETED"]
    d["sb_latest_completed_end_utc"] = ok_end
    d["sb_failed_end_utc_range"] = [min(bad), max(bad)]
    d["sb_any_completed_after_first_failure"] = any(
        v[0] == "COMPLETED" and v[3] >= min(bad) for v in st.values())
    # Seed-free ranges quoted in the readings.
    sf = tsv("sf_cells.tsv")
    ints = ["int_top25_pct", "int_top50_pct", "int_top100_pct", "int_top150_pct"]
    def rng(rows, cols):
        vals = [float(r[c]) for r in rows for c in cols]
        return [min(vals), max(vals)]
    d["sf_alone_pct_beta0_by_method"] = dict((r["method"], r["alone_pct"]) for r in sf
                                             if r["beta_nominal"] == "0.0")
    d["sf_alone_pct_max_beta_ge_0.1"] = max(float(r["alone_pct"]) for r in sf
                                            if r["beta_nominal"] != "0.0")
    for b in ["0.0", "0.1", "0.4", "0.5"]:
        d["sf_integrated_pct_range_beta_%s" % b] = rng(
            [r for r in sf if r["beta_nominal"] == b], ints)
    d["sf_integrated_top25_range_beta_0.1"] = rng(
        [r for r in sf if r["beta_nominal"] == "0.1"], ["int_top25_pct"])
    d["sf_integrated_pct_max_beta_ge_0.4"] = rng(
        [r for r in sf if r["beta_nominal"] in ("0.4", "0.5")], ints)[1]
    # Suite against entry L1, Table L1.2 (three decimals).
    l1 = open(os.path.join(REPO, "overleaf_writeups", "experiments", "exp_L1.tex")).read().splitlines()
    su = tsv("suite_cells.tsv")
    cmp_rows = []
    for method in ["composite_centrality", "structural_fingerprint", "isorank"]:
        key = method.replace("_", "\\_") + " &"
        n, line = [(i + 1, x) for i, x in enumerate(l1) if x.startswith(key)][0]
        l1v = [float(x.strip().rstrip("\\").strip()) for x in line.split("&")[1:]]
        ours = [float([r for r in su if r["method"] == method and r["beta_nominal"] == b][0]["chi"])
                for b in ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5"]]
        diff = max(abs(a - b) for a, b in zip(l1v, ours))
        cmp_rows.append([method, "exp_L1.tex:%d" % n, " ".join(map(str, l1v)),
                         " ".join(map(str, ours)), round(diff, 4)])
    write_tsv("compare_L1.tsv", ["method", "L1_line", "L1_chi", "this_entry_chi",
                                 "max_abs_diff"], cmp_rows)
    d["max_abs_diff_vs_L1_table_L1.2"] = dict((r[0], r[4]) for r in cmp_rows)
    cr = tsv("centrality_rank_cells.tsv")
    d["cr_pure_chi_max_excluding_eig_pr_beta0"] = max(
        float(r["chi"]) for r in cr if r["mode"] == "pure"
        and not (r["beta_nominal"] == "0.0" and r["measure"] in ("eigenvector", "pagerank")))
    d["cr_integrated_chi_max_beta_ge_0.1"] = max(
        float(r["chi"]) for r in cr if r["mode"] == "integrated" and r["beta_nominal"] != "0.0")
    return d


def commits():
    rows = []
    for c in COMMITS:
        s = subprocess.check_output(
            ["git", "-C", REPO, "show", "-s", "--format=%h%x09%ad%x09%s",
             "--date=iso-strict", c]).decode().strip()
        h, d, subj = s.split("\t")
        t = datetime.datetime.strptime(d[:19], "%Y-%m-%dT%H:%M:%S")
        off = d[19:]
        sign = 1 if off.startswith("-") else -1
        hh, mm = int(off[1:3]), int(off[4:6])
        u = t + sign * datetime.timedelta(hours=hh, minutes=mm)
        rows.append([h, d, u.strftime("%Y-%m-%d %H:%M:%S"), subj])
    write_tsv("commits.tsv", ["commit", "author_date_local", "author_date_utc", "subject"], rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-sacct-subset", metavar="SACCT_PSV")
    a = ap.parse_args()
    if a.make_sacct_subset:
        keep = set(str(j) for j in JOBS + OTHER)
        with open(a.make_sacct_subset) as src, open(SACCT, "w") as dst:
            for line in src:
                if re.match(r"(\d+)", line) and re.match(r"(\d+)", line).group(1) in keep:
                    dst.write(line)
        print("wrote", SACCT)
        return 0
    sacct = read_sacct()
    by = jobs_table(sacct)
    sb_cells, _ = seed_based(by)
    sf_rows, sf_hdr = seed_free(by)
    su_rows, cr_rows = suite(by)
    rec_rows, n_idx = records()
    maps = orphans(sb_cells, sf_rows, sf_hdr)
    com = commits()
    builds_and_pairs()
    tex_rows()
    summary = collections.OrderedDict()
    summary["sb_cells"] = len(sb_cells)
    summary["sb_slurm_failed"] = sum(1 for c in sb_cells if c["state"] != "COMPLETED")
    summary["sb_failed_tasks"] = [c["t"] for c in sb_cells if c["state"] != "COMPLETED"]
    summary["sf_cells"] = len(sf_rows)
    summary["suite_tasks"] = len(su_rows)
    summary["suite_completed"] = sum(1 for r in su_rows if r[9] == "COMPLETED")
    summary["centrality_rank_lines"] = len(cr_rows)
    summary["records_20261008_dirs"] = len(rec_rows)
    summary["records_20261008_index_lines"] = n_idx
    summary["mapping_files"] = len(maps)
    summary["mapping_files_by_source"] = dict(collections.Counter(r[2] for r in maps))
    summary["mapping_files_with_record_dir"] = sum(1 for r in maps if r[3] == "yes")
    summary["sb_commits"] = dict(collections.Counter(
        line.split("\t")[7] for line in open(os.path.join(HERE, "sb_cells.tsv")).read().splitlines()[1:]))
    summary["sf_commits"] = dict(collections.Counter(r[6] for r in sf_rows))
    summary.update(derived(sb_cells, by))
    with open(os.path.join(HERE, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=False)
        fh.write("\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
