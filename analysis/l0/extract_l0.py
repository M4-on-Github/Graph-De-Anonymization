#!/usr/bin/env python3
"""Extract every number of logbook entry L0 from the files that still exist.

L0 is the set of Adv-GD development studies run before the run-record policy
(code commit 4b950cb, 2026-10-07). Their raw outputs were not kept. The numbers
exist only as prose in src/adv_gd/adv_gd_protocol.md and in two backfilled
records. This script reads them from those files, from two related documents,
from the records of later entries and from the logbook, and writes one row per
number to l0_facts.tsv next to this file.

Python 3.6, standard library only. Reads small text and JSON files and runs
read-only git commands. Run from anywhere:  python3 analysis/l0/extract_l0.py
"""
import calendar
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BOOK = os.path.join(REPO, "overleaf_writeups")
PROT = "src/adv_gd/adv_gd_protocol.md"
PERT = "src/beta_noise_generator/perturbation_protocol.md"
POL = "docs/experiment_logging_policy.md"
RUNS = os.path.join(REPO, "results", "runs")
BF10 = "backfill_cit-HepTh_b10_s0_3edcf4b5"
BF05 = "backfill_cit-HepTh_b05_s0_db3e0a51"
FIRST, SWEEP, FACT = "4b950cb1", "cbc2ae7e", "7ee83149"

rows = []  # (id, value, source, line, note)


def put(fid, value, source, line, note=""):
    rows.append((fid, str(value), source, str(line), note))


def git(*args):
    return subprocess.check_output(("git", "-C", REPO) + args).decode("utf-8")


def read_lines(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        return f.read().split("\n")


def find(lines, pattern, nth=0, start=0):
    """Return (1-based line, match) of the nth line at or after `start` matching pattern."""
    rx = re.compile(pattern)
    hits = [(i + 1, rx.search(l)) for i, l in enumerate(lines) if i + 1 >= start and rx.search(l)]
    if len(hits) <= nth:
        sys.exit("pattern not found: %r" % pattern)
    return hits[nth]


def num(s):
    return float(s.replace(",", ""))


# ---------------------------------------------------------------- protocol, current tree
P = read_lines(PROT)
src = PROT

# GAE epochs: ceiling table, losses, unsupervised seed-0 runs
for ep in ("200", "600"):
    ln, m = find(P, r"^\| %s \| ([\d.]+) \| (\d+)/(\d+) \| ([\d.]+) \| ([\d.]+) \|$" % ep)
    put("gae.%s.auc" % ep, m.group(1), src, ln, "reconstruction AUC")
    put("gae.%s.ceiling" % ep, "%s/%s" % (m.group(2), m.group(3)), src, ln, "ceiling anchors correct/found")
    put("gae.%s.ceiling_prec" % ep, m.group(4), src, ln, "ceiling precision")
    put("gae.%s.rank1" % ep, m.group(5), src, ln, "supervised rank-1 over all matchable nodes")
ln, m = find(P, r"over all ([\d,]+) matchable nodes")
put("gae.matchable", m.group(1), src, ln, "denominator of rank-1")
ln, m = find(P, r"converged to the same loss \(([\d.]+) vs")
put("gae.200.loss_g1", m.group(1), src, ln, "GAE loss at 200 epochs, other graph still falling")
ln, m = find(P, r"agree to four decimals \(([\d.]+) / ([\d.]+)\)")
put("gae.600.loss", "%s/%s" % (m.group(1), m.group(2)), src, ln, "GAE losses of the two graphs at 600 epochs")
ln, m = find(P, r"read (\d+)/(\d+) at 200 epochs")
put("gae.200.unsup_s0", "%s/%s" % (m.group(1), m.group(2)), src, ln, "unsupervised anchors, seed 0, 200 epochs")
ln, m = find(P, r"^(\d+)/(\d+) at 600, which looked like")
put("gae.600.unsup_s0", "%s/%s" % (m.group(1), m.group(2)), src, ln, "unsupervised anchors, seed 0, 600 epochs")
ln2, m2 = find(P, r"^(\d+)% of what was attainable")
put("gae.200.unsup_share", m2.group(1) + "%", src, ln2, "342/472 against the 394/478 ceiling")

# seed table at b10_s0, 600 epochs
for s in range(4):
    ln, m = find(P, r"^\| %d \| (\d+)/(\d+) \| ([\d.]+) \| ([\d.]+) \|$" % s)
    put("seed.%d.anchors" % s, "%s/%s" % (m.group(1), m.group(2)), src, ln, "anchors correct/found")
    put("seed.%d.prec" % s, m.group(3), src, ln, "anchor precision")
    put("seed.%d.cos" % s, m.group(4), src, ln, "mean match cosine")
ln, m = find(P, r"runs at seed 0 agree on sum\|W\| to all printed digits")
put("phase2.sumW", "equal to all printed digits", src, ln, "two Phase-2 runs at seed 0, same cached embedding")

# normalization grid and the centering budget test
for mode in ("none", "renorm", "center_renorm"):
    ln, m = find(P, r"^\| `%s` .*\| (?:\*\*)?(\d)/4(?:\*\*)? \| ([\d.]+) \| ([\d.]+) \|$" % mode)
    put("grid.%s.good" % mode, m.group(1) + "/4", src, ln, "seeds reaching a good alignment")
    put("grid.%s.best" % mode, m.group(2), src, ln, "best precision")
    put("grid.%s.pick" % mode, m.group(3), src, ln, "precision of the mean-cosine pick")
ln, m = find(P, r"Across twelve runs \(three preprocessing modes by")
put("grid.runs", 12, src, ln, "three modes by four seeds")
ln, m = find(P, r"tripling the adversarial budget drove it to")
ln2, m2 = find(P, r"^\s*(\d+)/(\d+) rather than fixing it")
put("grid.center_3x", "%s/%s" % (m2.group(1), m2.group(2)), src, ln2, "center_renorm, three times the adversarial budget")
ln, m = find(P, r"That claim came from three runs at seed 0 only")
put("grid.early_runs", 3, src, ln, "earlier seed-0-only comparison, numbers not given")

# restart cosines at b05_s0
ln, m = find(P, r"the four restarts read ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)")
put("b05.restart_cos", ",".join(m.groups()), src, ln, "mean cosine of restarts 0-3")
ln, m = find(P, r"seed 1 selected at (\d+) anchors")
put("b05.selected_found", m.group(1), src, ln, "anchors found by the selected restart")
ln, m = find(P, r"different parent perturbation, (\d+)% edge overlap instead")
ln2, m2 = find(P, r"^of (\d+)% -- the four restarts")
put("b05.overlap_pct", m.group(1) + "%", src, ln, "edge overlap of b05_s0 as written")
put("b10.overlap_pct", m2.group(1) + "%", src, ln2, "edge overlap of b10_s0 as written")
ln, m = find(P, r"selected seed 1 at mean cosine$")
ln2, m2 = find(P, r"^([\d.]+) from restarts of ([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)\.")
put("b05.selected_cos", m2.group(1), src, ln2, "mean cosine of the selected restart")

# comparison with the paper, nominal b10_s0
ln, m = find(P, r"^\| Anchors correct/found \(Table 2\) \| (\d+)/(\d+) \| (\d+)/(\d+) \|$")
put("cmp.ours.anchors", "%s/%s" % m.group(1, 2), src, ln, "ours")
put("cmp.paper.anchors", "%s/%s" % m.group(3, 4), src, ln, "paper Table 2, beta 0.1")
ln, m = find(P, r"^\| Anchor precision \| ([\d.]+) \| ([\d.]+) \|$")
put("cmp.ours.prec", m.group(1), src, ln, "ours")
put("cmp.paper.prec", m.group(2), src, ln, "paper")
ln, m = find(P, r"^\| chi -- correct over ([\d,]+) matchable \| \*\*([\d.]+)\*\* \| ~([\d.]+) \|$")
put("cmp.matchable", m.group(1), src, ln, "denominator of chi")
put("cmp.ours.chi", m.group(2), src, ln, "ours")
put("cmp.paper.chi", "~" + m.group(3), src, ln, "paper, read off Fig. 3(b)")
ln, m = find(P, r"^\| gamma -- correct over ([\d,]+) mapped \| ([\d.]+) \|")
put("cmp.mapped", m.group(1), src, ln, "mapped")
put("cmp.ours.gamma", m.group(2), src, ln, "ours")
ln, m = find(P, r"grows the mapping conservatively to ([\d,]+) over (\w+) sweeps")
put("cmp.stage0", m.group(1), src, ln, "mapped after the restricted stage, %s sweeps" % m.group(2))
ln, m = find(P, r"lifting it adds ([\d,]+) more over (\w+)\.")
put("cmp.stage1", m.group(1), src, ln, "added after lifting the restriction, %s sweeps" % m.group(2))
ln, m = find(P, r"figures and sum to ([\d,]+), not the recorded ([\d,]+) mapped")
put("cmp.stage_sum", m.group(1), src, ln, "sum of the two stage counts as written")
s = num(rows[[r[0] for r in rows].index("cmp.stage0")][1]) + num(rows[[r[0] for r in rows].index("cmp.stage1")][1])
put("cmp.stage_sum_check", "%d" % s, "computed", "", "8,301 + 17,452 recomputed by this script")

# perfect anchors into Phase 3
ln, m = find(P, r"With (\d+) \*perfect\* anchors handed to Phase 3")
put("perfect.n", m.group(1), src, ln, "true images of the top-degree nodes")
for key, pat in (("all.0.5", r"^\| all \(literal\) \| 0\.5 \|"), ("all.1.0", r"^\| all \(literal\) \| 1\.0 \|"),
                 ("nonzero.0.5", r"^\| nonzero \| 0\.5 \|")):
    ln, m = find(P, pat + r" ([\d,]+) \| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \|$")
    for j, name in enumerate(("mapped", "correct", "chi", "gamma")):
        put("perfect.%s.%s" % (key, name), m.group(j + 1), src, ln, "sigma support, theta = %s" % key)
ln, m = find(P, r"^buy ([\d.]+)\. So propagation")
put("perfect.gain", m.group(1), src, ln, "chi gain of perfect anchors over the pipeline, as written")

# divergence-reading test at beta' 0.0513
ln, m = find(P, r"beta' = 1 - sqrt\(0\.9\) = ([\d.]+)")
put("bp.beta", m.group(1), src, ln, "beta' of the pair")
for key, pat in (("b10", r"^\| `cit-HepTh_b10_s0`, beta = 0\.1 independent \|"),
                 ("b05", r"^\| `cit-HepTh_b05_s0`, beta' = 0\.0513 \|")):
    ln, m = find(P, pat + r" ([\d.]+) \| (\d+)/(\d+) \| ([\d.]+) \| (?:\*\*)?([\d.]+)(?:\*\*)? \| ([\d.]+) \|$")
    put("bp.%s.overlap" % key, m.group(1), src, ln, "edge overlap")
    put("bp.%s.anchors" % key, "%s/%s" % m.group(2, 3), src, ln, "anchors correct/found")
    put("bp.%s.prec" % key, m.group(4), src, ln, "anchor precision")
    put("bp.%s.chi" % key, m.group(5), src, ln, "chi")
    put("bp.%s.gamma" % key, m.group(6), src, ln, "gamma")
ln, m = find(P, r"finished ([\d,]+) seconds later \(record")
put("bp.b05.seconds", m.group(1), src, ln, "wall time of the b05_s0 run as written now")
ln, m = find(P, r"One end-to-end cell with four restarts took ([\d,]+) s on the RTX 5070")
put("cost.cell_s", m.group(1), src, ln, "one four-restart cell on the RTX 5070")
ln, m = find(P, r"far longer than the ~([\d.]+) h a full")
put("cost.run_h", m.group(1), src, ln, "a full four-restart run on an RTX 5070")

# self-tests and determinism checks
ln, m = find(P, r"rejected all$")
ln2, m2 = find(P, r"^([\d,]+) unmapped nodes\.")
put("phipsi.rejected", m2.group(1), src, ln2, "unmapped nodes rejected by the buggy run")
ln, m = find(P, r"fails on the old code \((\d+)/(\d+), anchors only\)")
put("phipsi.old", "%s/%s" % m.group(1, 2), src, ln, "self-test on the old code")
ln, m = find(P, r"passes on the fixed code \((\d+)/(\d+)\)")
put("phipsi.new", "%s/%s" % m.group(1, 2), src, ln, "self-test on the fixed code")
ln, m = find(P, r"the full ([\d,]+)-pair mapping has the same SHA-256")
put("hash.pairs", m.group(1), src, ln, "mapping size of the hash-seed check")
ln, m = find(P, r"PYTHONHASHSEED (\d+), (\d+) and (\d+), with chi identical to (\w+) decimals")
put("hash.seeds", ",".join(m.group(1, 2, 3)), src, ln, "PYTHONHASHSEED values; chi equal to %s decimals" % m.group(4))
ln, m = find(P, r"only (\w+) of them have records at all, both backfilled")
put("records.pre_policy", m.group(1), src, ln, "pre-policy figures with a record")

# self-test settings, code at the first commit
code = git("show", FIRST + ":src/adv_gd/propagation.py").split("\n")
ln, m = find(code, r"nx\.gnm_random_graph\((\d+), (\d+), seed=(\d+)\)")
put("phipsi.graph", "gnm(%s, %s, seed %s)" % m.groups(), FIRST + ":src/adv_gd/propagation.py", ln, "self-test graph")
ln, m = find(code, r"anchors = \[\(f\"a\{n\}\", f\"u\{n\}\"\) for n in nodes\[:(\d+)\]\]")
put("phipsi.anchors", m.group(1), FIRST + ":src/adv_gd/propagation.py", ln, "self-test anchors")
ln0, _ = find(code, r"^def self_test")
ln, m = find(code, r"mapping = propagate\(Ga, Gu, anchors, candidates, theta=([\d.]+)", start=ln0)
put("phipsi.theta", m.group(1), FIRST + ":src/adv_gd/propagation.py", ln, "self-test theta")

# ---------------------------------------------------------------- protocol history
for c in (FIRST, SWEEP, FACT):
    put("git.%s.date" % c, git("log", "-1", "--format=%ad", "--date=iso", c).strip(), "git log", "", git("log", "-1", "--format=%s", c).strip())
put("git.%s.msg_runs" % FIRST,
    re.search(r"Of roughly ([\w-]+) scored runs\s+over (\w+) days, (\w+) survive", git("log", "-1", "--format=%B", FIRST).replace("\n", " ")).group(0),
    "git log " + FIRST, "", "commit message")
gen = git("log", "--diff-filter=A", "--format=%h %ad", "--date=iso", "--", "src/beta_noise_generator/perturbation.py").strip().split("\n")[-1]
put("git.generator_added", gen, "git log", "", "first commit of the pair generator")
V1 = git("show", FIRST + ":" + PROT).split("\n")
V2 = git("show", SWEEP + ":" + PROT).split("\n")
V3 = git("show", FACT + ":" + PROT).split("\n")
ln, m = find(V1, r"^\| Anchors correct/found \(Table 2\) \| (\d+/\d+) \|")
put("v1.cmp.ours.anchors", m.group(1), FIRST + ":" + PROT, ln, "first version")
ln, m = find(V1, r"^\| Anchor precision \| ([\d.]+) \|")
put("v1.cmp.ours.prec", m.group(1), FIRST + ":" + PROT, ln, "first version")
ln, m = find(V1, r"finished ([\d,]+) seconds later")
put("v1.bp.b05.seconds", m.group(1), FIRST + ":" + PROT, ln, "first version")
ln, m = find(V2, r"One end-to-end cell with four restarts took ([\d,]+) s\.")
put("v2.cost.cell_s", m.group(1), SWEEP + ":" + PROT, ln, "sweep section as added")
ln, m = find(V2, r"far worse than the ~([\d.]+) h a full")
put("v2.cost.run_h", m.group(1), SWEEP + ":" + PROT, ln, "sweep section as added")
ln, m = find(V1, r"^\| GAE weight init \| .* \| (bit-reproducible at a fixed seed) \|$")
put("v1.gae_repro", m.group(1), FIRST + ":" + PROT, ln, "first version; corrected 2026-10-22")
ln, m = find(V3, r"^\| Anchors correct/found \(Table 2\) \| (\d+/\d+) \|")
put("v3.cmp.ours.anchors", m.group(1), FACT + ":" + PROT, ln, "after the fact-check")
# every study key string is already in the first version
for key in ("394/478", "823/848", "342/472", "7/282", "832/857", "0.190", "0/246", "0.9162", "0.8296, 0.9557",
            "8,301", "17,452", "846/859", "50/800", "800/800", "12345"):
    hit = [i + 1 for i, l in enumerate(V1) if key in l]
    put("v1.has[%s]" % key, "yes" if hit else "no", FIRST + ":" + PROT, hit[0] if hit else "", "present in the first version")


# ---------------------------------------------------------------- backfill records
def rec_line(run_id, key):
    lines = open(os.path.join(RUNS, run_id, "record.json"), encoding="utf-8").read().split("\n")
    for i, l in enumerate(lines):
        if l.strip().startswith('"%s"' % key):
            return i + 1
    return ""


BF = {}
for tag, rid in (("b10", BF10), ("b05", BF05)):
    r = json.load(open(os.path.join(RUNS, rid, "record.json"), encoding="utf-8"))
    BF[tag] = r
    f = "results/runs/%s/record.json" % rid
    for k in ("backfilled", "status", "status_exit", "beta", "seed", "gae_epochs", "theta", "eccen_support",
              "n_restarts", "selection", "selected_seed", "seconds", "matchable_nodes", "pair_dir", "started_utc", "git", "env", "argv"):
        put("rec.%s.%s" % (tag, k), r.get(k), f, rec_line(rid, k))
    put("rec.%s.normalize" % tag, r["config"]["normalize"], f, rec_line(rid, "normalize"))
    put("rec.%s.note" % tag, r["note"], f, rec_line(rid, "note"))
    put("rec.%s.record_incomplete" % tag, ",".join(r["record_incomplete"]), f, rec_line(rid, "record_incomplete"))
    put("rec.%s.outputs" % tag, len(r["outputs"]), f, rec_line(rid, "outputs"), "number of output files recorded")
    for k, v in sorted(r["metrics"].items()):
        put("rec.%s.metrics.%s" % (tag, k), v, f, rec_line(rid, k))
    for k in ("overlap_ratio", "shared_edges", "edges_a", "edges_u", "beta"):
        put("rec.%s.pair_stats.%s" % (tag, k), r["pair_stats"][k], f, "", "pair_stats")
    for x in r["restarts"]:
        put("rec.%s.restart%d" % (tag, x["seed"]), "%d anchors, cos %.4f" % (x["anchors"], x["mean_cosine"]), f, rec_line(rid, "restarts"))
    g1 = [i for i in r["inputs"] if i["path"].replace("\\", "/").endswith("G1.edgelist")][0]
    put("rec.%s.g1_sha" % tag, g1["sha256"][:8], f, "", "G1.edgelist digest prefix, taken at backfill time")
idx = open(os.path.join(RUNS, "index.jsonl"), encoding="utf-8").read().split("\n")
for tag, rid in (("b10", BF10), ("b05", BF05)):
    ln = [i + 1 for i, l in enumerate(idx) if rid in l][0]
    put("idx.%s.line" % tag, ln, "results/runs/index.jsonl", ln, json.loads(idx[ln - 1])["note"])
added = git("log", "--diff-filter=A", "--format=%h %ad", "--date=iso", "--", "results/runs/%s/record.json" % BF10).strip()
put("git.backfill_added", added, "git log", "", "commit that added the two backfilled records")

# ---------------------------------------------------------------- later records on the same pair names
later = []
for f in sorted(glob.glob(os.path.join(RUNS, "*_cit-HepTh_b10_s0_*", "record.json")) +
                glob.glob(os.path.join(RUNS, "*_cit-HepTh_b05_s0_*", "record.json"))):
    r = json.load(open(f, encoding="utf-8"))
    pd = r.get("pair_dir") or ""
    root = "sweep_nominal" if "/sweep_nominal/" in pd else "sweep_divergence" if "/sweep_divergence/" in pd else None
    if r.get("kind") != "adv_gd" or root is None or r.get("gae_seed") != 0:
        continue
    later.append((r["pair"], root, r["seed"], r["run_id"], r["metrics"], r["pair_stats"],
                  [i["sha256"][:8] for i in r["inputs"] if i["path"].endswith("G1.edgelist")][0]))
for tag, pair, root in (("b10", "cit-HepTh_b10_s0", "sweep_nominal"), ("b05", "cit-HepTh_b05_s0", "sweep_divergence")):
    sel = [x for x in later if x[0] == pair and x[1] == root]
    for x in sel:
        m = x[4]
        put("later.%s.seed%d" % (tag, x[2]), "chi %.4f, %d/%d" % (m["chi"], m["anchors_correct"], m["anchors_found"]),
            "results/runs/%s/record.json" % x[3], "", "%s/%s, gae seed 0" % (root, pair))
    chis = [x[4]["chi"] for x in sel]
    precs = [x[4]["anchors_correct"] / x[4]["anchors_found"] for x in sel]
    put("later.%s.n" % tag, len(sel), "results/runs", "", "adv_gd records, gae seed 0")
    put("later.%s.mean_chi" % tag, "%.4f" % (sum(chis) / len(chis)), "computed", "", "mean chi of align seeds 0-3")
    put("later.%s.mean_prec" % tag, "%.4f" % (sum(precs) / len(precs)), "computed", "", "mean anchor precision of align seeds 0-3")
    ps = sel[0][5]
    put("later.%s.pair_stats" % tag, "beta %s, shared %d, overlap %.4f, matchable %d" % (ps["beta"], ps["shared_edges"], ps["overlap_ratio"], ps["matchable_nodes"]),
        "results/runs/%s/record.json" % sel[0][3], "", "pair_stats of the cluster pair")
    put("later.%s.g1_sha" % tag, ",".join(sorted(set(x[6] for x in sel))), "results/runs", "", "G1.edgelist digest prefix of the cluster pair")
    b = BF[tag]["pair_stats"]
    same = all(b[k] == ps[k] for k in ("edges_a", "edges_u", "shared_edges", "matchable_nodes"))
    put("later.%s.same_counts_as_backfill" % tag, "yes" if same else "no", "computed", "", "edge and node counts equal to the backfill pair")

# machinery checks of 2026-10-08 (UTC) on the same pre-policy pair files: the only recorded environment of that machine
for rid in ("20261008T0247Z_cit-HepTh_b10_s0_15f5b59e", "20261008T0248Z_cit-HepTh_b10_s0_0e618028", "20261008T0248Z_cit-HepTh_b10_s0_69d6f7a1"):
    r = json.load(open(os.path.join(RUNS, rid, "record.json"), encoding="utf-8"))
    e = r.get("env") or {}
    ins = dict((os.path.basename(i["path"].replace("\\", "/")), i["sha256"]) for i in r.get("inputs") or [])
    bf = dict((os.path.basename(i["path"].replace("\\", "/")), i["sha256"]) for i in BF["b10"]["inputs"])
    put("mach.%s" % rid[-8:], "%s; exit %s; %s; %s; torch %s; git %s; inputs equal to backfill b10: %s" % (
        r["started_utc"], r["status_exit"], r.get("note"), (e.get("cuda") or {}).get("device"), (e.get("packages") or {}).get("torch"),
        (r.get("git") or {}).get("head", "")[:8], "yes" if ins and ins == bf else "no"), "results/runs/%s/record.json" % rid, "", e.get("platform"))


# ---------------------------------------------------------------- logbook values of later entries
def book(rel, pattern, nth=0):
    lines = open(os.path.join(BOOK, rel), encoding="utf-8").read().split("\n")
    return find(lines, pattern, nth)


ln, m = book("experiments/exp_L1_1.tex", r"^0\.1 & ([\d.]+) & [\d.]+ \(753/755\) & .* & ([\d.]+) & ([\d.]+) \\\\")
put("book.L1_1.prec", m.group(1), "exp_L1_1.tex", ln, "Adv-GD precision, nominal 0.1, pair seed 0, mean of align seeds 0-3")
put("book.L1_1.chi", m.group(2), "exp_L1_1.tex", ln, "Adv-GD chi, same cell")
ln, m = book("experiments/exp_L1.tex", r"^adv\\_gd\\_full & ([\d.]+) & ([\d.]+) &")
put("book.L1.chi", m.group(2), "exp_L1.tex", ln, "Adv-GD chi, divergence 0.1 (pair b05_s0), mean of align seeds 0-3")
ln, m = book("experiments/exp_L1.tex", r"^0\.1 & 755 & 753 & [\d.]+ & (\d+) & (\d+) & ([\d.]+) \\\\")
put("book.L1.anchors", "%s/%s" % (m.group(2), m.group(1)), "exp_L1.tex", ln, "correct/found, mean of align seeds 0-3")
put("book.L1.prec", m.group(3), "exp_L1.tex", ln, "precision")
ln, m = book("experiments/exp_E3.tex", r"^\\texttt\{b10\\_s0\} & 0\.81 & ([\d.]+) &")
put("book.E3.chiA", m.group(1), "exp_E3.tex", ln, "arm A (Adv-GD) chi at b10_s0")
ln, m = book("experiments/exp_E3.tex", r"at \\texttt\{b10\\_s0\} is ([\d.]+), ([\d.]+) and ([\d.]+) at GAE seeds 0, 1 and 2")
put("book.E3.chiA_gae", ",".join(m.groups()), "exp_E3.tex", ln, "arm A chi at GAE seeds 0, 1, 2")
ln, m = book("experiments/exp_L2.tex", r"^distinct outcomes, cut 0\.9 \(current\) & (\d+/\d+) & (\d+/\d+) & ([\d.]+)")
put("book.L2.basin", "%s at noised beta, %s at beta 0, Fisher p %s" % m.groups(), "exp_L2.tex", ln, "good-basin outcomes")
ln, m = book("experiments/exp_L2.tex", r"Confirmed: restart selection by maximum mean cosine cleanly separates")
put("book.L2.selection", "confirmed", "exp_L2.tex", ln, "restart selection by mean cosine")
ln, m = book("experiments/exp_L2.tex", r"A retrain at \\texttt\{gae\\_seed\} 0 with byte-identical inputs")
put("book.L2.retrain", "different embeddings", "exp_L2.tex", ln, "GAE retrain at the same seed")
ln, m = book("experiments/exp_L2.tex", r"\((\d+) anchors at 200 epochs vs\.\\ (\d+) at 600\)")
put("book.L2.epochs", "%s/%s" % m.groups(), "exp_L2.tex", ln, "L0 ceiling found counts, quoted")

# differences: later logged value minus the L0 value (record value where a record exists)
V = dict((r[0], r[1]) for r in rows)
L0chi10, L0chi05 = float(V["rec.b10.metrics.chi"]), float(V["rec.b05.metrics.chi"])
L0prec10, L0prec05 = float(V["rec.b10.metrics.anchor_precision"]), float(V["rec.b05.metrics.anchor_precision"])
put("diff.L1_1.chi", "%+.4f" % (float(V["book.L1_1.chi"]) - L0chi10), "computed", "", "exp_L1_1.tex:121 minus REC b10 chi")
put("diff.L1_1.prec", "%+.4f" % (float(V["book.L1_1.prec"]) - L0prec10), "computed", "", "exp_L1_1.tex:121 minus REC b10 anchor_precision")
put("diff.E3.chiA", "%+.4f" % (float(V["book.E3.chiA"]) - L0chi10), "computed", "", "exp_E3.tex:203 minus REC b10 chi")
put("diff.E3.chiA_gae", ",".join("%+.4f" % (float(x) - L0chi10) for x in V["book.E3.chiA_gae"].split(",")), "computed", "", "exp_E3.tex:334 minus REC b10 chi")
put("diff.L1.chi", "%+.4f" % (float(V["book.L1.chi"]) - L0chi05), "computed", "", "exp_L1.tex:132 minus REC b05 chi")
put("diff.L1.prec", "%+.4f" % (float(V["book.L1.prec"]) - L0prec05), "computed", "", "exp_L1.tex:110 minus REC b05 anchor_precision")
put("diff.rec_vs_prot.b10.chi", "%+.4f" % (L0chi10 - float(V["cmp.ours.chi"])), "computed", "", "REC b10 chi minus protocol 0.913")
put("diff.rec_vs_prot.b05.chi", "%+.4f" % (L0chi05 - float(V["bp.b05.chi"])), "computed", "", "REC b05 chi minus protocol 0.943")
put("diff.gae.auc", "%+.3f" % (float(V["gae.600.auc"]) - float(V["gae.200.auc"])), "computed", "", "AUC 600 minus AUC 200 epochs")
put("diff.perfect_gain", "%+.4f" % (float(V["perfect.all.0.5.chi"]) - L0chi10), "computed", "", "perfect anchors chi (theta 0.5, all) minus REC b10 chi")

# numbers of L0 that the methods part already holds
for pat, what in ((r"394/478 anchors \(precision ([\d.]+)\)", "ceiling, 200 epochs"),
                  (r"best precision 0\.971 and 0\.976", "grid none and renorm"),
                  (r"0 of 4 \(best ([\d.]+)\)", "grid centering"),
                  (r"7/282 and 0/257 correct anchors", "seed table"),
                  (r"Across the twelve runs of the normalization grid", "selection criterion"),
                  (r"gave \$\\chi=0\.9155\$", "perfect anchors, all"),
                  (r"PYTHONHASHSEED\} 0, 1 and 12345", "hash-seed check")):
    ln, m = book("methods/meth_advgd.tex", pat)
    put("meth.%s" % what.replace(" ", "_").replace(",", ""), "present", "meth_advgd.tex", ln, what)

# ---------------------------------------------------------------- labeled_dev overlap (perturbation protocol)
T = read_lines(PERT)
ln, m = find(T, r"identified as HepTh under this protocol: measured ([\d.]+)")
put("ldev.measured", m.group(1), PERT, ln, "edge overlap of data/labeled_dev")
ln, m = find(T, r"^against ([\d.]+) predicted from its \*effective\*")
put("ldev.predicted", m.group(1), PERT, ln, "predicted from the effective beta")
ln, m = find(T, r"edges, ([\d.]+)% still carry both directions")
ln_r, m_r = find(T, r"\*\*([\d.]+)% for G1 and ([\d.]+)% for G2\*\*")
put("ldev.effective_rates", "%s%% G1, %s%% G2" % m_r.groups(), PERT, ln_r, "effective deletion rates (also in meth_data.tex:51)")
put("diff.ldev", "%+.4f" % (float(rows[-2][1]) - float(rows[-3][1])), "computed", "", "labeled_dev predicted minus measured")
put("ldev.both_dirs", m.group(1) + "%", PERT, ln, "surviving undirected edges with both directions")
put("ldev.added", git("log", "--diff-filter=A", "--format=%h %ad", "--date=iso", "--", PERT).strip(), "git log", "", "commit that added the document with these lines")
ldev_hits = []
for f in glob.glob(os.path.join(BOOK, "**", "*.tex"), recursive=True):
    if os.path.basename(f) == "exp_L0.tex":
        continue
    t = open(f, encoding="utf-8").read()
    if "0.9682" in t or re.search(r"(?<![\d.])84\.2\s*\\?%", t):
        ldev_hits.append(os.path.relpath(f, BOOK))
put("ldev.in_logbook", ",".join(sorted(ldev_hits)) or "none", "overleaf_writeups/**/*.tex", "", "files other than exp_L0.tex holding 0.9682 or 84.2")

# ---------------------------------------------------------------- the 110-record analysis (policy)
Q = read_lines(POL)
ln, m = find(Q, r"2026-10-22: the mechanism was first written up as a diagnosis, and the (\d+)$")
put("pol.n", m.group(1), POL, ln, "baseline_centrality records analysed")
ln, m = find(Q, r"(\d+) records have integrated chi >= ([\d.]+) and (\d+) have")
put("pol.survive", m.group(1), POL, ln, "chi >= %s" % m.group(2))
put("pol.survive_min", m.group(2), POL, ln, "")
put("pol.collapse", m.group(3), POL, ln, "")
ln, m = find(Q, r"^\s*<= ([\d.]+), none in between")
put("pol.collapse_max", m.group(1), POL, ln, "")
ln, m = find(Q, r"None of the (\d+) records with overlap <= ([\d.]+) survives \(chi <= ([\d.]+)")
put("pol.low", "%s records at overlap <= %s, chi <= %s" % m.groups(), POL, ln, "")
ln, m = find(Q, r"all five survive at ([\d.]+) \(chi ([\d.]+)-([\d.]+)\)")
put("pol.o8994", "all 5 survive at %s, chi %s-%s" % m.groups(), POL, ln, "")
ln, m = find(Q, r"at overlap 1\.0 \((\d+) records;")
ln2, m2 = find(Q, r"modes\) (\d+) survive and the (\d+) failures are all `k_core` \(chi <= ([\d.]+)\)")
put("pol.o1", "%s records, %s survive, %s k_core failures, chi <= %s" % ((m.group(1),) + m2.groups()), POL, ln2, "")
ln, m = find(Q, r"([\d.]+)-([\d.]+) band only (\d+) of (\d+) survive")
put("pol.band", "%s-%s: %s of %s survive" % m.groups(), POL, ln, "")
ln, m = find(Q, r"as degree (\d)/4, eigenvector (\d)/4,")
ln2, m2 = find(Q, r"pagerank (\d)/4, k_core (\d)/4, k_truss (\d)/4")
put("pol.band_measure", "degree %s, eigenvector %s, pagerank %s, k_core %s, k_truss %s (of 4)" % (m.groups() + m2.groups()), POL, ln, "lines %d-%d" % (ln, ln2))
ln, m = find(Q, r"survivors end at ([\d,]+)-([\d,]+) mapped, collapsed runs")
ln2, m2 = find(Q, r"^\s*at ([\d,]+)-([\d,]+)\); whether")
put("pol.mapped", "survivors %s-%s, collapsed %s-%s" % (m.groups() + m2.groups()), POL, ln, "lines %d-%d" % (ln, ln2))
ln, m = find(Q, r"eigenvector and PageRank from ([\d.]+) at overlap 1\.0 to ([\d.]+) and ([\d.]+) at ([\d.]+), and")
ln2, m2 = find(Q, r"stays <= ([\d.]+) for every measure below 1\.0")
put("pol.pure", "%s at 1.0 to %s and %s at %s; <= %s below 1.0" % (m.groups() + m2.groups()), POL, ln, "lines %d-%d" % (ln, ln2))
ln, m = find(Q, r"`stderr\.log` files the first sweep line is `(sweep\s+1\s+stage 0\s+\+0 -> 1,000 mapped)`")
put("pol.stage0", m.group(1), POL, ln, "")
put("pol.added", git("log", "--format=%h %ad", "--date=iso", "-S", "28 records have integrated chi", "--", POL).strip().split("\n")[-1],
    "git log -S", "", "commit that added the 110-record text")

# recheck from the records themselves (records committed before the analysis text)
MEAS = ("degree", "eigenvector", "k_core", "k_truss", "pagerank")
cut = "2026-10-22T15:59:23"  # a679cf9c in UTC
recs = []
for f in glob.glob(os.path.join(RUNS, "*", "record.json")):
    r = json.load(open(f, encoding="utf-8"))
    k = r.get("kind") or ""
    if k.startswith("baseline_centrality_") and k[len("baseline_centrality_"):] in MEAS and (r.get("started_utc") or "9") < cut:
        st = open(os.path.join(os.path.dirname(f), "stderr.log"), encoding="utf-8").read().split("\n")
        sweeps = [l for l in st if re.match(r"\s*sweep\s+\d+\s+stage", l)]
        last = [int(x.replace(",", "")) for x in re.findall(r"-> ([\d,]+) mapped", "\n".join(sweeps))]
        st0_add = [int(x.replace(",", "")) for l in sweeps if re.search(r"stage 0", l) for x in re.findall(r"\+([\d,]+) ->", l)]
        recs.append(dict(m=k[len("baseline_centrality_"):], chi=r["metrics"]["chi"], pure=r["metrics"]["pure_chi"],
                         o=round(r["pair_stats"]["overlap_ratio"], 4), first=re.sub(r"\s+", " ", sweeps[0]).strip() if sweeps else "",
                         mapped=last[-1] if last else None, st0_max=max(st0_add) if st0_add else 0))
S = [r for r in recs if r["chi"] >= 0.5]
C = [r for r in recs if r["chi"] < 0.5]
put("re.n", len(recs), "results/runs (recomputed)", "", "baseline_centrality_{5 measures}, started before %s UTC" % cut)
put("re.survive", "%d (min chi %.4f)" % (len(S), min(r["chi"] for r in S)), "results/runs (recomputed)", "", "chi >= 0.5")
put("re.collapse", "%d (max chi %.4f)" % (len(C), max(r["chi"] for r in C)), "results/runs (recomputed)", "", "chi < 0.5")
put("re.between", sum(1 for r in recs if 0.01 <= r["chi"] < 0.70), "results/runs (recomputed)", "", "chi in [0.01, 0.70)")
low = [r for r in recs if r["o"] <= 0.6985]
put("re.low", "%d records, %d survive, max chi %.4f" % (len(low), sum(r["chi"] >= 0.5 for r in low), max(r["chi"] for r in low)), "results/runs (recomputed)", "", "overlap <= 0.6985")
o9 = [r for r in recs if r["o"] == 0.8994]
put("re.o8994", "%d records, %d survive, chi %.4f-%.4f" % (len(o9), sum(r["chi"] >= 0.5 for r in o9), min(r["chi"] for r in o9), max(r["chi"] for r in o9)), "results/runs (recomputed)", "", "overlap 0.8994")
o1 = [r for r in recs if r["o"] == 1.0]
f1 = [r for r in o1 if r["chi"] < 0.5]
put("re.o1", "%d records, %d survive, failures %s, max failed chi %.4f" % (len(o1), len(o1) - len(f1), ",".join(sorted(set(r["m"] for r in f1))), max(r["chi"] for r in f1) if f1 else 0), "results/runs (recomputed)", "", "overlap 1.0")
band = [r for r in recs if 0.7985 <= r["o"] <= 0.8108]
put("re.band", "%d of %d survive" % (sum(r["chi"] >= 0.5 for r in band), len(band)), "results/runs (recomputed)", "", "overlap 0.7985-0.8108")
put("re.band_measure", ", ".join("%s %d/%d" % (mm, sum(r["chi"] >= 0.5 for r in band if r["m"] == mm), sum(1 for r in band if r["m"] == mm)) for mm in MEAS),
    "results/runs (recomputed)", "", "survivors per measure in the band")
put("re.mapped", "survivors %d-%d, collapsed %d-%d" % (min(r["mapped"] for r in S), max(r["mapped"] for r in S), min(r["mapped"] for r in C), max(r["mapped"] for r in C)),
    "results/runs/*/stderr.log (recomputed)", "", "last '-> N mapped' of each stderr.log")
firsts = set(r["first"].split(" mapped")[0] + " mapped" for r in recs)
put("re.stage0", "%d of %d first lines are '%s'; max stage-0 addition %d" % (sum(r["first"].startswith("sweep 1 stage 0 +0 -> 1,000 mapped") for r in recs), len(recs), " | ".join(sorted(firsts)), max(r["st0_max"] for r in recs)),
    "results/runs/*/stderr.log (recomputed)", "", "first sweep line, whitespace collapsed")
pure1 = {mm: [r["pure"] for r in o1 if r["m"] == mm] for mm in ("eigenvector", "pagerank")}
pure9 = {mm: [r["pure"] for r in o9 if r["m"] == mm] for mm in ("eigenvector", "pagerank")}
put("re.pure", "eigenvector %s, pagerank %s at 1.0; eigenvector %s, pagerank %s at 0.8994; max below 1.0 %.4f" % (
    "/".join("%.4f" % x for x in sorted(set(pure1["eigenvector"]))), "/".join("%.4f" % x for x in sorted(set(pure1["pagerank"]))),
    "/".join("%.4f" % x for x in pure9["eigenvector"]), "/".join("%.4f" % x for x in pure9["pagerank"]),
    max(r["pure"] for r in recs if r["o"] < 1.0)), "results/runs (recomputed)", "", "pure_chi")

# ---------------------------------------------------------------- scheduler history (sacct_before_20261008.psv: jobs of other projects are named other_project)
# sacct export of 2026-12-15: JobID|JobName|State|Start|End|Elapsed|AllocTRES|NodeList, local times.
SACCT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "sacct_before_20261008.psv")
if os.path.isfile(SACCT):
    jobs = [l.split("|") for l in open(SACCT, encoding="utf-8").read().split("\n")[1:] if l.count("|") >= 7]
    win = [j for j in jobs if "2026-10-06" <= j[3] < "2026-10-08"]
    put("sacct.1006_1007", "; ".join("%s %s %s %s" % (j[0], j[1], j[2].split()[0], j[3]) for j in win), "sacct export", "", "jobs started 2026-10-06 and 2026-10-07 (local time)")
    put("sacct.adv_named_before_1008", sum(1 for j in jobs if j[3] < "2026-10-08" and re.search(r"adv|gd|gae", j[1], re.I)), "sacct export", "", "jobs before 2026-10-08 with adv, gd or gae in the name")
else:
    put("sacct.1006_1007", "sacct export not found", SACCT, "", "")

# ---------------------------------------------------------------- raw outputs: do any survive?
logs = "/data/mmyatmau/Graph-De-Anonymization/logs"
if os.path.isdir(logs):
    names = sorted(os.listdir(logs))
    put("raw.logs_earliest", min(re.findall(r"_(\d{8}T\d{6}Z)_", " ".join(names))), logs, "", "earliest time stamp in a job-log name")
old = [p for p in glob.glob(os.path.join(REPO, "runs", "**", "adv_gd_result*.json"), recursive=True)
       if os.path.getmtime(p) < calendar.timegm((2026, 10, 8, 0, 0, 0))]
put("raw.runs_pre_1008", len(old), "runs/**/adv_gd_result*.json", "", "result files older than 2026-10-08")
hist = git("log", "--all", "--format=%h", "--", "*adv_gd_result*").strip()
put("raw.git_result_files", "none" if not hist else hist.replace("\n", ","), "git log --all", "", "commits that touched an adv_gd_result file")

out = os.path.join(HERE, "l0_facts.tsv")
with open(out, "w", encoding="utf-8") as f:
    f.write("id\tvalue\tsource\tline\tnote\n")
    for r in rows:
        f.write("\t".join(x.replace("\t", " ").replace("\n", " ") for x in r) + "\n")
print("wrote %d rows to %s" % (len(rows), out))
