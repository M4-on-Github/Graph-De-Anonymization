"""Extract every number used in logbook entry L1.2 (review check jobs of 2026-10-18).

Python 3.6, standard library only. Reads logs, small JSON files, file metadata and
one session transcript; it never loads an .npz or .edgelist. Writes
l1_2_numbers.tsv next to this script: one row per value, with the file and line
it came from.

Sources:
  sacct_rows.psv (next to this script): the scheduler-history rows of the 19 jobs,
    copied from the audit's sacct dump. Times there are local (UTC-4 in October 2026).
  /data/.../review_scratch_20261018/logs/*.out: the kept job logs.
  /data/.../review_scratch_20261018/pairs/cpu_fixed/*: e2e result JSON, cache mtimes.
  results/runs/20261019T0117Z_cit-HepTh_b00_s0_ed46491d/record.json.
  The session transcript (a JSON-lines file) for the IsoRank job 52839 and the NFS
    watcher: their outputs were never written to a kept file.
  git: commit 22fce1c and its parent, to identify the two code copies.
"""
import ast
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/home/mmyatmau/Graph-De-Anonymization"
SCR = "/data/mmyatmau/Graph-De-Anonymization/review_scratch_20261018"
LOGS = SCR + "/logs"
TRANSCRIPT = ("/home/mmyatmau/.claude/projects/-home-mmyatmau-Graph-De-Anonymization/"
              "e651d36c-4c14-4933-b477-b7350efffd72/subagents/agent-a78d146e6928249d9.jsonl")
RECORD = REPO + "/results/runs/20261019T0117Z_cit-HepTh_b00_s0_ed46491d/record.json"
LOCAL_OFFSET_H = 4  # EDT, UTC-4, until 2026-11-01

rows = []


def put(key, value, source, where, how="parsed"):
    rows.append((key, str(value), source, str(where), how))


def utc_of_local(s):
    t = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S") + timedelta(hours=LOCAL_OFFSET_H)
    return t.strftime("%Y-%m-%d %H:%M:%S")


def utc_of_epoch(x):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(x)))


def mtime_utc(path):
    return utc_of_epoch(os.stat(path).st_mtime)


# 1. Jobs ---------------------------------------------------------------------
src = os.path.join(HERE, "sacct_rows.psv")
for n, line in enumerate(open(src), 1):
    jid, name, state, start, end, elapsed, tres, node = line.rstrip("\n").split("|")
    p = "job." + jid
    put(p + ".name", name, "sacct_rows.psv", n)
    put(p + ".state", state, "sacct_rows.psv", n)
    put(p + ".start_utc", utc_of_local(start), "sacct_rows.psv", n, "local+4h")
    put(p + ".end_utc", utc_of_local(end), "sacct_rows.psv", n, "local+4h")
    put(p + ".elapsed", elapsed, "sacct_rows.psv", n)
    put(p + ".node", node, "sacct_rows.psv", n)


# 2. RACE lines (CPU race logs and GPU suite) ---------------------------------
def race_rows(prefix, d, source, n):
    put(prefix + ".host", d["host"], source, n)
    put(prefix + ".pid", d["pid"], source, n)
    put(prefix + ".cublas_cfg", d["cublas_cfg"], source, n)
    for z in ("Z1", "Z2"):
        put(prefix + "." + z + ".trained", d[z]["trained"], source, n)
        put(prefix + "." + z + ".sha8", d[z]["sha"][:8], source, n, "first 8 hex")
        put(prefix + "." + z + ".auc", d[z]["auc"], source, n)
        put(prefix + "." + z + ".seconds", d[z]["seconds"], source, n)


for f in sorted(os.listdir(LOGS)):
    m = re.match(r"racecpu_(fixed|unfixed)_(\d)_(\d+)\.out$", f)
    if not m:
        continue
    impl, i, jid = m.groups()
    prefix = "cpu.%s_%s" % (impl, i)
    put(prefix + ".job", jid, f, "name")
    for n, line in enumerate(open(os.path.join(LOGS, f)), 1):
        if line.startswith("RACE "):
            race_rows(prefix, json.loads(line[5:]), f, n)
        if "Error" in line and not line.startswith(" "):
            put(prefix + ".error", line.strip(), f, n)

gpu = "gpusuite_52857.out"
phase = None
for n, line in enumerate(open(os.path.join(LOGS, gpu)), 1):
    line = line.rstrip("\n")
    if line.startswith("### "):
        phase = line[4:].split(" (")[0].replace(" ", "_")
    m = re.match(r"host (\S+)\s+gpu \S+\s+snapshot sha (\w+)\s+orig sha (\w+)", line)
    if m:
        put("gpu.host", m.group(1), gpu, n)
        put("gpu.snapshot_sha16", m.group(2), gpu, n)
        put("gpu.orig_sha16", m.group(3), gpu, n)
    if line.startswith("NVIDIA"):
        put("gpu.device", line.split(",")[0], gpu, n)
    m = re.match(r"=== mode=(\w+) torch=(\S+) .* det=(\w+) CUBLAS_WORKSPACE_CONFIG=(\S+)", line)
    if m:
        mode = m.group(1)
        put("probe.%s.torch" % mode, m.group(2), gpu, n)
        put("probe.%s.det_flag" % mode, m.group(3), gpu, n)
        put("probe.%s.cublas_cfg" % mode, m.group(4), gpu, n)
    m = re.match(r"(A_hat@X \[(\w+)\]|GEMM|index_put|GAEEncoder).* x5 distinct.*: (\[.*\])$", line)
    if m:
        op = m.group(2) and "spmm_" + m.group(2) or m.group(1)
        put("probe.%s.%s.distinct_of_5" % (mode, op), m.group(3), gpu, n)
    m = re.match(r"gae_embed \[(\w+).*\] x2 \((\d+) epochs\): \['(\w+)', '(\w+)'\] identical=(\w+)", line)
    if m:
        k = "probe.%s.gae_embed_%s" % (mode, m.group(1))
        put(k + ".epochs", m.group(2), gpu, n)
        put(k + ".sha8_a", m.group(3)[:8], gpu, n, "first 8 hex")
        put(k + ".sha8_b", m.group(4)[:8], gpu, n, "first 8 hex")
        put(k + ".identical", m.group(5), gpu, n)
    if line.startswith("RACE "):
        d = json.loads(line[5:])
        race_rows("gpu.%s.%s" % (phase, d["tag"]), d, gpu, n)
    if re.match(r"\w*(Error|BadZipFile)", line) or line.startswith("zipfile.BadZipFile"):
        put("gpu.%s.error" % phase, line.strip(), gpu, n)
    m = re.match(r"ONDISK (\w+) (Z\d) (\w+)", line)
    if m:
        put("gpu.ondisk.%s.%s.sha8" % (m.group(1), m.group(2)), m.group(3)[:8], gpu, n, "first 8 hex")
for ph in ("unfixed_race", "fixed_race"):
    tags = sorted(k.split(".")[2] for k, v, s, w, h in rows
                  if k.startswith("gpu.%s." % ph) and k.endswith(".host"))
    put("gpu.%s.tags_with_RACE_line" % ph, ",".join(tags), gpu, "count of RACE lines", "derived")
    n_disk = sum(1 for k, v, s, w, h in rows
                 if re.match(r"gpu\.ondisk\.gpu_%s\.Z\d\.sha8$" % ph.split("_")[0], k))
    put("gpu.%s.ondisk_lines" % ph, n_disk, gpu, "count of ONDISK lines", "derived")

# 3. NFS creator logs ------------------------------------------------------------
for f in ("nfscreate_52846.out", "nfscreate_52847.out"):
    for n, line in enumerate(open(os.path.join(LOGS, f)), 1):
        m = re.match(r"(\S+) \[(\w+)\] creator (locked|renamed) ([\d.]+)", line)
        if m:
            k = "nfs.%s.%s.creator_%s" % (f[10:15], m.group(2), m.group(3))
            put(k + "_epoch", m.group(4), f, n)
            put(k + "_utc", utc_of_epoch(m.group(4)), f, n, "epoch->UTC")
            put("nfs.%s.creator_host" % f[10:15], m.group(1), f, n)

# 4. End-to-end smoke test 52858 -------------------------------------------------
e2e = "e2ecpu_52858.out"
for n, line in enumerate(open(os.path.join(LOGS, e2e)), 1):
    m = re.match(r"pair (\w+)\s+beta=([\d.]+)", line)
    if m:
        put("e2e.pair", m.group(1), e2e, n)
        put("e2e.beta", m.group(2), e2e, n)
    m = re.match(r"\s+anchors \(ours\)\s+(\d+)/(\d+)\s+precision ([\d.]+)", line)
    if m:
        put("e2e.anchors_correct", m.group(1), e2e, n)
        put("e2e.anchors_found", m.group(2), e2e, n)
        put("e2e.anchor_precision", m.group(3), e2e, n)
    m = re.match(r"\s+anchors \(paper\)\s+(\d+)/(\d+)", line)
    if m:
        put("e2e.paper_table_lookup", m.group(1) + "/" + m.group(2), e2e, n)
    if line.startswith("E2E "):
        d = json.loads(line[4:])
        put("e2e.auc_g1", d["auc_g1"], e2e, n)
        put("e2e.auc_g2", d["auc_g2"], e2e, n)
        put("e2e.z1_sha8", d["z1_sha256"][:8], e2e, n, "first 8 hex")
        put("e2e.z2_sha8", d["z2_sha256"][:8], e2e, n, "first 8 hex")
        put("e2e.seconds", d["seconds"], e2e, n)
res = SCR + "/pairs/cpu_fixed/adv_gd_result_adv_gd_seed0.json"
put("e2e.result_gae_epochs", json.load(open(res))["gae_epochs"], res, "key gae_epochs")
stats = json.load(open(SCR + "/pairs/cpu_fixed/stats.json"))
put("pair_b16.overlap_ratio", round(stats["overlap_ratio"], 4), SCR + "/pairs/cpu_fixed/stats.json",
    "key overlap_ratio", "rounded 4")
put("pair_b16.beta_nominal", stats["beta_nominal"], SCR + "/pairs/cpu_fixed/stats.json", "key beta_nominal")
for z in ("Z1.npz", "Z2.npz"):
    p = SCR + "/pairs/cpu_fixed/" + z
    put("cpu_fixed.%s.mtime_utc" % z, mtime_utc(p), p, "stat mtime", "file metadata")

# 5. Code identity -----------------------------------------------------------------
def sha16_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def sha16_git(rev):
    out = subprocess.check_output(["git", "-C", REPO, "show", rev + ":src/adv_gd/adv_gd.py"])
    return hashlib.sha256(out).hexdigest()[:16]


put("code.orig_adv_gd.sha16", sha16_file(SCR + "/orig/adv_gd.py"), SCR + "/orig/adv_gd.py", "sha256")
put("code.snap_adv_gd.sha16", sha16_file(SCR + "/fixed_snap_52857/adv_gd.py"),
    SCR + "/fixed_snap_52857/adv_gd.py", "sha256")
put("code.git_22fce1c.sha16", sha16_git("22fce1c"), "git show 22fce1c:src/adv_gd/adv_gd.py", "sha256")
put("code.git_22fce1c_parent.sha16", sha16_git("22fce1c~1"), "git show 22fce1c~1:src/adv_gd/adv_gd.py",
    "sha256")
put("code.snap_adv_gd.mtime_utc", mtime_utc(SCR + "/fixed_snap_52857/adv_gd.py"),
    SCR + "/fixed_snap_52857/adv_gd.py", "stat mtime (cp -p keeps it)", "file metadata")
ct = subprocess.check_output(["git", "-C", REPO, "log", "-1", "--format=%ct", "22fce1c"]).decode().strip()
put("code.commit_22fce1c_utc", utc_of_epoch(ct), "git log 22fce1c", "committer date")

# 6. Run record of 01:17 UTC --------------------------------------------------------
rec = json.load(open(RECORD))
for k in ("kind", "pair", "started_utc", "finished_utc", "status", "seconds"):
    put("rec_ed46491d." + k, rec[k], RECORD, "key " + k)
put("rec_ed46491d.host", rec["env"]["host"], RECORD, "env.host")
put("rec_ed46491d.argv", " ".join(rec["argv"]), RECORD, "argv")
put("rec_ed46491d.git_head", rec["git"]["head"], RECORD, "git.head")
put("rec_ed46491d.dirty", rec["git"]["dirty"], RECORD, "git.dirty")
for k in ("chi", "gamma", "anchors_correct", "anchors_found", "mapped"):
    v = rec["metrics"][k]
    put("rec_ed46491d." + k, round(v, 4) if isinstance(v, float) else v, RECORD, "metrics." + k)

# 7. Transcript: IsoRank 52839 and NFS watcher -------------------------------------
tl = open(TRANSCRIPT).read().splitlines()


def tool_result_text(jsonl_line):
    """Text of the tool_result blocks on one transcript line, or None if none."""
    d = json.loads(tl[jsonl_line - 1])
    content = d.get("message", {}).get("content")
    if not isinstance(content, list):
        return None, d.get("type")
    out = []
    for c in content:
        if c.get("type") == "tool_result":
            x = c["content"]
            out.append(x if isinstance(x, str) else "\n".join(y.get("text", "") for y in x))
    return ("\n".join(out) if out else None), d.get("type") + "@" + str(d.get("timestamp"))


# Where do the IsoRank result lines occur, and in what kind of transcript content?
iso_re = re.compile(r"cit-HepTh_b\d\d_s0 b=")
kinds = {}
for i, raw in enumerate(tl, 1):
    if not iso_re.search(raw):
        continue
    d = json.loads(raw)
    content = d.get("message", {}).get("content")
    blocks = content if isinstance(content, list) else [{"type": "plain_string", "text": content}]
    for b in blocks:
        s = json.dumps(b)
        if iso_re.search(s):
            kinds.setdefault(b.get("type"), []).append(i)
for k, v in sorted(kinds.items()):
    put("transcript.iso_lines_in_block_type." + k, ",".join(str(x) for x in v), TRANSCRIPT, "scan")

LINE_RE = re.compile(
    r"(cit-HepTh_b\d\d_s0) b=([\d.]+) ovl=([\d.]+) achievable=(\d+) \| OLD maxR=([\d.e+-]+) "
    r"distinctvals=(\d+) argmaxcols=(\d+) top=(\d+) anch=(\d+) full=(\d+).*\| NEW maxR=([\d.e+-]+) "
    r"max/min=([\d.]+) argmaxcols=(\d+)(?: top=(\d+))? anch=(\d+) full=(\d+) \| RUN chi=([\d.]+) "
    r"gamma=([\d.]+) anchors=(\d+)/(\d+) mapped=(\d+)")
FIELDS = ("beta", "overlap", "achievable", "old_maxR", "old_distinct_values", "old_argmax_cols",
          "old_top_argmax_share", "old_anchor1000_correct", "old_full_correct", "new_maxR",
          "new_max_over_min", "new_argmax_cols", "new_top_argmax_share", "new_anchor1000_correct",
          "new_full_correct", "chi", "gamma", "anchors_correct", "anchors_found", "mapped")
OLD_RE = re.compile(r"(b\d\d) recorded\(old\): (\{.*\})")
for jl in (496, 589):
    text, kind = tool_result_text(jl)
    put("transcript.line%d.kind" % jl, kind if text is not None else "no tool_result", TRANSCRIPT, jl)
    if text is None:
        continue
    for k, out_line in enumerate(text.splitlines(), 1):
        m = LINE_RE.match(out_line)
        if m:
            pair = m.group(1)
            for name, val in zip(FIELDS, m.groups()[1:]):
                if val is not None:
                    put("iso.%s.%s" % (pair, name), val, TRANSCRIPT,
                        "jsonl %d, tool_result line %d" % (jl, k), "transcript copy")
        m = OLD_RE.match(out_line)
        if m:
            d = ast.literal_eval(m.group(2))  # a printed Python dict literal
            for name in ("chi", "anchors_correct", "anchors_found", "mapped"):
                v = d[name]
                put("iso_prefix.%s.%s" % (m.group(1), name), round(v, 6) if isinstance(v, float) else v,
                    TRANSCRIPT, "jsonl %d, tool_result line %d" % (jl, k), "transcript copy")

# Which files the commands behind jsonl 496 and 589 read (their tool_use is the line before)
for jl in (495, 588):
    d = json.loads(tl[jl - 1])
    cmd = [c for c in d["message"]["content"] if c.get("type") == "tool_use"][0]["input"]["command"]
    put("transcript.%d.reads" % jl, ",".join(sorted(set(re.findall(r"iso_52839_[\w*]*\.out", cmd)))),
        TRANSCRIPT, "jsonl %d (tool_use command)" % jl, "transcript copy")
old_logs = ("/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/"
            "e651d36c-4c14-4933-b477-b7350efffd72/scratchpad/logs")
n_iso = sum(1 for _, _, fs in os.walk(old_logs) for f in fs if f.startswith("iso_52839"))
put("iso.job_logs_left_now", n_iso, old_logs, "walk, files iso_52839*", "file metadata")

# Submission of 52839 (jsonl 209) and the race barrier (jsonl 447)
text, kind = tool_result_text(209)
put("transcript.209.submit", text.strip(), TRANSCRIPT, "jsonl 209 (%s)" % kind, "transcript copy")
text, kind = tool_result_text(447)
m = re.search(r"start_at=(\d+)", text)
put("cpu_race.start_at_utc", utc_of_epoch(m.group(1)), TRANSCRIPT, "jsonl 447 (%s)" % kind,
    "transcript copy")
# The race submit command (tool_use, jsonl 446): epochs argument
d = json.loads(tl[445])
cmd = [c for c in d["message"]["content"] if c.get("type") == "tool_use"][0]["input"]["command"]
m = re.search(r"race_cpu\.sbatch \$S/orig \$S/pairs/cpu_unfixed (\d+) ", cmd)
put("cpu_race.epochs", m.group(1), TRANSCRIPT, "jsonl 446 (tool_use command)", "transcript copy")

# When the edits of src/adv_gd/adv_gd.py added the lock and the uuid temp name (tool_use timestamps)
first = {}
for i, raw in enumerate(tl, 1):
    d = json.loads(raw)
    content = d.get("message", {}).get("content")
    if not isinstance(content, list) or not d.get("timestamp"):
        continue
    for c in content:
        if c.get("type") == "tool_use" and c["name"] in ("Edit", "Write") and \
                c["input"].get("file_path", "").endswith("src/adv_gd/adv_gd.py"):
            s = json.dumps(c["input"])
            for feat in ("_cache_lock", "_revalidate_dir", "uuid"):
                if feat in s and feat not in first:
                    first[feat] = (d["timestamp"], i)
for feat, (ts, i) in sorted(first.items()):
    put("code.edit_first_%s_utc" % feat.strip("_"), ts[:19].replace("T", " "), TRANSCRIPT,
        "jsonl %d (tool_use Edit)" % i, "transcript copy")

# NFS watcher output (jsonl 364 and 378), with the creator's rename from the kept logs
W_RE = re.compile(r"(\S+) \[(\w+)\] watcher (saw lock held|acquired|first saw file) ([\d.]+)"
                  r"(?:s after acquiring the lock)?;?(?: exists=(\w+))?(?: open_ok=(\w+))?")
creator = {}
for k, v, s, w, h in rows:
    m = re.match(r"nfs\.(\d+)\.(\w+)\.creator_renamed_epoch", k)
    if m:
        creator[(m.group(1), m.group(2))] = float(v)
for jl, job in ((364, "52846"), (378, "52847")):
    text, kind = tool_result_text(jl)
    for k, out_line in enumerate(text.splitlines(), 1):
        m = W_RE.match(out_line)
        if not m:
            continue
        host, cyc, ev, val, exists, open_ok = m.groups()
        p = "nfs.%s.%s.watcher" % (job, cyc)
        where = "jsonl %d, tool_result line %d" % (jl, k)
        put("nfs.%s.watcher_host" % job, host, TRANSCRIPT, where, "transcript copy")
        if ev == "acquired":
            lag = float(val) - creator[(job, cyc)]
            put(p + ".acquired_minus_rename_s", "%.3f" % lag, TRANSCRIPT, where, "transcript copy - kept log")
            put(p + ".exists_on_acquire", exists, TRANSCRIPT, where, "transcript copy")
        if ev == "first saw file":
            put(p + ".first_saw_after_acquire_s", val, TRANSCRIPT, where, "transcript copy")

with open(os.path.join(HERE, "l1_2_numbers.tsv"), "w") as fh:
    fh.write("key\tvalue\tsource\twhere\thow\n")
    for r in rows:
        fh.write("\t".join(r) + "\n")
print("wrote %d rows" % len(rows))
