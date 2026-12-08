#!/usr/bin/env python3
"""Old vs new `composite_centrality`: fingerprints, anchors and candidate sets must be equal.

The new module (src/baselines/composite_centrality.py) computes clustering and egonet size
without nx's per-node set copies / ego subgraphs, caches fingerprints on disk, and takes
the CSLS top-10 candidates chunk by chunk instead of building the m x n CSLS matrix. This
script runs the OLD code and the NEW code on the same inputs and checks, exactly:
  - fingerprints: np.array_equal (and same shape/dtype), per graph;
  - fast clustering / egonet size == nx.clustering / nx.ego_graph sizes (dict equality);
  - the on-disk fingerprint cache returns the same array (written, then reused);
  - match(): anchor list (same order) and candidate dict (same keys, same key order,
    same lists);
  - find_anchors() == match()['anchors'], old and new.
It prints the wall time of every stage, and exits 1 on any difference, 2 on setup error.

OLD code: by default the verbatim copy of the pre-change fingerprint/match/find_anchors
embedded below (git 3e8f37f, src/baselines/composite_centrality.py lines 58-138); with
--old PATH, that file is imported instead (e.g. a saved copy of the old module).

Usage (in the container, from the repo root, on a compute node):
    python3 scripts/composite_check.py --pair runs/sweep_nominal/cit-HepTh_b10_s0 \\
        --dataset hepth --record 20261019T0414Z_cit-HepTh_b10_s0_4654b45c
    python3 scripts/composite_check.py --pair ... --dataset hepth --old /path/to/old.py
    python3 scripts/composite_check.py --synthetic
    python3 scripts/composite_check.py --pair runs/pilot_gplus/gplus_combined_b10_s3 \\
        --dataset gplus --new-only          # time the new path only (old takes hours)
    python3 scripts/composite_check.py --records OLD_RUN_ID NEW_RUN_ID
        # compare two ours_composite_centrality records (anchors, chi, mapping sha)

--record RUN_ID also checks anchors_found / anchors_correct against that record (and that
the pair's G1/G2 sha256 match the record's inputs). --ref-anchors FILE compares the anchor
list with a "<a> <u>" per line file (an arm-B seed_anchors_adv_gd_w_control_*.txt).
--skip-cache leaves the pair directory untouched (no composite_fingerprint_G*.npz written).

--g5-default (overleaf_writeups/exp_G5.tex, K15): the default path of the G5 code
against the existing records, on the three pairs of G5_CASES (cit-HepTh b10_s0 and
b30_s1, gplus_combined b50_s0). --side C (CPU) runs composite_centrality.run as it is
called by default and as row C0 (ablation path, kind ..._ablation); --side B (GPU,
--device cuda) runs w_control.run arm B by default (HepTh only: the default path always
propagates, which takes hours on gplus) and as row B0. Compared with the C record:
anchors found/correct and, on HepTh, mapped/correct/chi/gamma and the mapping sha256;
the C0 anchor list against the B record's seed file (sha256); on HepTh the C0
candidate sets against the old code's (embedded copy, full CSLS matrix). Compared with
the B record: z1/z2, seed anchors found/correct, the seed file sha256, final anchors
found/correct, refine_scored and, on HepTh, mapped/correct/chi/gamma and the mapping
sha256. Also, side C: the synthetic G5 checks of the new helpers, and on HepTh K1
(every drop-one feature subset of the cached fingerprint == a fingerprint computed from
those features only) and K2 (raw features == the unscaled columns). No record is
written; outputs go to a temporary directory. Prints a PASS/FAIL table; exit 1 on any
FAIL. --task-id N runs case N only (one array task per case).
    python3 scripts/composite_check.py --g5-default --side C --task-id 0
    python3 scripts/composite_check.py --g5-default --side B --device cuda --task-id 2

--g7-synthetic (CPU, no pair, no record): the G7 feature-subset rows of
scripts/g5_ablation_driver.py: row-name parsing and refusal, the 57-row order, the
F row -> run() kwargs mapping (F111111 vs C0, F011111 vs C1 ...), the driver flags
(--rows, --feature-subsets, --entry and the unchanged default note), and on a
synthetic pair in a temporary directory: F111111 == C0 and F011111 == C1 (anchor
list, candidate sets, chi, mapping), each G7 seed file == the C-side anchor list
of its subset, F111111's == B0's seeds, the reuse rule, and no extra fingerprint
cache file.
    python3 scripts/composite_check.py --g7-synthetic
"""
import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS_DIR = REPO_ROOT / "results" / "runs"
sys.path.insert(0, str(REPO_ROOT / "src" / "baselines"))
sys.path.insert(0, str(REPO_ROOT / "src" / "adv_gd"))

import networkx as nx  # noqa: E402
import numpy as np     # noqa: E402

from common import (DATASETS, load_pair, mutual_anchors, candidate_sets,  # noqa: E402
                    TOP10, csls_matrix, DEFAULTS, top_degree, evaluate_anchors)
from centrality import k_core_scores, pagerank_scores, eigenvector_scores  # noqa: E402
import composite_centrality as new  # noqa: E402


# ---------------------------------------------------------------------------------------
# OLD code, verbatim from git 3e8f37f src/baselines/composite_centrality.py (58-138)
# ---------------------------------------------------------------------------------------

class _EmbeddedOld:
    @staticmethod
    def fingerprint(G: nx.Graph, nodes: list) -> np.ndarray:
        deg = dict(G.degree())
        clu = nx.clustering(G)
        ego = {n: nx.ego_graph(G, n, radius=1).number_of_nodes() for n in G.nodes()}
        core = k_core_scores(G)
        pr = pagerank_scores(G)
        eig = eigenvector_scores(G)

        X = np.array([[deg[n], clu[n], ego[n], core[n], pr[n], eig[n]]
                     for n in nodes], dtype=np.float64)
        mean = X.mean(axis=0, keepdims=True)
        std = X.std(axis=0, keepdims=True)
        std[std == 0] = 1.0
        return ((X - mean) / std).astype(np.float32)

    @staticmethod
    def match(Fa, nodes_a, Fu, nodes_u, Ga, Gu, n_anch, m, csls_k, verbose=True):
        import torch
        anch_a = top_degree(Ga, nodes_a, n_anch)
        anch_u = top_degree(Gu, nodes_u, n_anch)
        s_anch = csls_matrix(torch.as_tensor(Fa[anch_a]), torch.as_tensor(Fu[anch_u]), csls_k)
        pairs = mutual_anchors(s_anch)
        anchors = [(nodes_a[anch_a[i]], nodes_u[anch_u[j]]) for i, j in pairs]
        if verbose:
            print(f"  anchors: {len(anchors):,} mutual CSLS nearest neighbours "
                  f"(k={csls_k}) among top {len(anch_a):,} degree nodes", file=sys.stderr)

        cand_a = top_degree(Ga, nodes_a, m)
        s_cand = csls_matrix(torch.as_tensor(Fa[cand_a]), torch.as_tensor(Fu), csls_k)
        top = candidate_sets(s_cand, TOP10).numpy()
        candidates = {nodes_a[cand_a[i]]: [nodes_u[j] for j in top[i]]
                      for i in range(len(cand_a))}
        return {"anchors": anchors, "candidates": candidates}

    @staticmethod
    def find_anchors(Ga, Gu, n_anch, csls_k=DEFAULTS["csls_k"], nodes_a=None,
                     nodes_u=None, Fa=None, Fu=None, verbose=True):
        import torch
        nodes_a = sorted(Ga.nodes()) if nodes_a is None else nodes_a
        nodes_u = sorted(Gu.nodes()) if nodes_u is None else nodes_u
        Fa = _EmbeddedOld.fingerprint(Ga, nodes_a) if Fa is None else Fa
        Fu = _EmbeddedOld.fingerprint(Gu, nodes_u) if Fu is None else Fu
        anch_a = top_degree(Ga, nodes_a, n_anch)
        anch_u = top_degree(Gu, nodes_u, n_anch)
        s_anch = csls_matrix(torch.as_tensor(Fa[anch_a]), torch.as_tensor(Fu[anch_u]), csls_k)
        pairs = mutual_anchors(s_anch)
        anchors = [(nodes_a[anch_a[i]], nodes_u[anch_u[j]]) for i, j in pairs]
        if verbose:
            print(f"  anchors: {len(anchors):,} mutual CSLS nearest neighbours "
                  f"(k={csls_k}) among top {len(anch_a):,} degree nodes", file=sys.stderr)
        return anchors


# ---------------------------------------------------------------------------------------

FAILS: list = []
TIMES: list = []


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def check(name: str, ok: bool, detail: str = ""):
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILS.append(name)


def timed(label, fn, *a, **kw):
    t0 = time.time()
    out = fn(*a, **kw)
    dt = time.time() - t0
    TIMES.append((label, dt))
    say(f"  [time] {label}: {dt:.1f}s")
    return out


def load_old(path):
    if path is None:
        say("old code: embedded verbatim copy (git 3e8f37f)")
        return _EmbeddedOld
    spec = importlib.util.spec_from_file_location("composite_centrality_old", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    say(f"old code: {path}")
    return mod


def compare_fingerprints(tag, Fo, Fn):
    same = (Fo.shape == Fn.shape and Fo.dtype == Fn.dtype and np.array_equal(Fo, Fn))
    detail = "" if same else (
        f"shape {Fo.shape}/{Fn.shape} dtype {Fo.dtype}/{Fn.dtype}"
        + (f" rows differing {int((Fo != Fn).any(1).sum())}, cols differing "
           f"{np.flatnonzero((Fo != Fn).any(0)).tolist()}" if Fo.shape == Fn.shape else ""))
    check(f"fingerprint {tag}: old == new (np.array_equal)", same, detail)


def compare_features(tag, G):
    clu, ego = timed(f"new clustering+egonet {tag}", new._clustering_and_egonet, G)
    ref_clu = timed(f"nx.clustering {tag}", nx.clustering, G)
    ref_ego = timed(f"nx.ego_graph sizes {tag}",
                    lambda: {n: nx.ego_graph(G, n, radius=1).number_of_nodes() for n in G})
    bad_c = [n for n in G if type(clu[n]) is not type(ref_clu[n]) or clu[n] != ref_clu[n]]
    bad_e = [n for n in G if ego[n] != ref_ego[n]]
    check(f"clustering {tag}: fast == nx.clustering (value and type, every node)",
          not bad_c, f"{len(bad_c)} nodes differ, e.g. {bad_c[:3]}" if bad_c else "")
    check(f"egonet size {tag}: fast == nx.ego_graph(...).number_of_nodes()",
          not bad_e, f"{len(bad_e)} nodes differ, e.g. {bad_e[:3]}" if bad_e else "")


def compare_match(mo, mn):
    check("match anchors: old == new (same list, same order)",
          mo["anchors"] == mn["anchors"],
          f"old {len(mo['anchors'])} new {len(mn['anchors'])}")
    co, cn = mo["candidates"], mn["candidates"]
    diff = [a for a in co if co[a] != cn.get(a)]
    check("match candidates: old == new (same keys in same order, same top-10 lists)",
          list(co) == list(cn) and not diff,
          f"{len(co)} keys; {len(diff)} rows differ" + (f", e.g. {diff[:3]}" if diff else ""))


def check_cache(tag, G, nodes, edgelist, Fref):
    path = new.fingerprint_cache_path(edgelist)
    existed = path.exists()
    F1 = timed(f"fingerprint_cached {tag} (1st call; file existed before: {existed})",
               new.fingerprint_cached, G, nodes, edgelist, True, tag)
    F2 = timed(f"fingerprint_cached {tag} (2nd call, must reuse)",
               new.fingerprint_cached, G, nodes, edgelist, True, tag)
    check(f"cache {tag}: 1st call == fresh fingerprint", np.array_equal(F1, Fref)
          and F1.dtype == Fref.dtype)
    check(f"cache {tag}: 2nd call == fresh fingerprint", np.array_equal(F2, Fref)
          and F2.dtype == Fref.dtype)
    check(f"cache {tag}: {path.name} and {path.with_suffix('.json').name} exist",
          path.exists() and path.with_suffix(".json").exists())


def run_pair_check(Ga, Gu, nodes_a, nodes_u, n_anch, m, csls_k, old, pair=None,
                   new_only=False, features=True, cache=True, truth=None):
    """Everything above on one (Ga, Gu). `pair` is a directory holding G1/G2.edgelist
    for the cache check (the real pair dir, or a temp dir for synthetic graphs)."""
    Fn_a = timed("new fingerprint G1", new.fingerprint, Ga, nodes_a, True, "G1")
    Fn_u = timed("new fingerprint G2", new.fingerprint, Gu, nodes_u, True, "G2")
    if not new_only:
        Fo_a = timed("old fingerprint G1", old.fingerprint, Ga, nodes_a)
        Fo_u = timed("old fingerprint G2", old.fingerprint, Gu, nodes_u)
        compare_fingerprints("G1", Fo_a, Fn_a)
        compare_fingerprints("G2", Fo_u, Fn_u)
        if features:
            compare_features("G1", Ga)
            compare_features("G2", Gu)
    if cache and pair is not None:
        check_cache("G1", Ga, nodes_a, Path(pair) / "G1.edgelist", Fn_a)
        check_cache("G2", Gu, nodes_u, Path(pair) / "G2.edgelist", Fn_u)

    mn = timed(f"new match (anchors top {n_anch}, candidates top {m})", new.match,
               Fn_a, nodes_a, Fn_u, nodes_u, Ga, Gu, n_anch, m, csls_k, True)
    fa_new = timed("new find_anchors" + (" (pair cache)" if cache and pair else ""),
                   new.find_anchors, Ga, Gu, n_anch, csls_k, nodes_a, nodes_u,
                   None if (cache and pair) else Fn_a,
                   None if (cache and pair) else Fn_u, True,
                   pair if cache else None)
    check("new find_anchors == new match anchors", fa_new == mn["anchors"])
    if not new_only:
        mo = timed("old match", old.match, Fo_a, nodes_a, Fo_u, nodes_u, Ga, Gu,
                   n_anch, m, csls_k, True)
        compare_match(mo, mn)
        fa_old = timed("old find_anchors (given old F)", old.find_anchors, Ga, Gu,
                       n_anch, csls_k, nodes_a, nodes_u, Fo_a, Fo_u, False)
        check("old find_anchors == new find_anchors", fa_old == fa_new)
    if truth is not None:
        s = evaluate_anchors(mn["anchors"], truth)
        say(f"  anchors {s['correct']}/{s['found']}  precision {s['precision']:.4f}")
        return mn, s
    return mn, None


# ---------------------------------------------------------------------------------------

def perturbed_copy(G, rng, drop=0.1):
    """Drop a fraction of edges and relabel by a random permutation (string ids)."""
    H = G.copy()
    edges = list(H.edges())
    k = int(drop * len(edges))
    for i in rng.choice(len(edges), size=k, replace=False):
        H.remove_edge(*edges[i])
    nodes = sorted(H.nodes())
    perm = rng.permutation(len(nodes))
    relabel = {n: f"u{nodes[p]}" for n, p in zip(nodes, perm)}
    return nx.relabel_nodes(H, relabel), {n: relabel[n] for n in nodes}


def synthetic(args, old) -> None:
    rng = np.random.default_rng(0)

    def strs(G):
        return nx.relabel_nodes(G, {n: str(n) for n in G})

    two_ba = nx.disjoint_union(nx.barabasi_albert_graph(300, 3, seed=2),
                               nx.barabasi_albert_graph(200, 2, seed=3))
    two_ba.add_nodes_from(range(500, 510))           # isolated nodes
    cases = [
        ("gnm 300/900", strs(nx.gnm_random_graph(300, 900, seed=0)), 300, 300),
        ("powerlaw_cluster 2000", strs(nx.powerlaw_cluster_graph(2000, 4, 0.5, seed=1)),
         200, 1000),
        ("random 4-regular 600 (ties)", strs(nx.random_regular_graph(4, 600, seed=4)),
         300, 600),
        ("two BA components + isolated", strs(two_ba), 200, 510),
        ("tiny (8 nodes, < TOP10)", strs(nx.cycle_graph(8)), 8, 8),
        ("star 50 + clique 12", strs(nx.disjoint_union(nx.star_graph(50),
                                                        nx.complete_graph(12))), 30, 63),
    ]
    tmp_root = Path(tempfile.mkdtemp(prefix="composite_check_"))
    try:
        for i, (name, G, n_anch, m) in enumerate(cases):
            say(f"\n=== synthetic: {name}  ({G.number_of_nodes()} nodes, "
                f"{G.number_of_edges()} edges) ===")
            Gu, truth = perturbed_copy(G, rng)
            d = tmp_root / f"case{i}"
            d.mkdir()
            nx.write_edgelist(G, d / "G1.edgelist", data=False)
            nx.write_edgelist(Gu, d / "G2.edgelist", data=False)
            # Read back the way load_pair reads, so node/adjacency order is the real one.
            Ga = nx.read_edgelist(d / "G1.edgelist", nodetype=str)
            Gb = nx.read_edgelist(d / "G2.edgelist", nodetype=str)
            Ga.add_nodes_from(n for n in G if n not in Ga)  # isolated nodes
            Gb.add_nodes_from(truth[n] for n in G if truth[n] not in Gb)
            run_pair_check(Ga, Gb, sorted(Ga), sorted(Gb), n_anch, m,
                           DEFAULTS["csls_k"], old, pair=d, truth=truth)

        # Cache invalidation: change G1.edgelist, the cache must be recomputed.
        say("\n=== synthetic: cache invalidation on edge-list change ===")
        d = tmp_root / "case1"
        Ga = nx.read_edgelist(d / "G1.edgelist", nodetype=str)
        stale = new.fingerprint_cached(Ga, sorted(Ga), d / "G1.edgelist", True, "G1")
        u, v = sorted(Ga)[:2]
        with open(d / "G1.edgelist", "a") as fh:
            fh.write(f"{u} {v}\n" if not Ga.has_edge(u, v) else f"{u} x_new\n")
        Gc = nx.read_edgelist(d / "G1.edgelist", nodetype=str)
        Fc = new.fingerprint_cached(Gc, sorted(Gc), d / "G1.edgelist", True, "G1")
        check("cache recomputed after edge-list change (== fresh, != stale)",
              np.array_equal(Fc, new.fingerprint(Gc, sorted(Gc)))
              and not (Fc.shape == stale.shape and np.array_equal(Fc, stale)))

        # Self-loops: the fast helper only (core_number refuses self-loops, so the
        # full fingerprint cannot run on such a graph, old or new).
        say("\n=== synthetic: self-loops (fast clustering / egonet helper only) ===")
        H = strs(nx.powerlaw_cluster_graph(500, 5, 0.6, seed=5))
        H.add_edges_from([("3", "3"), ("17", "17"), ("200", "200")])
        compare_features("self-loop graph", H)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def compare_records(old_id, new_id) -> None:
    ro = json.loads((RECORDS_DIR / old_id / "record.json").read_text())
    rn = json.loads((RECORDS_DIR / new_id / "record.json").read_text())
    for k in ("kind", "pair", "dataset", "beta", "csls_k", "n_anch", "m", "theta",
              "eccen_support", "phases"):
        check(f"record field {k}: {ro.get(k)!r} == {rn.get(k)!r}", ro.get(k) == rn.get(k))
    ins_o = {Path(i["path"]).name: i["sha256"] for i in ro["inputs"]}
    ins_n = {Path(i["path"]).name: i["sha256"] for i in rn["inputs"]}
    check("inputs sha256 equal (G1, G2, mapping, stats)", ins_o == ins_n)
    for k in ("anchors_found", "anchors_correct", "anchor_precision", "mapped",
              "correct", "chi", "gamma"):
        a, b = ro["metrics"].get(k), rn["metrics"].get(k)
        check(f"metric {k}: {a} == {b}", a == b)
    so = [o["sha256"] for o in ro.get("outputs", [])]
    sn = [o["sha256"] for o in rn.get("outputs", [])]
    check(f"mapping sha256: {so[:1]} == {sn[:1]}", so == sn)
    say(f"  seconds: old {ro.get('seconds')}  new {rn.get('seconds')}")


# ---------------------------------------------------------------------------------------
# G5 (exp_G5.tex, K15): the default path of the new code against the existing records
# ---------------------------------------------------------------------------------------

# The pairs of the check and their existing records (results/runs/index.jsonl): the C
# record (ours_composite_centrality) and the arm-B record (adv_gd_w_control, gae seed 0,
# pair root as given). `full`: the records' chi and mapping are compared too (both
# paths propagate); on gplus only the anchor stage is run.
G5_CASES = (
    {"name": "hepth_b10_s0", "dataset": "hepth",
     "pair": "runs/sweep_nominal/cit-HepTh_b10_s0",
     "c_record": "20261019T0414Z_cit-HepTh_b10_s0_4654b45c",
     "b_record": "20261029T0304Z_cit-HepTh_b10_s0_35c8d0fe",
     "full": True, "allow_incomplete": False},
    {"name": "hepth_b30_s1", "dataset": "hepth",
     "pair": "runs/sweep_nominal/cit-HepTh_b30_s1",
     "c_record": "20261019T1342Z_cit-HepTh_b30_s1_4a0de7c1",
     "b_record": "20261029T0337Z_cit-HepTh_b30_s1_bf4d6ee2",
     "full": True, "allow_incomplete": False},
    {"name": "gplus_b50_s0", "dataset": "gplus",
     "pair": "runs/pilot_gplus/gplus_combined_b50_s0",
     "c_record": "20261123T0436Z_gplus_combined_b50_s0_86eccf4f",
     "b_record": "20261124T0305Z_gplus_combined_b50_s0_34bfcf13",
     "full": False, "allow_incomplete": True},
)
G5_FEATURE_ROWS = {"C1": "degree", "C2": "clustering", "C3": "egonet_size",
                   "C4": "k_core", "C5": "pagerank", "C6": "eigenvector"}
G5_TABLE: list = []


def _short(v) -> str:
    s = v if isinstance(v, str) else repr(v)
    if isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v):
        return v[:12]
    return s if len(s) <= 44 else s[:41] + "..."


def g5_row(case, side, path, what, want, got, ok=None, info=False):
    """One line of the PASS/FAIL table. ok defaults to want == got (exact)."""
    ok = (want == got) if ok is None else bool(ok)
    result = "INFO" if info else ("PASS" if ok else "FAIL")
    G5_TABLE.append((case, side, path, what, _short(want), _short(got), result))
    say(f"  [{result}] {case} {side} {path}: {what}  want {_short(want)}  "
        f"got {_short(got)}")
    if not ok and not info:
        FAILS.append(f"{case} {side} {path}: {what}")


def _record(run_id: str) -> dict:
    return json.loads((RECORDS_DIR / run_id / "record.json").read_text())


def _output_sha(rec: dict, prefix: str):
    for o in rec.get("outputs", []):
        if Path(o["path"]).name.startswith(prefix):
            return o.get("sha256")
    return None


def _check_inputs(case, side, pair, rec) -> None:
    from provenance import sha256_file
    ins = {Path(i["path"]).name: i.get("sha256") for i in rec.get("inputs", [])}
    for f in ("G1.edgelist", "G2.edgelist", "mapping.txt"):
        g5_row(case, side, "inputs", f"{f} sha256 == record's", ins.get(f),
               sha256_file(pair / f))


def _raw_columns(G, nodes) -> dict:
    """The six raw feature dicts of `fingerprint`, by name."""
    clu, ego = new._clustering_and_egonet(G)
    return {"degree": dict(G.degree()), "clustering": clu, "egonet_size": ego,
            "k_core": k_core_scores(G), "pagerank": pagerank_scores(G),
            "eigenvector": eigenvector_scores(G)}


def _fingerprint_of(cols: dict, nodes, features) -> np.ndarray:
    """A fingerprint computed from `features` only: `fingerprint`'s z-scoring,
    line for line, on those columns."""
    X = np.array([[cols[f][n] for f in features] for n in nodes], dtype=np.float64)
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return ((X - mean) / std).astype(np.float32)


def _k1_k2(case, label, G, nodes, F) -> None:
    """K1: each drop-one subset of F == a fingerprint of those features only.
    K2: fingerprint(zscore=False) == the raw columns as float32."""
    cols = _raw_columns(G, nodes)
    full = _fingerprint_of(cols, nodes, new.FEATURES)
    g5_row(case, "C", "K1", f"{label}: reference builder == given fingerprint (6 cols)",
           True, full.dtype == F.dtype and np.array_equal(full, F))
    for row, drop in G5_FEATURE_ROWS.items():
        feats = [f for f in new.FEATURES if f != drop]
        sub = F[:, new.feature_columns(feats)]
        ref = _fingerprint_of(cols, nodes, feats)
        g5_row(case, "C", "K1", f"{label} {row}: columns == fingerprint of 5 features",
               True, ref.dtype == sub.dtype and np.array_equal(ref, sub))
    raw = new.fingerprint(G, nodes, zscore=False)
    want = np.array([[cols[f][n] for f in new.FEATURES] for n in nodes],
                    dtype=np.float64).astype(np.float32)
    g5_row(case, "C", "K2", f"{label}: fingerprint(zscore=False) == raw float32",
           True, raw.dtype == want.dtype and np.array_equal(raw, want))


def _g5_synthetic(case) -> None:
    """The G5 helpers on synthetic inputs: forward rule, cosine top-10, subsets."""
    import torch
    gen = torch.Generator().manual_seed(0)
    ok_sup = ok_one = True
    for ns, nt, rnd in ((300, 300, None), (400, 250, 1), (60, 90, 0)):
        s = torch.randn(ns, nt, generator=gen)
        if rnd is not None:
            s = s.round(decimals=rnd)          # heavy ties
        fwd = new.forward_anchors(s)
        mut = mutual_anchors(s)
        ok_sup &= set(mut) <= set(fwd)
        ok_one &= (len({j for _, j in fwd}) == len(fwd)
                   and len({i for i, _ in fwd}) == len(fwd) and fwd == sorted(fwd))
    g5_row(case, "C", "synthetic", "forward anchors contain the mutual ones (ties incl.)",
           True, ok_sup)
    g5_row(case, "C", "synthetic", "forward anchors: one per column and per row, sorted",
           True, ok_one)
    bad = []
    for ns, nt, rnd in ((300, 300, None), (5000, 700, 1), (50, 7, None)):
        src = torch.randn(ns, 6, generator=gen)
        tgt = torch.randn(nt, 6, generator=gen)
        if rnd is not None:
            src, tgt = src.round(decimals=rnd), tgt.round(decimals=rnd)
        if not torch.equal(new._cosine_top10(src, tgt, TOP10),
                           candidate_sets(new._cosine_matrix(src, tgt), TOP10)):
            bad.append((ns, nt))
    g5_row(case, "C", "synthetic", "_cosine_top10 == candidate_sets(cosine matrix)",
           [], bad)
    G = nx.relabel_nodes(nx.powerlaw_cluster_graph(500, 4, 0.5, seed=7), str)
    nodes = sorted(G)
    _k1_k2(case, "synthetic powerlaw 500", G, nodes, new.fingerprint(G, nodes))
    e = Path("x") / "G1.edgelist"
    g5_row(case, "C", "synthetic", "default cache file name unchanged",
           "composite_fingerprint_G1.npz", new.fingerprint_cache_path(e).name)
    g5_row(case, "C", "synthetic", "raw features cache file name",
           "composite_fingerprint_raw_G1.npz",
           new.fingerprint_cache_path(e, zscore=False).name)


def g5_side_c(case, args) -> None:
    from provenance import sha256_file, sha256_text
    tag, ds, full = case["name"], case["dataset"], case["full"]
    pair = REPO_ROOT / case["pair"]
    rc, rb = _record(case["c_record"]), _record(case["b_record"])
    g5_row(tag, "C", "record", "C record kind", "ours_composite_centrality", rc.get("kind"))
    g5_row(tag, "C", "record", "B record kind and arm", ("adv_gd_w_control", "B"),
           (rb.get("kind"), rb.get("arm")))
    _check_inputs(tag, "C", pair, rc)
    _g5_synthetic(tag)
    params = DATASETS[ds]
    phases = "123" if full else "12"
    loaded = timed(f"load_pair {pair.name}", load_pair, pair)
    Ga, Gu, truth, stats = loaded
    tmp = Path(tempfile.mkdtemp(prefix="g5_k15_c_"))
    try:
        keys = ["anchors_found", "anchors_correct"] + (
            ["mapped", "correct", "chi", "gamma"] if full else [])
        outs = {}
        for path, kw in (("default", {}), ("C0", {"ablation_row": "C0", "loaded": loaded})):
            out = timed(f"composite_centrality.run, {path} path, phases {phases}",
                        new.run, pair, ds, phases=phases, record=False,
                        out_dir=tmp / path, **kw)
            outs[path] = out
            for k in keys:
                g5_row(tag, "C", path, k, rc["metrics"].get(k), out.get(k))
            if full:
                g5_row(tag, "C", path, "mapping sha256 == record's output",
                       _output_sha(rc, "out_mapping_"), sha256_file(out["mapping_path"]))
        c0 = outs["C0"]
        g5_row(tag, "C", "C0", "result carries ablation_row", "C0", c0.get("ablation_row"))
        g5_row(tag, "C", "C0", "result file named by the row", True,
               (tmp / "C0" / f"{new.KIND_ABLATION}_C0_phases{phases}_result.json").exists()
               and not (tmp / "C0" / "composite_centrality_result.json").exists())
        g5_row(tag, "C", "C0", "anchor list sha256 == B record's seed file",
               _output_sha(rb, "seed_anchors_"), sha256_file(c0["anchors_path"]))
        fa = timed("find_anchors (default, pair cache: arm B's seed call)",
                   new.find_anchors, Ga, Gu, params["n_anch"], DEFAULTS["csls_k"],
                   None, None, None, None, False, pair)
        g5_row(tag, "C", "default", "find_anchors == C0 anchor list (sha256)",
               sha256_file(c0["anchors_path"]),
               sha256_text("".join(f"{a} {u}\n" for a, u in fa)))
        if full:
            nodes_a, nodes_u = sorted(Ga.nodes()), sorted(Gu.nodes())
            Fa = new.fingerprint_cached(Ga, nodes_a, pair / "G1.edgelist", False, "G1")
            Fu = new.fingerprint_cached(Gu, nodes_u, pair / "G2.edgelist", False, "G2")
            mo = timed("old match (embedded copy, full CSLS matrix)", _EmbeddedOld.match,
                       Fa, nodes_a, Fu, nodes_u, Ga, Gu, params["n_anch"], params["m"],
                       DEFAULTS["csls_k"], False)
            g5_row(tag, "C", "C0", "candidate sets sha256 == old code's",
                   new.candidates_sha256(mo["candidates"]), c0.get("candidates_sha256"))
            g5_row(tag, "C", "C0", "anchor list == old code's (sha256)",
                   sha256_text("".join(f"{a} {u}\n" for a, u in mo["anchors"])),
                   sha256_file(c0["anchors_path"]))
            timed("K1/K2 G1", _k1_k2, tag, "G1", Ga, nodes_a, Fa)
            timed("K1/K2 G2", _k1_k2, tag, "G2", Gu, nodes_u, Fu)
        g5_row(tag, "C", "C0", "candidate recall (not in the record)", None,
               c0.get("candidate_recall"), info=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def g5_side_b(case, args) -> None:
    import torch
    from provenance import sha256_file
    tag, ds, full = case["name"], case["dataset"], case["full"]
    pair = REPO_ROOT / case["pair"]
    rb = _record(case["b_record"])
    g5_row(tag, "B", "record", "B record kind, arm, gae seed",
           ("adv_gd_w_control", "B", 0), (rb.get("kind"), rb.get("arm"), rb.get("gae_seed")))
    _check_inputs(tag, "B", pair, rb)
    if args.device == "cuda" and not torch.cuda.is_available():
        g5_row(tag, "B", "setup", "torch.cuda.is_available() (--device cuda)", True, False)
        return
    if torch.cuda.is_available():
        g5_row(tag, "B", "setup", "CUDA device (records: RTX 6000 Ada)",
               (rb.get("env") or {}).get("cuda", {}).get("device"),
               torch.cuda.get_device_name(0), info=True)
    import w_control
    params = DATASETS[ds]
    loaded = timed(f"load_pair {pair.name}", load_pair, pair)
    Ga, Gu, _, _ = loaded
    emb = timed("load_cached_embeddings", w_control.load_cached_embeddings, pair, Ga, Gu,
                params["dim"], 0, w_control.GAE_EPOCHS, True)
    tmp = Path(tempfile.mkdtemp(prefix="g5_k15_b_"))
    want = rb["metrics"]
    keys = ["z1_sha256", "z2_sha256", "seed_anchors_found", "seed_anchors_correct",
            "anchors_found", "anchors_correct"] + (
        ["mapped", "correct", "chi", "gamma", "ignited"] if full else [])
    # The default path always propagates (hours on gplus), so it runs on HepTh only.
    paths = ([("default", {})] if full else []) + [
        ("B0", {"ablation_row": "B0", "phases": "123" if full else "12",
                "loaded": loaded, "embeddings": emb})]
    try:
        for path, kw in paths:
            out = timed(f"w_control.run arm B, {path} path", w_control.run, pair, ds, "B",
                        record=False, out_dir=tmp / path,
                        allow_incomplete=case["allow_incomplete"], device=args.device,
                        **kw)
            for k in keys:
                g5_row(tag, "B", path, k, want.get(k), out.get(k))
            g5_row(tag, "B", path, "seed file sha256 == record's output",
                   _output_sha(rb, "seed_anchors_"), sha256_file(out["seed_path"]))
            g5_row(tag, "B", path, "refine_scored == record's", rb.get("refine_scored"),
                   out.get("refine_scored"))
            g5_row(tag, "B", path, "refine_history (mean cosines) == record's",
                   rb.get("refine_history"), out.get("refine_history"), info=True)
            if full:
                g5_row(tag, "B", path, "mapping sha256 == record's output",
                       _output_sha(rb, "out_mapping_"), sha256_file(out["mapping_path"]))
            else:
                g5_row(tag, "B", path, "no propagation (--phases 12)", True,
                       "mapping_path" not in out and out.get("chi") is None)
            g5_row(tag, "B", path, "hash rule verdict", None, out.get("hash_verdict"),
                   info=True)
        g5_row(tag, "B", "B0", "result file named by the row", True,
               (tmp / "B0" / f"{w_control.KIND_ABLATION}_result_B0_phases"
                             f"{'123' if full else '12'}.json").exists())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def g5_default(args) -> None:
    import traceback
    cases = (list(enumerate(G5_CASES)) if args.task_id is None
             else [(args.task_id, G5_CASES[args.task_id])])
    for i, case in cases:
        say(f"\n=== G5 K15 case {i}: {case['name']}  side {args.side} ===")
        try:
            (g5_side_c if args.side == "C" else g5_side_b)(case, args)
        except Exception as exc:
            traceback.print_exc()
            g5_row(case["name"], args.side, "setup", "ran to the end", None,
                   f"{type(exc).__name__}: {exc}", ok=False)
    w = [max(len(str(r[k])) for r in G5_TABLE + [("case", "side", "path", "quantity",
                                                   "expected", "got", "result")])
         for k in range(7)]
    print("\nG5 K15: default path of the new code against the existing records")
    for r in [("case", "side", "path", "quantity", "expected", "got", "result")] + G5_TABLE:
        print("  ".join(str(c).ljust(n) for c, n in zip(r, w)))
    n = {k: sum(r[6] == k for r in G5_TABLE) for k in ("PASS", "FAIL", "INFO")}
    print(f"{n['PASS']} PASS, {n['FAIL']} FAIL, {n['INFO']} INFO -> "
          f"{'K15 FAIL' if n['FAIL'] else 'K15 PASS'}", flush=True)


# ---------------------------------------------------------------------------------------
# G7: the feature-subset rows of scripts/g5_ablation_driver.py, on synthetic inputs
# ---------------------------------------------------------------------------------------

def g7_synthetic(args) -> None:
    import contextlib
    import io
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import g5_ablation_driver as drv
    import g5_seed_files
    import w_control
    from adv_gd import load_pair as adv_load_pair
    from provenance import sha256_text
    F = list(new.FEATURES)

    say("\n=== G7: row names ===")
    check("F100010 -> degree, pagerank",
          drv.feature_row_features("F100010") == ["degree", "pagerank"])
    check("F111111 -> all six, FEATURES order", drv.feature_row_features("F111111") == F)
    accepted = []
    for row in ("F100000", "F000001", "F000000", "F11111", "F1111111", "F11a111",
                "F11 111", "C111111", "f111111", "F"):
        try:
            drv.feature_row_features(row)
            accepted.append(row)
        except ValueError:
            pass
    check("single-feature, empty and malformed rows raise ValueError", not accepted,
          f"accepted {accepted}" if accepted else "")
    rows = drv.feature_subset_rows()
    check("57 F rows, all distinct, all parse",
          len(rows) == 57 and len(set(rows)) == 57
          and all(len(drv.feature_row_features(r)) == r.count("1") for r in rows))
    check("order: number of features descending, then mask descending",
          rows == sorted(rows, key=lambda r: (r.count("1"), r), reverse=True))
    check("first and last rows", rows[:8] == ["F111111", "F111110", "F111101", "F111011",
                                              "F110111", "F101111", "F011111", "F111100"]
          and rows[-1] == "F000011", f"{rows[:8]} ... {rows[-1]}")
    check("sizes 6/5/4/3/2 give 1/6/15/20/15 rows",
          [len(drv.feature_subset_rows({k})) for k in (6, 5, 4, 3, 2)] == [1, 6, 15, 20, 15])

    say("\n=== G7: F row -> composite_centrality.run kwargs ===")
    check("F111111: features == all six (C0: features None, the same columns)",
          drv.c_row_kwargs("F111111", "hepth") == {"features": F}
          and new.feature_columns(F) == new.feature_columns(None))
    for c, drop in drv.FEATURE_ROWS.items():
        mask = "".join("0" if f == drop else "1" for f in F)
        check(f"F{mask} kwargs == {c} kwargs",
              drv.c_row_kwargs("F" + mask, "hepth") == drv.c_row_kwargs(c, "hepth"))
    check("row_desc of existing rows == C_DESC / B_DESC",
          all(drv.row_desc("C", r) == d for r, d in drv.C_DESC.items())
          and all(drv.row_desc("B", r) == d for r, d in drv.B_DESC.items()))

    say("\n=== G7: driver flags ===")
    common = ["--plan", "--betas", "0.1", "--pair-seeds", "0"]

    def plan_rows(argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            drv.main(argv + common)
        return buf.getvalue().splitlines()[0].split(", rows ")[1].split(", phases")[0].split()

    check("--feature-subsets all -> the 57 rows in order",
          plan_rows(["--side", "C", "--stage", "2", "--feature-subsets", "all"]) == rows)
    check("--rows C0 C1 --feature-subsets 6 5 -> C0 C1 then the 7 rows",
          plan_rows(["--side", "C", "--stage", "2", "--rows", "C0", "C1",
                     "--feature-subsets", "6", "5"]) == ["C0", "C1"] + rows[:7])
    check("side B: --rows F111111 B0", plan_rows(["--side", "B", "--stage", "2", "--rows",
                                                  "F111111", "B0"]) == ["F111111", "B0"])
    check("default rows unchanged (C stage 1: C0-C13, B stage 2: B1-B8)",
          plan_rows(["--side", "C", "--stage", "1"]) == [f"C{i}" for i in range(14)]
          and plan_rows(["--side", "B", "--stage", "2"]) == [f"B{i}" for i in range(1, 9)])
    not_refused = []
    for argv in (["--rows", "F100000"], ["--rows", "F1111"], ["--feature-subsets", "1"],
                 ["--feature-subsets", "all", "6"], ["--feature-subsets", "x"],
                 ["--rows", "F111111", "--feature-subsets", "6"], ["--rows", "C99"]):
        try:
            with contextlib.redirect_stderr(io.StringIO()), \
                    contextlib.redirect_stdout(io.StringIO()):
                drv.main(["--side", "C", "--stage", "2"] + argv + common)
            not_refused.append(argv)
        except SystemExit as exc:
            if exc.code != 2:
                not_refused.append(argv)
    check("bad rows / sizes / duplicate F rows are refused (exit 2)", not not_refused,
          f"not refused: {not_refused}" if not_refused else "")
    a5 = drv.make_parser().parse_args(["--side", "B", "--stage", "2"])
    a7 = drv.make_parser().parse_args(["--side", "C", "--stage", "2", "--entry", "G7"])
    cell = {"pair": Path("runs/sweep_nominal/cit-HepTh_b10_s0"), "beta": 0.1,
            "pair_seed": 0, "task_id": 0}
    check("default --entry: note byte-identical to the G5 format (B4, with the GT flag)",
          drv._note(a5, cell, "B4", drv.B_DESC["B4"]) ==
          "G5 stage 2 row B4: 50% of the correct seeds and all wrong seeds; GROUND-TRUTH "
          "CONTROL (seeds built from the ground truth); pair cit-HepTh_b10_s0, nominal "
          "beta 0.1, pair seed 0, driver task 0")
    check("--entry G7: note names G7 and the features",
          drv._note(a7, cell, "F100010", drv.row_desc("C", "F100010")) ==
          "G7 stage 2 row F100010: features degree, pagerank; pair cit-HepTh_b10_s0, "
          "nominal beta 0.1, pair seed 0, driver task 0")

    say("\n=== G7: synthetic pair ===")
    rng = np.random.default_rng(0)
    G = nx.relabel_nodes(nx.powerlaw_cluster_graph(1500, 4, 0.5, seed=1), str)
    Gu_, truth = perturbed_copy(G, rng)
    tmp = Path(tempfile.mkdtemp(prefix="g7_check_"))
    try:
        pair = tmp / "synthetic_b10_s0"
        pair.mkdir()
        nx.write_edgelist(G, pair / "G1.edgelist", data=False)
        nx.write_edgelist(Gu_, pair / "G2.edgelist", data=False)
        (pair / "mapping.txt").write_text("".join(f"{a} {u}\n" for a, u in truth.items()))
        (pair / "stats.json").write_text(json.dumps({"beta": 0.1,
                                                     "matchable_nodes": len(truth)}))
        loaded = adv_load_pair(pair)
        Ga, Gu, _, _ = loaded
        test_rows = ("C0", "C1", "C5", "F111111", "F011111", "F111101", "F100010")
        outs = {}
        for row in test_rows:
            outs[row] = timed(f"run {row}", new.run, pair, "hepth", phases="123",
                              record=False, verbose=False, loaded=loaded,
                              ablation_row=row, out_dir=tmp / row,
                              **drv.c_row_kwargs(row, "hepth"))

        def text(out, key):
            return Path(out[key]).read_text()
        for a, b in (("F111111", "C0"), ("F011111", "C1"), ("F111101", "C5")):
            oa, ob = outs[a], outs[b]
            check(f"{a} == {b}: anchors, candidate sets, chi, mapping, features",
                  text(oa, "anchors_path") == text(ob, "anchors_path")
                  and oa["candidates_sha256"] == ob["candidates_sha256"]
                  and oa["chi"] == ob["chi"]
                  and text(oa, "mapping_path") == text(ob, "mapping_path")
                  and oa["ablation"]["features"] == ob["ablation"]["features"],
                  f"anchors {oa['anchors_correct']}/{oa['anchors_found']} chi {oa['chi']}")
        check("F100010 differs from C0 (the subset is used)",
              text(outs["F100010"], "anchors_path") != text(outs["C0"], "anchors_path"),
              f"anchors {outs['F100010']['anchors_correct']}/"
              f"{outs['F100010']['anchors_found']}")
        check("result files named by the row",
              all((tmp / r / f"{new.KIND_ABLATION}_{r}_phases123_result.json").exists()
                  for r in test_rows))

        f_rows = {r: drv.feature_row_features(r) for r in test_rows if r.startswith("F")}
        paths = g5_seed_files.write_feature_seed_files(pair, "hepth", f_rows,
                                                       loaded=loaded, verbose=False)
        check("seed files in <pair>/g7_seeds/F<mask>.txt",
              all(p == pair / "g7_seeds" / f"{r}.txt" for r, p in paths.items()))
        for r, p in paths.items():
            seeds, meta = w_control.read_seed_file(p)
            check(f"seed file {r} == C-side anchor list of {r}; meta: no ground truth",
                  p.read_text() == text(outs[r], "anchors_path")
                  and meta["uses_ground_truth"] is False and meta["features"] == f_rows[r]
                  and meta["n_kept"] == len(seeds) == outs[r]["anchors_found"])
        b0 = w_control.composite_seed_pairs(Ga, Gu, DATASETS["hepth"]["n_anch"],
                                            DEFAULTS["csls_k"], False, pair=pair)
        check("seed file F111111 == B0's seeds (composite_seed_pairs default)",
              paths["F111111"].read_text() == "".join(f"{a} {u}\n" for a, u in b0)
              and sha256_text(paths["F111111"].read_text())
              == json.loads(Path(str(paths["F111111"]) + ".meta.json").read_text())["sha256"])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            g5_seed_files.write_feature_seed_files(pair, "hepth", f_rows, loaded=loaded)
        check("second call reuses every seed file",
              err.getvalue().count("reusing") == len(f_rows)
              and "wrote" not in err.getvalue())
        paths["F100010"].write_text("x y\n")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            g5_seed_files.write_feature_seed_files(pair, "hepth", f_rows, loaded=loaded)
        check("a changed seed file is rewritten, the others reused",
              err.getvalue().count("wrote") == 1 and err.getvalue().count("reusing")
              == len(f_rows) - 1
              and paths["F100010"].read_text() == text(outs["F100010"], "anchors_path"))
        cache = sorted(p.name for p in pair.glob("composite_fingerprint*"))
        check("fingerprint cache: only the full G1/G2 files (subsets are columns of it)",
              all(n.split(".")[0] in ("composite_fingerprint_G1", "composite_fingerprint_G2")
                  for n in cache), f"{cache}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", type=str)
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--csls-k", type=int, default=DEFAULTS["csls_k"])
    ap.add_argument("--old", type=str, default=None,
                    help="Path to the old composite_centrality.py (default: embedded copy).")
    ap.add_argument("--record", type=str, default=None,
                    help="ours_composite_centrality run_id on this pair to check "
                         "anchors_found/anchors_correct against.")
    ap.add_argument("--ref-anchors", type=str, default=None,
                    help='"<a> <u>" per line anchor file to compare with (arm-B seeds).')
    ap.add_argument("--new-only", action="store_true",
                    help="Time the new path only (no old code, no comparisons).")
    ap.add_argument("--skip-features", action="store_true",
                    help="Skip the per-feature nx.clustering / ego_graph comparison.")
    ap.add_argument("--skip-cache", action="store_true",
                    help="Do not read or write composite_fingerprint_G*.npz.")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--records", nargs=2, metavar=("OLD_RUN_ID", "NEW_RUN_ID"))
    ap.add_argument("--g7-synthetic", action="store_true",
                    help="G7 feature-subset rows of g5_ablation_driver.py (CPU, synthetic).")
    g = ap.add_argument_group("G5 K15 (--g5-default)")
    g.add_argument("--g5-default", action="store_true",
                   help="Default path of the G5 code against the existing C and B "
                        "records on the pairs of G5_CASES.")
    g.add_argument("--side", choices=("C", "B"), default="C",
                   help="C: composite_centrality (CPU). B: w_control arm B (GPU).")
    g.add_argument("--task-id", type=int, default=None,
                   help=f"Run case N of G5_CASES only (0-{len(G5_CASES) - 1}); "
                        "default all.")
    g.add_argument("--device", default=None, choices=("cuda", "cpu"),
                   help="Side B: cuda fails the check when torch sees no CUDA.")
    args = ap.parse_args(argv)
    if args.task_id is not None and not 0 <= args.task_id < len(G5_CASES):
        ap.error(f"--task-id must be in [0, {len(G5_CASES)})")

    import torch
    say(f"torch {torch.__version__} threads {torch.get_num_threads()}  "
        f"networkx {nx.__version__}  numpy {np.__version__}")

    if args.g5_default:
        g5_default(args)
    elif args.g7_synthetic:
        g7_synthetic(args)
    elif args.records:
        compare_records(*args.records)
    elif args.synthetic:
        synthetic(args, load_old(args.old))
    elif args.pair and args.dataset:
        pair = Path(args.pair)
        pair = pair if pair.is_absolute() else REPO_ROOT / pair
        if not (pair / "G1.edgelist").exists():
            say(f"no G1.edgelist in {pair}")
            return 2
        old = None if args.new_only else load_old(args.old)
        params = DATASETS[args.dataset]
        Ga, Gu, truth, stats = timed("load_pair", load_pair, pair)
        say(f"pair {pair.name}: G1 {Ga.number_of_nodes():,}n {Ga.number_of_edges():,}e  "
            f"G2 {Gu.number_of_nodes():,}n {Gu.number_of_edges():,}e  "
            f"n_anch {params['n_anch']}  m {params['m']}")
        rec = None
        if args.record:
            rec = json.loads((RECORDS_DIR / args.record / "record.json").read_text())
            from provenance import sha256_file
            ins = {Path(i["path"]).name: i["sha256"] for i in rec["inputs"]}
            for f in ("G1.edgelist", "G2.edgelist", "mapping.txt"):
                check(f"{f} sha256 == record {args.record}'s", sha256_file(pair / f) == ins.get(f))
        mn, score = run_pair_check(Ga, Gu, sorted(Ga.nodes()), sorted(Gu.nodes()),
                                   params["n_anch"], params["m"], args.csls_k, old,
                                   pair=pair, new_only=args.new_only,
                                   features=not args.skip_features,
                                   cache=not args.skip_cache, truth=truth)
        if rec:
            for k in ("anchors_found", "anchors_correct"):
                want = rec["metrics"][k]
                got = score["found" if k == "anchors_found" else "correct"]
                check(f"{k} {got} == record's {want}", got == want)
        if args.ref_anchors:
            ref = [tuple(line.split()) for line in Path(args.ref_anchors).read_text().splitlines()
                   if line.strip()]
            check(f"anchors == {Path(args.ref_anchors).name} (same order)",
                  ref == [tuple(p) for p in mn["anchors"]],
                  f"{len(ref)} in file, {len(mn['anchors'])} computed")
    else:
        ap.error("give --pair and --dataset, or --synthetic, or --records")

    say("\ntimings:")
    for label, dt in TIMES:
        say(f"  {dt:10.1f}s  {label}")
    if FAILS:
        say(f"\nFAILED ({len(FAILS)}): " + "; ".join(FAILS))
        return 1
    say("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
