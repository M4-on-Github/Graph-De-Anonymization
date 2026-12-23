#!/usr/bin/env python3
"""G5 (overleaf_writeups/exp_G5.tex, K11): the seed files of rows B3 to B6.

Source: the seeds of pipeline B on the pair, i.e. the composite_centrality anchors
(`w_control.composite_seed_pairs`, the call arm B and row B0 make), in their order.

    B3  a random 10% of the seeds                       no ground truth
    B4  50% of the correct seeds and every wrong seed   ground truth (control)
    B5  25% of the correct seeds and every wrong seed   ground truth (control)
    B6  10% of the correct seeds and every wrong seed   ground truth (control)

The random choices use numpy's default_rng(0): B3 keeps the first round(0.1 n) of
one permutation of the n seeds; B4 to B6 keep the first round(q c) of one
permutation of the c correct seeds, so B6's kept seeds are a subset of B5's and
B5's of B4's. round is half up, at least 1 when there is anything to keep. Every
file keeps the source order of the pairs it holds.

Each FILE comes with FILE.meta.json (w_control.SEED_META_SUFFIX) holding
`uses_ground_truth`, which w_control.py requires and records as
w0_uses_ground_truth, the rule, the share, the counts and the sha256 of the source
seed list (equal to the sha256 of row B0's seed_anchors file). A file whose
content and key fields are already those it would write is left as it is, so
tasks that share a pair do not rewrite each other's files.

G7 (feature subsets): `write_feature_seed_files` writes <pair>/g7_seeds/F<mask>.txt,
the whole composite_centrality anchor list of that feature subset
(`w_control.composite_seed_pairs(..., features=...)`, the B0 call with fewer
columns), with a FILE.meta.json (uses_ground_truth false) and the same reuse rule.
F111111's list is B0's seeds.

G9 (controlled starts, K18): `write_start_seed_files` writes <pair>/g9_seeds/
T_k{k}_m{m}_d{d}.txt for the (k, m) of START_GRID and draws d. P is the arm C seed
set (`w_control.oracle_seed_pairs`: the true pairs with both ends in the two
top-N_anch degree pools). With numpy's default_rng(d), in this order: one
permutation of P is C_d; 500 distinct free pool nodes of G^a, then 500 of G^u
(free: not an end of the first 200 pairs of C_d), paired in order, are W_d; a
pair of W_d that is a true pair swaps its G^u end with the next position (one
pass, in order). The file of (k, m, d) holds the first k pairs of C_d, then the
first m of W_d, so the starts of one draw are nested over k and over m. Every
file uses the ground truth. `--check-start-grid` builds the 69 files of one pair
into --out-dir (default: a temporary directory) and checks them; CPU only, no
record.

    python3 scripts/g5_seed_files.py --pair runs/sweep_nominal/cit-HepTh_b10_s0 \\
        --dataset hepth [--rows B3 B4] [--out-dir DIR] [--check-start-grid]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "baselines"))
sys.path.insert(0, str(REPO_ROOT / "src" / "adv_gd"))

import numpy as np  # noqa: E402

from adv_gd import DATASETS, load_pair  # noqa: E402
from alignment import DEFAULTS, top_degree  # noqa: E402
from provenance import git_state, sha256_file, sha256_text  # noqa: E402
import w_control  # noqa: E402

SEED_ROWS = {
    "B3": {"rule": "random_share_of_seeds", "share": 0.10, "uses_ground_truth": False},
    "B4": {"rule": "share_of_correct_seeds_plus_all_wrong", "share": 0.50,
           "uses_ground_truth": True},
    "B5": {"rule": "share_of_correct_seeds_plus_all_wrong", "share": 0.25,
           "uses_ground_truth": True},
    "B6": {"rule": "share_of_correct_seeds_plus_all_wrong", "share": 0.10,
           "uses_ground_truth": True},
}
RNG_SEED = 0
# Fields that decide a file's content; an existing file is reused only if they match.
KEY_FIELDS = ("row", "rule", "share", "rng_seed", "uses_ground_truth",
              "source_sha256", "n_kept")
# The same for the G7 feature-subset seed files (write_feature_seed_files).
FEATURE_KEY_FIELDS = ("row", "rule", "features", "uses_ground_truth", "n_kept",
                      "sha256", "n_anch", "csls_k", "inputs_sha256")
# G9 (K18): the grid of controlled starts, (k correct pairs, m wrong pairs).
START_GRID = tuple((k, m) for k in (0, 2, 5, 10, 20, 50, 100, 200)
                   for m in (0, 50, 500) if k or m)
START_DRAWS = (0, 1, 2)
START_PROTECT = max(k for k, _ in START_GRID)   # W_d avoids the first 200 of C_d
START_RULE = "first_k_of_C_d_plus_first_m_of_W_d"
START_KEY_FIELDS = ("row", "rule", "k", "m", "d", "rng_seed", "protected",
                    "uses_ground_truth", "n_kept", "sha256", "C_sha256", "W_sha256",
                    "n_anch", "inputs_sha256")
START_ROW = re.compile(r"T_k(\d+)_m(\d+)_d(\d+)")


def _count(share: float, n: int) -> int:
    return min(n, max(1, int(math.floor(share * n + 0.5)))) if n else 0


def select(seeds: list, truth: dict, row: str) -> tuple:
    """(kept pairs in source order, counts) for one of SEED_ROWS."""
    spec = SEED_ROWS[row]
    if not spec["uses_ground_truth"]:
        k = _count(spec["share"], len(seeds))
        keep = set(np.random.default_rng(RNG_SEED).permutation(len(seeds))[:k].tolist())
        kept = [p for i, p in enumerate(seeds) if i in keep]
        return kept, {"n_kept": len(kept)}
    correct = [i for i, (a, u) in enumerate(seeds) if truth.get(a) == u]
    k = _count(spec["share"], len(correct))
    perm = np.random.default_rng(RNG_SEED).permutation(len(correct))
    keep = {correct[j] for j in perm[:k].tolist()}
    is_correct = set(correct)
    kept = [p for i, p in enumerate(seeds) if i not in is_correct or i in keep]
    return kept, {"n_source_correct": len(correct), "n_kept_correct": k,
                  "n_kept_wrong": len(seeds) - len(correct), "n_kept": len(kept)}


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_seed_files(pair: Path, dataset: str, rows, out_dir: Path | None = None,
                     loaded: tuple | None = None, seeds: list | None = None,
                     verbose: bool = True) -> dict:
    """Write (or reuse) the seed files of `rows`; returns {row: path}.

    `loaded` is load_pair(pair)'s tuple; `seeds` the source seed list if the
    caller already has it (it must be w_control.composite_seed_pairs' list)."""
    pair = Path(pair)
    out_dir = Path(out_dir) if out_dir is not None else pair / "g5_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    Ga, Gu, truth, _ = load_pair(pair) if loaded is None else loaded
    n_anch, csls_k = DATASETS[dataset]["n_anch"], DEFAULTS["csls_k"]
    if seeds is None:
        seeds = w_control.composite_seed_pairs(Ga, Gu, n_anch, csls_k, verbose,
                                               pair=pair)
    source_text = "".join(f"{a} {u}\n" for a, u in seeds)
    git = git_state()[0]
    paths = {}
    for row in rows:
        kept, counts = select(seeds, truth, row)
        text = "".join(f"{a} {u}\n" for a, u in kept)
        spec = SEED_ROWS[row]
        meta = {
            "kind": "g5_seed_file", "row": row, "rule": spec["rule"],
            "share": spec["share"], "rng_seed": RNG_SEED,
            "uses_ground_truth": spec["uses_ground_truth"],
            "source": "w_control.composite_seed_pairs (arm B / row B0 seeds: "
                      "composite_centrality anchors)",
            "source_sha256": sha256_text(source_text), "n_source": len(seeds),
            **counts, "sha256": sha256_text(text),
            "pair": pair.name, "pair_dir": str(pair), "dataset": dataset,
            "n_anch": n_anch, "csls_k": csls_k,
            "inputs_sha256": {f: sha256_file(pair / f)
                              for f in ("G1.edgelist", "G2.edgelist", "mapping.txt")},
            "script": "scripts/g5_seed_files.py",
            "git": git["head"] + ("+dirty" if git["dirty"] else ""),
        }
        path = out_dir / f"{row}.txt"
        meta_path = Path(str(path) + w_control.SEED_META_SUFFIX)
        old = None
        if path.exists() and meta_path.exists():
            try:
                old = json.loads(meta_path.read_text())
            except ValueError:
                old = None
        if (old is not None and path.read_text() == text
                and all(old.get(k) == meta[k] for k in KEY_FIELDS)):
            if verbose:
                print(f"  seed file {row}: reusing {path} ({len(kept)} pairs)",
                      file=sys.stderr)
        else:
            _write_atomic(path, text)
            _write_atomic(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")
            if verbose:
                print(f"  seed file {row}: wrote {path} ({len(kept)} of "
                      f"{len(seeds)} pairs, ground truth used: "
                      f"{spec['uses_ground_truth']})", file=sys.stderr)
        paths[row] = path
    return paths


def write_feature_seed_files(pair: Path, dataset: str, subsets: dict,
                             out_dir: Path | None = None, loaded: tuple | None = None,
                             verbose: bool = True) -> dict:
    """G7: write (or reuse) one seed file per {row: features}; returns {row: path}.

    The file of row F<mask> holds composite_seed_pairs(..., features=...) in its
    order: arm B's seeds computed from those columns of the pair's cached
    fingerprint (no ground truth). Default `out_dir`: <pair>/g7_seeds."""
    pair = Path(pair)
    out_dir = Path(out_dir) if out_dir is not None else pair / "g7_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    Ga, Gu, _, _ = load_pair(pair) if loaded is None else loaded
    n_anch, csls_k = DATASETS[dataset]["n_anch"], DEFAULTS["csls_k"]
    inputs = {f: sha256_file(pair / f) for f in ("G1.edgelist", "G2.edgelist",
                                                  "mapping.txt")}
    git = git_state()[0]
    paths = {}
    for row, features in subsets.items():
        seeds = w_control.composite_seed_pairs(Ga, Gu, n_anch, csls_k, False,
                                               pair=pair, features=list(features))
        text = "".join(f"{a} {u}\n" for a, u in seeds)
        meta = {
            "kind": "g7_seed_file", "row": row,
            "rule": "composite_anchors_of_feature_subset",
            "features": list(features), "uses_ground_truth": False,
            "source": "w_control.composite_seed_pairs(..., features=...) (arm B "
                      "seeds from these columns of the composite fingerprint)",
            "n_kept": len(seeds), "sha256": sha256_text(text),
            "pair": pair.name, "pair_dir": str(pair), "dataset": dataset,
            "n_anch": n_anch, "csls_k": csls_k, "inputs_sha256": inputs,
            "script": "scripts/g5_seed_files.py",
            "git": git["head"] + ("+dirty" if git["dirty"] else ""),
        }
        path = out_dir / f"{row}.txt"
        meta_path = Path(str(path) + w_control.SEED_META_SUFFIX)
        old = None
        if path.exists() and meta_path.exists():
            try:
                old = json.loads(meta_path.read_text())
            except ValueError:
                old = None
        if (old is not None and path.read_text() == text
                and all(old.get(k) == meta[k] for k in FEATURE_KEY_FIELDS)):
            if verbose:
                print(f"  seed file {row}: reusing {path} ({len(seeds)} pairs)",
                      file=sys.stderr)
        else:
            _write_atomic(path, text)
            _write_atomic(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")
            if verbose:
                print(f"  seed file {row}: wrote {path} ({len(seeds)} pairs, features "
                      f"{', '.join(features)}, ground truth used: False)",
                      file=sys.stderr)
        paths[row] = path
    return paths


def start_rows(draws=START_DRAWS) -> dict:
    """G9: {row name: (k, m, d)} of the grid, by draw, then k, then m."""
    return {f"T_k{k}_m{m}_d{d}": (k, m, d) for d in draws for k, m in START_GRID}


def start_row_cell(row: str) -> tuple:
    """G9: (k, m, d) of row T_k{k}_m{m}_d{d}; ValueError if (k, m) is off the grid."""
    hit = START_ROW.fullmatch(row)
    if not hit or (int(hit[1]), int(hit[2])) not in START_GRID:
        raise ValueError(f"row {row!r} is not a start row T_k<k>_m<m>_d<d> with "
                         f"(k, m) in {list(START_GRID)}")
    return int(hit[1]), int(hit[2]), int(hit[3])


def start_lists(Ga, Gu, truth: dict, n_anch: int, d: int) -> dict:
    """G9: P, C_d, W_d and the pools and free sets of one (pair, draw d)."""
    nodes_a, nodes_u = sorted(Ga.nodes()), sorted(Gu.nodes())
    P = w_control.oracle_seed_pairs(Ga, Gu, nodes_a, nodes_u, truth, n_anch)
    pool_a = [nodes_a[i] for i in top_degree(Ga, nodes_a, n_anch)]
    pool_u = [nodes_u[j] for j in top_degree(Gu, nodes_u, n_anch)]
    rng = np.random.default_rng(d)
    C = [P[i] for i in rng.permutation(len(P)).tolist()]
    if len(C) < START_PROTECT:
        raise ValueError(f"P has {len(C)} pairs, fewer than k = {START_PROTECT}")
    ends_a = {a for a, _ in C[:START_PROTECT]}
    ends_u = {u for _, u in C[:START_PROTECT]}
    free_a = [a for a in pool_a if a not in ends_a]
    free_u = [u for u in pool_u if u not in ends_u]
    n_w = max(m for _, m in START_GRID)
    A = [free_a[i] for i in rng.permutation(len(free_a))[:n_w].tolist()]
    U = [free_u[i] for i in rng.permutation(len(free_u))[:n_w].tolist()]
    if len(A) < n_w or len(U) < n_w:
        raise ValueError(f"free sets of {len(free_a)} and {len(free_u)} nodes, "
                         f"fewer than {n_w}")
    repaired = 0
    for i in range(n_w):
        if truth.get(A[i]) == U[i]:
            j = (i + 1) % n_w
            U[i], U[j] = U[j], U[i]
            repaired += 1
    W = list(zip(A, U))
    if any(truth.get(a) == u for a, u in W):
        raise ValueError("a wrong pair is still a true pair after the repair pass "
                         "(the ground truth is not one-to-one)")
    return {"P": P, "C": C, "W": W, "pool_a": pool_a, "pool_u": pool_u,
            "free_a": free_a, "free_u": free_u, "repaired": repaired}


def _pairs_text(pairs) -> str:
    return "".join(f"{a} {u}\n" for a, u in pairs)


def write_start_seed_files(pair: Path, dataset: str, cells: dict,
                           out_dir: Path | None = None, loaded: tuple | None = None,
                           verbose: bool = True) -> dict:
    """G9: write (or reuse) one seed file per {row: (k, m, d)}; returns {row: path}.

    C_d and W_d are built once per draw (`start_lists`). Default `out_dir`:
    <pair>/g9_seeds."""
    pair = Path(pair)
    out_dir = Path(out_dir) if out_dir is not None else pair / "g9_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    Ga, Gu, truth, _ = load_pair(pair) if loaded is None else loaded
    n_anch = DATASETS[dataset]["n_anch"]
    inputs = {f: sha256_file(pair / f) for f in ("G1.edgelist", "G2.edgelist",
                                                  "mapping.txt")}
    lists = {d: start_lists(Ga, Gu, truth, n_anch, d)
             for d in sorted({d for _, _, d in cells.values()})}
    git = git_state()[0]
    paths = {}
    for row, (k, m, d) in cells.items():
        L = lists[d]
        text = _pairs_text(L["C"][:k] + L["W"][:m])
        meta = {
            "kind": "g9_start_seed_file", "row": row, "rule": START_RULE,
            "k": k, "m": m, "d": d, "rng_seed": d, "protected": START_PROTECT,
            "uses_ground_truth": True,
            "source": "P = w_control.oracle_seed_pairs (arm C seed set); pools = "
                      "alignment.top_degree(N_anch); C_d, W_d as in the module "
                      "docstring (scripts/g5_seed_files.py)",
            "wrong_pair_repair": "a true pair at position i of W_d swaps its G^u end "
                                 "with position i+1 mod |W_d|, one pass in order",
            "n_P": len(L["P"]), "n_pool_a": len(L["pool_a"]),
            "n_pool_u": len(L["pool_u"]), "n_free_a": len(L["free_a"]),
            "n_free_u": len(L["free_u"]), "n_W": len(L["W"]),
            "n_repaired": L["repaired"],
            "P_sha256": sha256_text(_pairs_text(L["P"])),
            "C_sha256": sha256_text(_pairs_text(L["C"])),
            "W_sha256": sha256_text(_pairs_text(L["W"])),
            "n_kept": k + m, "n_kept_correct": k, "n_kept_wrong": m,
            "sha256": sha256_text(text),
            "pair": pair.name, "pair_dir": str(pair), "dataset": dataset,
            "n_anch": n_anch, "inputs_sha256": inputs,
            "script": "scripts/g5_seed_files.py",
            "git": git["head"] + ("+dirty" if git["dirty"] else ""),
        }
        path = out_dir / f"{row}.txt"
        meta_path = Path(str(path) + w_control.SEED_META_SUFFIX)
        old = None
        if path.exists() and meta_path.exists():
            try:
                old = json.loads(meta_path.read_text())
            except ValueError:
                old = None
        if (old is not None and path.read_text() == text
                and all(old.get(f) == meta[f] for f in START_KEY_FIELDS)):
            if verbose:
                print(f"  seed file {row}: reusing {path} ({k + m} pairs)",
                      file=sys.stderr)
        else:
            _write_atomic(path, text)
            _write_atomic(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")
            if verbose:
                print(f"  seed file {row}: wrote {path} ({k} correct + {m} wrong "
                      f"pairs, ground truth used: True)", file=sys.stderr)
        paths[row] = path
    return paths


def check_start_grid(pair: Path, dataset: str, out_dir: Path) -> int:
    """G9 (K18): build the start files of every draw in START_DRAWS twice and
    check them; one PASS/FAIL line per assertion, 1 on any failure."""
    Ga, Gu, truth, _ = loaded = load_pair(pair)
    n_anch = DATASETS[dataset]["n_anch"]
    cells = start_rows()
    a_dir, b_dir = out_dir / "build1", out_dir / "build2"
    paths = write_start_seed_files(pair, dataset, cells, a_dir, loaded, verbose=False)
    lists = {d: start_lists(Ga, Gu, truth, n_anch, d) for d in START_DRAWS}
    files = {row: w_control.read_seed_file(p) for row, p in paths.items()}
    failed = []

    def report(name, bad, detail):
        failed.extend([name] if bad else [])
        print(f"{'FAIL' if bad else 'PASS'}  {name}: {detail}")

    def ends(pairs):
        return [a for a, _ in pairs], [u for _, u in pairs]

    report("69 files", len(files) != 69 or len(cells) != 69,
           f"{len(files)} files for {len(START_GRID)} (k, m) x {len(START_DRAWS)} draws")
    bad = [r for r, (s, _) in files.items()
           if len(s) != sum(cells[r][:2])
           or sum(truth.get(a) == u for a, u in s[:cells[r][0]]) != cells[r][0]]
    report("exactly k true pairs first, k + m pairs in all", bad, f"{len(bad)} bad files "
           f"{bad[:3]}")
    bad = [r for r, (s, _) in files.items()
           if any(truth.get(a) == u for a, u in s[cells[r][0]:])]
    report("the m wrong pairs are not true pairs", bad, f"{len(bad)} bad files {bad[:3]}")
    bad = [r for r, (s, _) in files.items()
           if any(len(set(x)) != len(x) for x in ends(s))]
    report("no node twice on either side", bad, f"{len(bad)} bad files {bad[:3]}")
    pools = {d: (set(L["pool_a"]), set(L["pool_u"])) for d, L in lists.items()}
    bad = [r for r, (s, _) in files.items()
           if not all(a in pools[cells[r][2]][0] and u in pools[cells[r][2]][1]
                      for a, u in s)]
    report("every node inside its top-N_anch degree pool", bad,
           f"{len(bad)} bad files; pools {sorted({len(x) for p in pools.values() for x in p})}")
    full_c = {d: files[f"T_k{START_PROTECT}_m0_d{d}"][0] for d in START_DRAWS}
    full_w = {d: files[f"T_k0_m{max(m for _, m in START_GRID)}_d{d}"][0]
              for d in START_DRAWS}
    bad = [r for r, (s, _) in files.items()
           if s != full_c[cells[r][2]][:cells[r][0]] + full_w[cells[r][2]][:cells[r][1]]]
    report("nested over k and over m inside a draw (file = C_d[:k] + W_d[:m])", bad,
           f"{len(bad)} bad files {bad[:3]}")
    hit = {d: [len(set(x) & set(y)) for x, y in zip(ends(full_w[d]),
                                                    ends(full_c[d]))]
           for d in START_DRAWS}
    report(f"wrong pairs share no node with the first {START_PROTECT} correct pairs",
           any(sum(h) for h in hit.values()), f"shared (G^a, G^u) per draw {hit}")
    bad = [r for r, (s, meta) in files.items()
           if meta.get("uses_ground_truth") is not True
           or (meta.get("k"), meta.get("m"), meta.get("d")) != cells[r]]
    report("meta: uses_ground_truth true, k, m, d of the row name", bad,
           f"{len(bad)} bad files {bad[:3]}")

    write_start_seed_files(pair, dataset, cells, b_dir, loaded, verbose=False)
    before = {p.name: p.read_bytes() for p in sorted(a_dir.iterdir())}
    write_start_seed_files(pair, dataset, cells, a_dir, loaded, verbose=False)
    after = {p.name: p.read_bytes() for p in sorted(a_dir.iterdir())}
    other = {p.name: p.read_bytes() for p in sorted(b_dir.iterdir())}
    report("second build byte-identical (fresh directory; and a rerun in place)",
           not (before == other == after), f"{len(before)} files (seed + meta) compared")

    emb = w_control.load_cached_embeddings(pair, Ga, Gu, DATASETS[dataset]["dim"], 0,
                                           w_control.GAE_EPOCHS, verbose=False)
    arm_c = w_control.oracle_seed_pairs(Ga, Gu, emb[1], emb[3], truth, n_anch)
    bad = [d for d, L in lists.items()
           if L["P"] != arm_c or sorted(L["C"]) != sorted(arm_c)
           or files[f"T_k2_m0_d{d}"][1]["P_sha256"] != sha256_text(_pairs_text(arm_c))]
    report("P = arm C seed set as w_control computes it (cache node lists); C_d a "
           "permutation of it", bad, f"|P| = {len(arm_c)}; bad draws {bad}")
    recorded = []
    prefix = f"seed_anchors_{w_control.KIND}_"
    for f in sorted(pair.glob(prefix + "*.txt")):
        rec_path = w_control.ARCHIVE / f.stem[len(prefix):] / "record.json"
        if not rec_path.exists():
            continue
        rec = json.loads(rec_path.read_text())
        if (rec.get("kind") == w_control.KIND and rec.get("arm") == "C"
                and rec.get("status_exit") == "ok" and rec.get("gae_seed") == 0):
            recorded.append((rec["run_id"], {tuple(line.split()) for line in
                                             f.read_text().splitlines() if line}))
    bad = [rid for rid, s in recorded if s != set(arm_c)]
    report("P = the seed set of the recorded arm C run(s) of this pair",
           not recorded or bad,
           f"{len(recorded)} recorded arm C seed files {[r for r, _ in recorded]}; "
           f"different: {bad}")
    print(f"{'FAIL' if failed else 'PASS'}  all: {len(failed)} failed assertions"
          f"{' ' + str(failed) if failed else ''}; files in {out_dir}")
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--rows", nargs="+", choices=sorted(SEED_ROWS),
                    default=sorted(SEED_ROWS))
    ap.add_argument("--out-dir", default=None,
                    help="Default: <pair>/g5_seeds; with --check-start-grid, a "
                         "temporary directory.")
    ap.add_argument("--check-start-grid", action="store_true",
                    help="G9: build and check the 69 start files of the pair (CPU, "
                         "no record); exit 1 on any failed assertion.")
    args = ap.parse_args(argv)
    pair = Path(args.pair)
    pair = pair if pair.is_absolute() else REPO_ROOT / pair
    if args.check_start_grid:
        if args.out_dir is not None:
            return check_start_grid(pair, args.dataset, Path(args.out_dir))
        with tempfile.TemporaryDirectory() as tmp:
            return check_start_grid(pair, args.dataset, Path(tmp))
    for row, path in write_seed_files(pair, args.dataset, args.rows,
                                      args.out_dir).items():
        print(f"{row} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
