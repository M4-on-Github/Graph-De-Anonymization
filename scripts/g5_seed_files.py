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

    python3 scripts/g5_seed_files.py --pair runs/sweep_nominal/cit-HepTh_b10_s0 \\
        --dataset hepth [--rows B3 B4] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "baselines"))
sys.path.insert(0, str(REPO_ROOT / "src" / "adv_gd"))

import numpy as np  # noqa: E402

from adv_gd import DATASETS, load_pair  # noqa: E402
from alignment import DEFAULTS  # noqa: E402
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--rows", nargs="+", choices=sorted(SEED_ROWS),
                    default=sorted(SEED_ROWS))
    ap.add_argument("--out-dir", default=None,
                    help="Default: <pair>/g5_seeds.")
    args = ap.parse_args(argv)
    pair = Path(args.pair)
    pair = pair if pair.is_absolute() else REPO_ROOT / pair
    for row, path in write_seed_files(pair, args.dataset, args.rows,
                                      args.out_dir).items():
        print(f"{row} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
