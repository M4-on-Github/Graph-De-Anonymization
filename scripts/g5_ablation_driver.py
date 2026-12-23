#!/usr/bin/env python3
"""G5 component ablations (overleaf_writeups/exp_G5.tex, K14): one task per pair.

A task loads one pair once (and, for pipeline B, its cached Z1/Z2 once) and runs
every row of one side and stage on it, writing one record per row:

    side C  composite_centrality.run(..., ablation_row=ROW)
            kind ours_composite_centrality_ablation           (CPU)
    side B  w_control.run(..., arm "B", ablation_row=ROW)
            kind adv_gd_w_control_ablation                    (GPU, --device cuda)

Stage 1 runs no propagation (--phases 12); stages 2 and 3 do. Default rows:

    C stage 1  C0-C13      C stage 2  C1-C13
    B stage 1  B0, B3-B6   B stage 2  B1-B8
    stage 3    no default: name the rows chosen by the entry's rules with --rows

(B1 and B2 have no stage-1 cell: their anchors are in refine_scored of the
existing B records. C0 and B0 run only in stage 1: they check the new code.)

The rows (Tables G5.S3, G5.S4; each changes one component, the rest is default):

    C0 none        C1-C6 drop one feature (degree, clustering, egonet_size, k_core,
    pagerank, eigenvector)   C7 no z-score   C8 plain cosine   C9 CSLS k=1
    C10 CSLS k=50  C11 forward anchor rule   C12 N_anch halved  C13 N_anch doubled
    B0 none   B1 0 refinement rounds   B2 1 round   B3 random 10% of the seeds
    B4/B5/B6 50/25/10% of the correct seeds + all wrong seeds (GROUND TRUTH,
    controls)   B7 B anchors + C candidates   B8 C anchors + B candidates

The seed files of B3-B6 are made in the task (scripts/g5_seed_files.py, under
<pair>/g5_seeds/) from the same composite seeds B0 uses.

G7 feature-subset rows, both sides, any stage: F<mask>, where <mask> is six 0/1
characters in FEATURES order (degree, clustering, egonet_size, k_core, pagerank,
eigenvector) with at least two 1s (57 rows; e.g. F100010 = degree + pagerank).
Side C runs composite_centrality.run(features=<subset>); side B runs default arm B
seeded with the composite anchors of that subset (no ground truth), from the seed
file <pair>/g7_seeds/F<mask>.txt made in the task. F111111 is C0 / B0 and F011111
is C1 (and so on for C2-C6). --feature-subsets all appends the 57 rows to --rows
in a fixed order: number of features descending, then mask descending
(F111111, F111110, F111101, ..., F011111, F111100, ..., F000011);
--feature-subsets 6 5 keeps those sizes only. --entry G7 puts "G7" in place of
"G5" in the record notes.

G9 controlled-start rows, side B: T_k{k}_m{m}_d{d}, default arm B seeded with the
first k pairs of C_d (true pairs of the arm C seed set) and the first m of W_d
(wrong pairs inside the pools), from <pair>/g9_seeds/T_k{k}_m{m}_d{d}.txt made in
the task (GROUND TRUTH, controls; scripts/g5_seed_files.py, START_GRID).
--start-grid appends the 23 (k, m) rows of each draw of --draws (default 0 1 2)
to --rows, by draw, then k, then m.

The plan is beta x pair seed (beta-major), rebuilt identically by every array task
from the same flags; --task-id indexes it. Side B refuses to start (exit 7, no
record) when --device cuda is given and torch sees no CUDA, and checks again
before every row. A row that raises leaves its error record and the task goes on
with the next row; the exit code is then 1. A w_control ControlError (hash rule,
missing cache, seed file) stops the task with its exit code.

    python3 scripts/g5_ablation_driver.py --side C --stage 1 --plan
    PYTHONHASHSEED=0 python3 scripts/g5_ablation_driver.py --side C --stage 1 \\
        --betas 0.1 0.2 0.3 0.4 0.5 --pair-seeds 0 1 2 \\
        --pair-root runs/sweep_nominal --task-id 0
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "baselines"))
sys.path.insert(0, str(REPO_ROOT / "src" / "adv_gd"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from adv_gd import DATASETS, GAE_EPOCHS, load_pair  # noqa: E402
from sweep import PARENTS, pair_name  # noqa: E402

FEATURE_ROWS = {"C1": "degree", "C2": "clustering", "C3": "egonet_size",
                "C4": "k_core", "C5": "pagerank", "C6": "eigenvector"}
C_DESC = {"C0": "none (default; check of the new code)",
          **{r: f"drop {f}" for r, f in FEATURE_ROWS.items()},
          "C7": "no z-score (raw features)",
          "C8": "plain cosine in place of CSLS, anchors and candidates",
          "C9": "CSLS k=1", "C10": "CSLS k=50",
          "C11": "forward anchor rule (no mutual test)",
          "C12": "anchor pool N_anch halved", "C13": "anchor pool N_anch doubled"}
B_ROWS = {"B0": {}, "B1": {"refine_rounds": 0}, "B2": {"refine_rounds": 1},
          "B3": {"seed_row": "B3"}, "B4": {"seed_row": "B4"},
          "B5": {"seed_row": "B5"}, "B6": {"seed_row": "B6"},
          "B7": {"candidates_from": "composite"}, "B8": {"anchors_from": "seeds"}}
B_DESC = {"B0": "none (default; check of the new code)",
          "B1": "0 refinement rounds", "B2": "1 refinement round",
          "B3": "a random 10% of the composite seeds",
          "B4": "50% of the correct seeds and all wrong seeds",
          "B5": "25% of the correct seeds and all wrong seeds",
          "B6": "10% of the correct seeds and all wrong seeds",
          "B7": "B anchors with the candidates of C",
          "B8": "the anchors of C with the candidates of B"}
GROUND_TRUTH_ROWS = frozenset({"B4", "B5", "B6"})
STAGE_ROWS = {
    ("C", 1): [f"C{i}" for i in range(14)],
    ("C", 2): [f"C{i}" for i in range(1, 14)],
    ("B", 1): ["B0", "B3", "B4", "B5", "B6"],
    ("B", 2): [f"B{i}" for i in range(1, 9)],
}


def feature_row_features(row: str) -> list:
    """G7: the features of row F<mask>, in FEATURES order. ValueError if `row` is
    not F followed by six 0/1 characters with at least two 1s."""
    from composite_centrality import FEATURES
    mask = row[1:]
    if (not row.startswith("F") or len(mask) != len(FEATURES)
            or set(mask) - {"0", "1"}):
        raise ValueError(f"row {row!r} is not a feature-subset row: F followed by "
                         f"{len(FEATURES)} characters 0/1, one per feature in the "
                         f"order {', '.join(FEATURES)}")
    if mask.count("1") < 2:
        raise ValueError(f"row {row}: a feature subset needs at least two features "
                         f"(with one column the unit vector of each node is only the "
                         f"sign of its z-score; exp_G5.tex, Table G5.S3)")
    return [f for f, bit in zip(FEATURES, mask) if bit == "1"]


def feature_subset_rows(sizes=None) -> list:
    """G7: the F rows (57), by number of features descending, then mask
    descending. `sizes` keeps only subsets with that many features."""
    from composite_centrality import FEATURES
    n = len(FEATURES)
    masks = [format(i, f"0{n}b") for i in range(2 ** n)]
    masks = [m for m in masks if m.count("1") >= 2
             and (sizes is None or m.count("1") in sizes)]
    return ["F" + m for m in sorted(masks, key=lambda m: (m.count("1"), m),
                                    reverse=True)]


def row_desc(side: str, row: str) -> str:
    if row.startswith("T_"):
        from g5_seed_files import start_row_cell
        k, m, d = start_row_cell(row)
        return (f"start: the first {k} pairs of C_{d} (true pairs of the arm C seed "
                f"set) + the first {m} of W_{d} (wrong pairs in the pools), draw {d}")
    if row.startswith("F"):
        feats = ", ".join(feature_row_features(row))
        return (f"features {feats}" if side == "C" else
                f"seeds: the composite anchors of features {feats} (no ground truth)")
    return (C_DESC if side == "C" else B_DESC)[row]


def c_row_kwargs(row: str, dataset: str) -> dict:
    """composite_centrality.run keyword arguments of a C row."""
    sys.path.insert(0, str(REPO_ROOT / "src" / "baselines"))
    from composite_centrality import FEATURES
    n = DATASETS[dataset]["n_anch"]
    if row == "C0":
        return {}
    if row.startswith("F"):
        return {"features": feature_row_features(row)}
    if row in FEATURE_ROWS:
        return {"features": [f for f in FEATURES if f != FEATURE_ROWS[row]]}
    return {"C7": {"zscore": False}, "C8": {"similarity": "cosine"},
            "C9": {"csls_k": 1}, "C10": {"csls_k": 50},
            "C11": {"anchor_rule": "forward"}, "C12": {"n_anch": n // 2},
            "C13": {"n_anch": 2 * n}}[row]


def build_plan(args) -> list:
    stem = PARENTS[args.dataset].stem.replace(".", "_")
    root = Path(args.pair_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    cells = []
    for beta in args.betas:
        for seed in args.pair_seeds:
            cells.append({"task_id": len(cells), "beta": beta, "pair_seed": seed,
                          "pair": root / pair_name(stem, beta, seed)})
    return cells


def _note(args, cell, row, desc) -> str:
    gt = " GROUND-TRUTH CONTROL (seeds built from the ground truth);" \
        if row in GROUND_TRUTH_ROWS or row.startswith("T_") else ""
    return ((args.note + " | ") if args.note else "") + (
        f"{args.entry} stage {args.stage} row {row}: {desc};{gt} pair {cell['pair'].name}, "
        f"nominal beta {cell['beta']}, pair seed {cell['pair_seed']}, driver task "
        f"{cell['task_id']}")


def run_c(args, cell, rows) -> int:
    import composite_centrality
    pair = cell["pair"]
    phases = "12" if args.stage == 1 else "123"
    t0 = time.time()
    loaded = load_pair(pair)
    print(f"pair {pair.name} loaded in {time.time() - t0:.0f}s", file=sys.stderr)
    failed = []
    for row in rows:
        t1 = time.time()
        print(f"\n=== {row}: {row_desc('C', row)} ===", file=sys.stderr, flush=True)
        try:
            out = composite_centrality.run(
                pair, args.dataset, phases=phases, status=args.status,
                note=_note(args, cell, row, row_desc("C", row)),
                record=not args.no_record, loaded=loaded, ablation_row=row,
                **c_row_kwargs(row, args.dataset))
        except Exception:
            traceback.print_exc()
            failed.append(row)
            continue
        print(f"{row} done in {time.time() - t1:.0f}s  anchors "
              f"{out.get('anchors_correct')}/{out.get('anchors_found')}  candidate "
              f"recall {out.get('candidate_recall')}  chi {out.get('chi')}  "
              f"record {out.get('run_id')}", flush=True)
    if failed:
        print(f"FAILED rows: {failed}", file=sys.stderr)
    return 1 if failed else 0


def _cuda_ok(args) -> bool:
    if args.device != "cuda":
        return True
    import torch
    return bool(torch.cuda.is_available())


def run_b(args, cell, rows) -> int:
    if not _cuda_ok(args):
        print("ABORT (DeviceUnavailable): --device cuda but torch.cuda.is_available() "
              "is False on this node; no record written", file=sys.stderr)
        return 7
    if args.device == "cuda":
        import torch
        name = torch.cuda.get_device_name(0)
        print(f"CUDA device: {name}", file=sys.stderr)
        if "RTX 6000 Ada" not in name:
            print("WARNING: not an RTX 6000 Ada; the existing B records ran on one, "
                  "so B0 may not reproduce them bit for bit", file=sys.stderr)
    import w_control
    import g5_seed_files
    pair = cell["pair"]
    params = DATASETS[args.dataset]
    phases = "12" if args.stage == 1 else "123"
    t0 = time.time()
    loaded = load_pair(pair)
    Ga, Gu, _, _ = loaded
    try:
        emb = w_control.load_cached_embeddings(pair, Ga, Gu, params["dim"],
                                               args.gae_seed, args.gae_epochs)
        seed_rows = [r for r in rows if "seed_row" in B_ROWS.get(r, {})]
        seed_paths = (g5_seed_files.write_seed_files(pair, args.dataset, seed_rows,
                                                     loaded=loaded)
                      if seed_rows else {})
        f_rows = {r: feature_row_features(r) for r in rows if r.startswith("F")}
        if f_rows:      # G7: one seed file per feature subset, <pair>/g7_seeds/
            seed_paths.update(g5_seed_files.write_feature_seed_files(
                pair, args.dataset, f_rows, loaded=loaded))
        t_rows = {r: g5_seed_files.start_row_cell(r) for r in rows
                  if r.startswith("T_")}
        if t_rows:      # G9: the controlled starts, <pair>/g9_seeds/
            seed_paths.update(g5_seed_files.write_start_seed_files(
                pair, args.dataset, t_rows, loaded=loaded))
    except w_control.ControlError as exc:
        print(f"ABORT ({type(exc).__name__}): {exc}", file=sys.stderr)
        return exc.exit_code
    print(f"pair {pair.name} and embeddings loaded in {time.time() - t0:.0f}s",
          file=sys.stderr)
    failed = []
    for row in rows:
        if not _cuda_ok(args):
            print(f"ABORT (DeviceUnavailable) before row {row}: CUDA is gone",
                  file=sys.stderr)
            return 7
        spec = B_ROWS.get(row, {"seed_row": row})      # an F or T row: its seed file
        kw = {k: v for k, v in spec.items() if k != "seed_row"}
        if "seed_row" in spec:
            kw["seed_file"] = seed_paths[spec["seed_row"]]
        t1 = time.time()
        print(f"\n=== {row}: {row_desc('B', row)} ===", file=sys.stderr, flush=True)
        try:
            out = w_control.run(
                pair, args.dataset, "B", gae_seed=args.gae_seed,
                gae_epochs=args.gae_epochs, status=args.status,
                note=_note(args, cell, row, row_desc("B", row)),
                record=not args.no_record,
                allow_incomplete=args.allow_incomplete_records, device=args.device,
                phases=phases, ablation_row=row, loaded=loaded, embeddings=emb, **kw)
        except w_control.ControlError as exc:
            print(f"ABORT ({type(exc).__name__}) in row {row}: {exc}", file=sys.stderr)
            return exc.exit_code
        except Exception:
            traceback.print_exc()
            failed.append(row)
            continue
        print(f"{row} done in {time.time() - t1:.0f}s  seeds "
              f"{out.get('seed_anchors_correct')}/{out.get('seed_anchors_found')}  "
              f"final anchors {out.get('anchors_correct')}/{out.get('anchors_found')}  "
              f"chi {out.get('chi')}  record {out.get('run_id')}", flush=True)
    if failed:
        print(f"FAILED rows: {failed}", file=sys.stderr)
    return 1 if failed else 0


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--side", required=True, choices=("C", "B"))
    ap.add_argument("--stage", required=True, type=int, choices=(1, 2, 3),
                    help="1: no propagation; 2 and 3: with propagation.")
    ap.add_argument("--rows", nargs="+", default=None,
                    help="Default: the stage's rows (stage 3 has none). G7 rows "
                         "F<mask> are accepted on both sides.")
    ap.add_argument("--feature-subsets", nargs="+", default=None, metavar="all|K",
                    help="G7: append the F rows (all 57, or those with K features, "
                         "K in 2-6) to --rows, by size descending, then mask "
                         "descending.")
    ap.add_argument("--start-grid", action="store_true",
                    help="G9, side B: append the controlled-start rows "
                         "T_k<k>_m<m>_d<d> (23 per draw; seeds built from the "
                         "ground truth) to --rows, by draw, then k, then m.")
    ap.add_argument("--draws", type=int, nargs="+", default=None,
                    help="G9: the draws of --start-grid (default 0 1 2).")
    ap.add_argument("--entry", default="G5",
                    help="Log entry named in the record notes (default G5).")
    ap.add_argument("--dataset", default="hepth", choices=sorted(PARENTS))
    ap.add_argument("--betas", type=float, nargs="+",
                    default=[0.1, 0.2, 0.3, 0.4, 0.5], help="Nominal noise levels.")
    ap.add_argument("--pair-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pair-root", default="runs/sweep_nominal")
    ap.add_argument("--status", choices=("exploratory", "confirmatory"),
                    default="exploratory")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--plan", action="store_true", help="Print the plan and exit.")
    ap.add_argument("--task-id", type=int, default=None,
                    help="Run the rows on this pair of the plan.")
    b = ap.add_argument_group("side B")
    b.add_argument("--device", default="cuda", choices=("cuda", "cpu"),
                   help="Default cuda: a node without CUDA fails (exit 7).")
    b.add_argument("--allow-incomplete-records", action="store_true",
                   help="w_control's flag (gplus: one align-seed record per pair).")
    b.add_argument("--gae-seed", type=int, default=0)
    b.add_argument("--gae-epochs", type=int, default=GAE_EPOCHS)
    return ap


def main(argv=None) -> int:
    ap = make_parser()
    args = ap.parse_args(argv)
    rows = args.rows or STAGE_ROWS.get((args.side, args.stage))
    if args.feature_subsets:
        sizes = None
        if args.feature_subsets != ["all"]:
            try:
                sizes = {int(k) for k in args.feature_subsets}
            except ValueError:
                sizes = set()
            if not sizes or not sizes <= {2, 3, 4, 5, 6}:
                ap.error("--feature-subsets takes 'all' or sizes in 2-6, got "
                         f"{args.feature_subsets}")
        rows = list(args.rows or []) + feature_subset_rows(sizes)
    if args.draws is not None and not args.start_grid:
        ap.error("--draws needs --start-grid")
    if args.start_grid:
        from g5_seed_files import START_DRAWS, start_rows
        rows = (list(rows) if args.rows or args.feature_subsets else []) + list(
            start_rows(args.draws if args.draws is not None else START_DRAWS))
    if not rows:
        ap.error("stage 3 has no default rows: pass --rows")
    known = C_DESC if args.side == "C" else B_DESC
    for r in rows:
        if r.startswith("F"):
            try:
                feature_row_features(r)
            except ValueError as exc:
                ap.error(str(exc))
    t_rows = [r for r in rows if r.startswith("T_")]
    if t_rows and args.side != "B":
        ap.error("the G9 start rows T_k<k>_m<m>_d<d> are rows of side B")
    if t_rows:
        from g5_seed_files import start_row_cell
        for r in t_rows:
            try:
                start_row_cell(r)
            except ValueError as exc:
                ap.error(str(exc))
    bad = [r for r in rows if r not in known and not r.startswith(("F", "T_"))]
    if bad:
        ap.error(f"rows {bad} are not rows of side {args.side} ({', '.join(known)})")
    dup = sorted({r for r in rows if r.startswith(("F", "T_")) and rows.count(r) > 1})
    if dup:
        ap.error(f"feature-subset or start rows given twice: {dup}")
    cells = build_plan(args)

    if args.plan or args.task_id is None:
        print(f"{len(cells)} tasks (one per pair), side {args.side}, stage "
              f"{args.stage}, rows {' '.join(rows)}, phases "
              f"{'12' if args.stage == 1 else '123'}")
        for c in cells:
            print(f"  {c['task_id']:3d}  beta {c['beta']:.2f}  seed {c['pair_seed']}  "
                  f"{c['pair']}")
        if not args.plan:
            print("nothing to do: pass --plan or --task-id", file=sys.stderr)
        return 0

    if not os.environ.get("PYTHONHASHSEED"):
        print("PYTHONHASHSEED is not set (the job scripts set 0).", file=sys.stderr)
        return 2
    if not 0 <= args.task_id < len(cells):
        print(f"--task-id must be in [0, {len(cells)})", file=sys.stderr)
        return 2
    cell = cells[args.task_id]
    if not (cell["pair"] / "stats.json").exists():
        print(f"pair {cell['pair']} does not exist", file=sys.stderr)
        return 2
    print(f"G5 driver: side {args.side}, stage {args.stage}, task {args.task_id}, "
          f"pair {cell['pair']}, rows {' '.join(rows)}", file=sys.stderr)
    return (run_c if args.side == "C" else run_b)(args, cell, rows)


if __name__ == "__main__":
    raise SystemExit(main())
