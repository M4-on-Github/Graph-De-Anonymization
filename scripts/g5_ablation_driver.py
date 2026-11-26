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


def c_row_kwargs(row: str, dataset: str) -> dict:
    """composite_centrality.run keyword arguments of a C row."""
    sys.path.insert(0, str(REPO_ROOT / "src" / "baselines"))
    from composite_centrality import FEATURES
    n = DATASETS[dataset]["n_anch"]
    if row == "C0":
        return {}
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
        if row in GROUND_TRUTH_ROWS else ""
    return ((args.note + " | ") if args.note else "") + (
        f"G5 stage {args.stage} row {row}: {desc};{gt} pair {cell['pair'].name}, "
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
        print(f"\n=== {row}: {C_DESC[row]} ===", file=sys.stderr, flush=True)
        try:
            out = composite_centrality.run(
                pair, args.dataset, phases=phases, status=args.status,
                note=_note(args, cell, row, C_DESC[row]),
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
        seed_rows = [r for r in rows if "seed_row" in B_ROWS[r]]
        seed_paths = (g5_seed_files.write_seed_files(pair, args.dataset, seed_rows,
                                                     loaded=loaded)
                      if seed_rows else {})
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
        kw = {k: v for k, v in B_ROWS[row].items() if k != "seed_row"}
        if "seed_row" in B_ROWS[row]:
            kw["seed_file"] = seed_paths[B_ROWS[row]["seed_row"]]
        t1 = time.time()
        print(f"\n=== {row}: {B_DESC[row]} ===", file=sys.stderr, flush=True)
        try:
            out = w_control.run(
                pair, args.dataset, "B", gae_seed=args.gae_seed,
                gae_epochs=args.gae_epochs, status=args.status,
                note=_note(args, cell, row, B_DESC[row]),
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
                    help="Default: the stage's rows (stage 3 has none).")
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
    if not rows:
        ap.error("stage 3 has no default rows: pass --rows")
    known = C_DESC if args.side == "C" else B_DESC
    bad = [r for r in rows if r not in known]
    if bad:
        ap.error(f"rows {bad} are not rows of side {args.side} ({', '.join(known)})")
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
