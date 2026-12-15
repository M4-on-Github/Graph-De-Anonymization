# analysis/

These are the analysis and job-submission scripts, as they were run, that were kept in temporary session scratch folders and copied here unchanged. Nothing in them was edited after the copy. Almost all of them are stdlib Python (written for Python 3.6). The exceptions need numpy and torch, so they need the project container (`graph_deanon.sif`) and the repo's `src/` and `scripts/`: `g7/twin_check.py` (numpy), `g7/twin_check2.py` (numpy, torch), `g7/twin_check3.py` (numpy, torch, `src.baselines.composite_centrality`), `g7/prep/time_seeds.py` (`scripts/g5_ablation_driver`, `scripts/g5_seed_files`, `adv_gd`).

Paths inside the scripts are hardcoded to the original locations and must be edited before a rerun elsewhere:

- Repo root `/home/mmyatmau/Graph-De-Anonymization` (g4, g5, g6, `g7/analyze_g7.py`, `logs_update`, `records_index`, `tex_checks`, `submit`).
- Job logs `/data/mmyatmau/Graph-De-Anonymization/logs` (`g7/analyze_g7.py`, and every `submit/*.sh`).
- Session scratch folders `/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/0c254aee-.../scratchpad` (`g7/check_tex.py`, `g7/prep/g7_an.py`, `g7/prep/g7_hep.py`, `g7/prep/gen1.py`) and `/tmp/claude-6016032/.../e651d36c-.../scratchpad/g5_analysis` (`g5/common.py`). These folders are temporary and no longer exist in a fresh checkout.
- `/home/mmyatmau/Graph-De-Anonymization/overleaf_writeups/exp_G4.tex`, `exp_G5.tex`, `slide_main.tex` (the tex-editing and tex-checking scripts). That folder is not part of this repo checkout. Since 2026-12-08 the logbook files are in subfolders there (`experiments/exp_*.tex`, `methods/meth_*.tex`, `slides/slide_main.tex`), so these paths need the folder added.
- Relative paths (`results/runs/...`, `runs/sweep_nominal/...`, `overleaf_writeups/exp_G7.tex`, `exp_G4.orig.tex`, `g5_part2.tex.txt`) assume the working directory was the repo root or the original scratch folder. `*.orig.tex` and `*.before_final.tex` inputs of the g4/g5 assemble scripts were not copied.

## Which inputs are in the repo

In git: `results/runs/index.jsonl`, `results/runs/corrections.jsonl`, and per run `results/runs/<run_id>/record.json`, `stderr.log`, `ledger.json`.
Not in git (ignored): everything under `runs/`, i.e. `runs/sweep_nominal/<pair>/` (edge lists, `composite_fingerprint_G*.npz`, `anchors_*.txt`, `seed_anchors_*.txt`, `g7_seeds/`) and `runs/pilot_gplus/`. The job logs in `/data/mmyatmau/.../logs` are also not in git.

Scripts that need files not in git:

- `g7/analyze_g7.py`: the job logs `g7_h_*.out` in `/data/.../logs` (the log cross-check) and, for some cells, the anchor and seed-file paths named in `record.json` `outputs`/`seed_file`, which resolve to `runs/...` (read failures return None).
- `g7/twin_check.py`, `g7/twin_check2.py`: `runs/sweep_nominal/cit-HepTh_b{10,30,50}_s*/composite_fingerprint_G{1,2}.npz`.
- `g7/twin_check3.py`: `runs/sweep_nominal/cit-HepTh_b10_s0/` (G1/G2 edgelists, mapping, fingerprints), via `cc.load_pair`.
- `g7/prep/time_seeds.py`: `runs/sweep_nominal/cit-HepTh_b10_s0/` including `g7_seeds/F111111.txt`.
- `g5/preds.py`: anchor files under `runs/...` named in `record.json` `outputs` (read relative to the repo root).
- `g7/check_tex.py` also needs `overleaf_writeups/exp_G7.tex` and the scratch copies of the g7 outputs.

Scripts that read only `results/runs/` (index and records): `g7/analyze_g7.py` (main part), `g7/check_tex.py`, `g7/prep/g7_hep.py`, `g7/prep/g7_sp.py`, `g4/g4_data.py` and its dependents, `g5/load.py` and dependents, `g5/writeup/g5_load.py` and dependents, `g6/g6_times.py` (also `stderr.log`), `logs_update/idx.py`, `records_index/idx2.py` (also `git log` of the repo). `g6/g6_stats.py` and `g7/make_tex_tables.py` read no run files.

## g7/

Part H feature-subset ablation on HepTh (57 rows `F<mask>`, 15 pairs, sides C and B). The files named `analyze_g7.py`, `make_tex_tables.py`, `check_tex.py`, `twin_check2.py`, `twin_check3.py`, `g7_cells.tsv`, `g7_results.json` are cited in `% source:` comments of the logbook entry, so they feed logbook entry exp_G7.

| file | what it does | reads | writes |
|---|---|---|---|
| `analyze_g7.py` | Analysis of the 1710 G7 records: cell tables, ignition (chi >= 0.10) counts, Spearman correlations, checks of predictions (1)-(8), self-checks; feeds logbook entry exp_G7 | `results/runs/*/record.json`, job logs `g7_h_*.out`, anchor/seed files under `runs/` | `g7_results.json`, `g7_tables.md`, `g7_cells.tsv` (next to the script) |
| `make_tex_tables.py` | Prints LaTeX table bodies for Tables G7.1 to G7.8 and a facts report; feeds logbook entry exp_G7 | `g7_cells.tsv`, `g7_results.json` | `tex_out/g7_*_body.tex`, `tex_out/facts.txt` |
| `check_tex.py` | Recomputes Tables G7.2 and G7.3 from the index and records and compares them with `exp_G7.tex`; checks that numbers in the other tables occur in the analysis outputs; feeds logbook entry exp_G7 | `overleaf_writeups/exp_G7.tex`, `results/runs/index.jsonl`, `record.json` of side B runs, `g7_tables.md`, `run.out`, `tex_out/facts.txt` | stdout |
| `twin_check.py` | Compares fingerprint columns 0 (degree) and 2 (ego-network size) in the saved fingerprints of three pairs | `runs/sweep_nominal/*/composite_fingerprint_G{1,2}.npz` | stdout |
| `twin_check2.py` | Compares CSLS-free cosine similarity of the twin rows F110001/F011001 and F110100/F011100 on pair b50_s1 | same npz files, pair `cit-HepTh_b50_s1` | stdout |
| `twin_check3.py` | Checks why the twin rows F110000 / F011000 give different anchor lists (float32 vs float64, ties); feeds logbook entry exp_G7 | `runs/sweep_nominal/cit-HepTh_b10_s0`, `src.baselines.composite_centrality` | stdout |
| `g7_cells.tsv` | Output: one line per (side, row, beta, pair seed) cell with found, correct, chi, gamma, run_id, host, seconds | produced by `analyze_g7.py` | - |
| `g7_results.json` | Output: all derived statistics and verdicts of `analyze_g7.py` | produced by `analyze_g7.py` | - |
| `g7_tables.md` | Output: markdown tables from `analyze_g7.py` | produced by `analyze_g7.py` | - |
| `run.out` | Output: stdout of an `analyze_g7.py` run (record counts, verdict per prediction) | produced by `analyze_g7.py` | - |
| `section_obs.tex.in` | Template of the Observations section with `@@G7_n@@` placeholders for the table bodies | - | - |
| `tex_out/` | Output of `make_tex_tables.py` (`g7_1_body.tex` to `g7_8_body.tex`, `facts.txt`) | produced by `make_tex_tables.py` | - |

`g7/prep/` (earlier or supporting scripts, kept as run):

| file | what it does | reads | writes |
|---|---|---|---|
| `g7_hep.py` | Collects HepTh ablation records (sides C and B, stages 1 and 2) into a dict of cells and per-stage seconds | `results/runs/index.jsonl`, `record.json`, `g7_lib.py` (scratch path) | `hep.pkl` in the scratch folder (not copied) |
| `g7_an.py` | Prints stage seconds, chi per row and beta, and leave-one-out drops from the pickle | `hep.pkl`, `g7_lib.py` | stdout |
| `g7_lib.py` | Rank, Pearson, Spearman, median helpers (exec'd by the two scripts above) | - | - |
| `g7_sp.py` | Lists the gplus b50 C and C-ablation records with chi and defines Spearman helpers | `results/runs/*gplus_combined_b50_s*/record.json` | stdout |
| `time_seeds.py` | Times writing the 57 feature-subset seed files for pair `cit-HepTh_b10_s0` and compares F111111 with the stored copy | `runs/sweep_nominal/cit-HepTh_b10_s0`, `scripts/g5_ablation_driver`, `scripts/g5_seed_files` | seed files in the directory given as argv[1] |
| `gen1.py`, `gen2.py` | Generate LaTeX frame blocks for the slide deck (G4 block and G5 blocks) | not determined (numbers are written into the scripts) | `g4block.tex` (hardcoded scratch path) and `g5block.tex` (cwd); not copied |
| `b_run.log`, `c_run.log` | Job logs of a G5-ablation-driver test run on node pleiades-1-3, side C and side B, `--entry G7`, `--no-record` | - | - |
| `before.txt`, `after_c.txt` | Listings (name, size, mtime) of result files before and after the test run; purpose not stated in the files | - | - |
| `g7_seeds_all/` | 57 seed files `F<mask>.txt` plus `.meta.json` (pair `cit-HepTh_b10_s0`, rule `composite_anchors_of_feature_subset`, written by `scripts/g5_seed_files.py`) | - | - |
| `g7_test/run_synthetic.py` | Builds fake G7 records (855 per side) and runs `analyze_g7.main()` on them as a test | `../g7/analyze_g7.py` | `g7_test/fake/` (not copied), `g7_test/out/` |
| `g7_test/out/` | Output of the synthetic test (`g7_cells.tsv`, `g7_results.json`, `g7_tables.md`); not real data | - | - |

## g6/

| file | what it does | reads | writes |
|---|---|---|---|
| `g6_stats.py` | Binomial tail probabilities (A fails k of 9, sample size for P(>=5 fails) >= 0.8, rescue probabilities, A ignition counts at p=4/9) and a sum of hardcoded phase times for A, B, C on gplus b50 to b70 | nothing (numbers typed into the script) | stdout |
| `g6_times.py` | Per gplus pair (b50 to b80) and pipeline A/B/C: chi, seconds, and graph-embedding, propagation and fingerprint seconds parsed from the run's `stderr.log` | `results/runs/index.jsonl`, `results/runs/<run_id>/stderr.log` | stdout |

## g5/

Scripts in `g5/` itself were in session B; scripts in `g5/writeup/` were in session A's `writeup/` folder. They overlap (`load.py` and `g5_load.py`, `preds.py` and `g5_preds.py`). `common.py` inserts the session B scratch path into `sys.path`; `tables.py` and others write to the cwd and import each other by cwd.

| file | what it does | reads | writes |
|---|---|---|---|
| `load.py` | Loads all ablation records (`G5 stage n row X` notes) from the index with their records | `results/runs/index.jsonl`, `record.json` | - |
| `common.py` | Builds the lookup `IDX[(side, stage, row, pair)]`, pair lists, formatting helpers, `OLD` records of kinds `ours_composite_centrality` and `adv_gd_w_control` | via `load.py` | - |
| `complete.py` | Counts expected, found, missing and duplicate records per side, stage and dataset | via `load.py` | stdout |
| `tables.py` | Per-pair and summary tables of found, correct, precision, recall, chi and gamma per row | via `common.py` | `tables_per_pair.md`, `tables_summary.md` (cwd) |
| `p1.py` | Compares C0 and B0 stage-1 records with the earlier C and B records | via `common.py` | stdout (`p1.out`) |
| `preds.py` | Prediction (2): C1 vs C3 anchor lists compared by sha256 and set difference | via `tables.py`, anchor files under `runs/` | stdout |
| `preds2.py` | Predictions (3) to (5): C11 vs C0, C7 vs C0, B1 vs the first refine round of B0 | via `tables.py` | stdout |
| `stage3.py` | Stage 3 on gplus b50: C1..C13 correct counts vs C0, ranking, ignition differences, B3 to B6 vs B0 | via `tables.py` | stdout |
| `p1.out` | Output of `p1.py` | - | - |
| `tables_summary.md` | Output of `tables.py` (stage-1 summary) | - | - |
| `writeup/g5_load.py` | Loader for ablation records with old C and B records (`OLDC`, `OLDB`) | `results/runs/index.jsonl`, `record.json` | - |
| `writeup/g5_tables.py` | Builds the tables of the G5 entry into a dict `OUT` | via `g5_load.py` | - |
| `writeup/g5_tables_out.txt` | Output of `g5_tables.py` | - | - |
| `writeup/g5_preds.py` | Prediction checks (C0 vs earlier C record, anchor sha256, etc.) | via `g5_load.py` | stdout |
| `writeup/g5_rules.py` | Checks of the rule-based statements in the Notes (share of C0 correct per row, etc.) | via `g5_tables.py` | stdout |
| `writeup/g5_counts.py` | Record counts per side, stage, exit and status; stage 3 counts | via `g5_load.py` | stdout |
| `writeup/g5_b0multi.py` | Lists B0 and the earlier B records (host, device, git head, refine rounds) for two pairs | via `g5_load.py` | stdout |
| `writeup/g5_assemble.py` | Assembles `exp_G5.tex` from `exp_G5.orig.tex`, `g5_part2.tex.txt` and the tables | `exp_G5.orig.tex`, `g5_part2.tex.txt` (not copied) | `overleaf_writeups/exp_G5.tex` (writes into the writeups folder) |

## g4/ (from session A `writeup/`)

| file | what it does | reads | writes |
|---|---|---|---|
| `g4_data.py` | Loads records of the gplus b60/b70/b80 pairs into `out[(beta, seed, kind)]` | `results/runs/index.jsonl`, `record.json` | - (prints when run) |
| `g4_tables.py` | Prints LaTeX table rows and `% source:` lines for G4.1 to G4.x | via `g4_data.py` | stdout |
| `g4_build.py` | Builds the G4 section texts from records | via `g4_data.py` | `g4_sections.json` (cwd) |
| `g4_sections.json` | Output of `g4_build.py` | - | - |
| `g4_assemble.py` | Writes `exp_G4.tex` from `exp_G4.orig.tex` and `g4_sections.json` | `exp_G4.orig.tex` (not copied), `g4_sections.json` | `overleaf_writeups/exp_G4.tex` |
| `g4_final_stats.py` | Numbers for the final G4 entry (chi per pipeline and beta, G3 run ids hardcoded) | via `g4_data.py` | stdout |
| `g4_final_stats2.py` | Extra numbers: A and B anchors per cell, GPU time sum | via `g4_final_stats.py` | stdout |
| `g4_apply.py` | Builds the final `exp_G4.tex` from `exp_G4.before_final.tex` (not copied) plus the records | `exp_G4.before_final.tex`, records | `overleaf_writeups/exp_G4.tex` |
| `g4_check.py` | Brace balance and number checks of `exp_G4.tex` against the records | `overleaf_writeups/exp_G4.tex`, `exp_G4.before_final.tex` | stdout |

## Other folders

| file | what it does | reads | writes |
|---|---|---|---|
| `records_index/idx2.py`, `idx2_out.json` | Counts index rows per kind, status (with `corrections.jsonl` applied) and the git commit that added each record; output of the run next to it | `results/runs/index.jsonl`, `corrections.jsonl`, `git log` | `idx2_out.json` (cwd) |
| `logs_update/idx.py`, `idx_out.json`, `check_tex.py` | `idx.py` is identical to `idx2.py` except that it writes `idx_out.json`; `check_tex.py` checks brace and environment balance of the .tex files given as arguments | as above; tex files | as above |
| `tex_checks/chk.py` | Checks brace, environment and frame balance of `overleaf_writeups/slide_main.tex` (a slide check, not a G5 check) | `overleaf_writeups/slide_main.tex` | stdout |

## submit/

Shell scripts that submitted the SLURM jobs (they need the repo's `scripts/moes-cluster-scripts/` and the container; `sbatch` runs when they are executed). The `.log` files are the output of the submission (job ids and the `sbatch` lines).

| file | what it does |
|---|---|
| `submit_g4.sh` | G4: generate pairs for beta 0.6, 0.7, 0.8 (seeds 0 to 2), then C, A, B at beta 0.6 |
| `submit_g4_s2.sh`, `.log` | G4 stage 2: A then B at beta 0.7 (jobs 68358, 68359) |
| `submit_g4_s3.sh`, `.log` | G4 stage 3: A then B at beta 0.8 (jobs 68799, 68800) |
| `submit_g5_s3x.sh`, `.log` | G5 stage 3 extension: rows C12, C2, C4, C6 on gplus beta 0.5 (jobs 69136, 69137) |

## l0/, l0_1/, l1_2/ (entries logged after the fact, 2026-12-15)

Each folder has the script that extracts every number of one logbook entry from the files that still exist, the extracted values, and a static check of the entry's LaTeX. The entries are `experiments/exp_L0.tex`, `exp_L0_1.tex` and `exp_L1_2.tex` of the logbook.

| file | what it does | reads | writes |
|---|---|---|---|
| `l0/extract_l0.py` | Numbers of entry L0 (Adv-GD development runs before the record policy) | `src/adv_gd/adv_gd_protocol.md` (working tree and three commits), the two `backfill_*` records, `index.jsonl`, `src/beta_noise_generator/perturbation_protocol.md`, `docs/experiment_logging_policy.md`, the logbook, `l0/sacct_before_20261008.psv` | `l0/l0_facts.tsv` |
| `l0/sacct_before_20261008.psv` | Scheduler history before 2026-10-08; jobs of other projects are named `other_project` | - | - |
| `l0_1/extract_l0_1.py` | Numbers of entry L0.1 (first cluster runs of 2026-10-08) | job logs `gda_sb_49921_*`, `gda_sf_*`, `adv_gd_*_5013*`, `baseline_*`, `build_gda_*` and the two `report1_*` manifests in `/data/mmyatmau/Graph-De-Anonymization/logs`, `l0_1/sacct_l0_1.psv`, the six `20261008*` records | the `.tsv` files, `summary.json`, `tex_rows.txt` in `l0_1/` |
| `l0_1/sacct_exitcodes_49921.psv` | Exit codes of the 144 tasks of job 49921, read from the scheduler on 2026-12-15 | - | - |
| `l1_2/extract_l1_2.py` | Numbers of entry L1.2 (review check jobs of 2026-10-18) | `/data/mmyatmau/Graph-De-Anonymization/review_scratch_20261018/` (scripts, logs, snapshots), `l1_2/sacct_rows.psv`, one record, and a session transcript that holds the only copy of the output of job 52839 | `l1_2/l1_2_numbers.tsv` |
| `*/check_tex.py`, `l1_2/check_numbers.py` | Static checks of the entry file: braces, environments, table columns, and that each number is in the extracted values | the entry `.tex`, the extracted values | stdout |

The job logs, the review scratch folder and the session transcript are not in the repo, so these scripts rerun only on the cluster while those files exist. The extracted values in each folder are the lasting copy.

## logbook_audit/

The audit of 2026-12-15 that looked for runs with no logbook entry.

| file | what it does | reads | writes |
|---|---|---|---|
| `sacct_project.psv` | This project's rows of the scheduler history since 2026-09-01, read on 2026-12-15 (local times) | - | - |
| `jobs_vs_logbook.py` | Lists every project job and whether the logbook names its id | `sacct_project.psv`, the logbook `.tex` files | `jobs_table.tsv` |
| `logs_to_records.py` | Maps run records to jobs through the run ids printed in the job logs | the job logs, `results/runs/index.jsonl`, `jobs_table.tsv` | `job_records.tsv` |

Result on 2026-12-15 after the logbook update: 151 project jobs, all named in the logbook; 3,604 of the 3,683 records appear in a kept job log.

Not copied: slide-building and tex-editing scripts (`slides2/`, `ed/edit.py`, `pass/edit.py`), `.tex` drafts, `.orig` files, `.pkl`, `__pycache__`.
