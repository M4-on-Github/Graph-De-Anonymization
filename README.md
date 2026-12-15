# Seed-free graph de-anonymization: is the adversarial step of Adv-GD needed?

This branch (`moe-dev`) holds the code, the run records and the analysis scripts of a research project on seed-free graph de-anonymization. Branch `main` is older course code and has none of this. The folders `frontend/` and `backend/` hold a web app for showing graphs, built by other team members and merged into this branch on 2026-12-08; this README does not cover it.

## 1. What this project is

The task: you get two copies of one graph. Each copy has lost some edges at random, and the node names are replaced by random ids. Using only the links, match each node in one copy to its true partner in the other. No known pairs ("seeds") are given. That is what "seed-free" means here.

The starting point is Adv-GD, a published seed-free method (Li, Lu, Luo and Cai, *Seed Free Graph De-anonymization with Adversarial Learning*, CIKM '20). The paper has no code release, so we rebuilt it from the text. Checking our copy against the paper's numbers is only a fidelity check. The research question is about our own seed-free methods: where do Adv-GD's learned embeddings and its adversarial training add nothing over simple structural anchor finders, and where are they needed? This framing was confirmed on 2026-10-28 (logbook `state.tex`, decision D9).

## 2. The three methods and the score

All three methods work in two steps. First they find **anchors**: node pairs the method trusts. Then they run the same **propagation** code: already-matched neighbours vote for the remaining pairs, and a pair is accepted only if the winner clearly beats the runner-up (margin at least 0.5) in both directions. Only the way anchors are found differs.

- **Adv-GD** (the published method). Train a small neural network (a graph auto-encoder, GAE) on each copy to get a vector per node (32 numbers per node on HepTh, 300 on Google+). Train a map W adversarially, so that a second network cannot tell mapped vectors of one copy from vectors of the other (4 restarts, keep the best). Take as anchors the pairs that pick each other as best match among the best-linked nodes (top 1,000 on HepTh, 5,000 on Google+). Refine W with **Procrustes** (a closed-form formula for the best rotation between two point sets, fitted on the anchors). Then propagate.
- **Centrality + refine** (ours). Same embeddings as Adv-GD, but no adversarial training. The first anchors come from a six-number fingerprint of each node: degree, clustering, ego-network size, core number, PageRank and eigenvector centrality, put on the same scale in each copy (z-score). Nodes that pick each other as best match are anchors. W is fitted to these anchors by Procrustes, then Adv-GD's own refinement and propagation run.
- **Centrality only** (ours). The same centrality anchors go straight into propagation. No neural network, no GPU, no embeddings.

The score is **chi** (χ): correct pairs divided by matchable nodes (nodes that keep at least one edge in both copies). A second score, gamma (γ), is correct pairs divided by mapped nodes. A run **ignites** (propagation takes off) if χ ≥ 0.10. This cut sits in an empty gap: of 263 early records with a χ, 131 had χ ≤ 0.0128 and 132 had χ ≥ 0.2801 (`state.tex`, "Ignition").

### Names used in the logbook and the code

The logbook and code use internal labels. This table maps them.

| Name in this README | Pipeline label (G3 onward) | Arm label in E3 | Record `kind` | Main code |
|---|---|---|---|---|
| Adv-GD | A | arm A | `adv_gd` | `src/adv_gd/adv_gd.py`, `sweep.py`, `alignment.py`, `embedding.py` |
| Centrality + refine | B | arm B | `adv_gd_w_control`; ablation rows: `adv_gd_w_control_ablation` | `src/adv_gd/w_control.py` |
| Centrality only | C | (none; see note) | `ours_composite_centrality`; ablation rows: `ours_composite_centrality_ablation` | `src/baselines/composite_centrality.py` |
| Adv-GD without the adversarial step (W starts as identity) | "ablation" | arm D | `adv_gd_no_adversary` | `src/adv_gd/adv_gd.py --skip-adversarial` |

Notes: "composite" or "composite centrality" in the logbook means the centrality anchors. In E3 only, "arm C" is an oracle (W fitted on true pairs), not Centrality only. Ablation rows are named in the record field `ablation_row`: `C0`..`C13` and `B0`..`B8` (one component changed at a time, entry G5), and `F<mask>` (a subset of the six features, entry G7; mask order degree, clustering, ego-network size, core number, PageRank, eigenvector, so `F100010` is degree + PageRank). Propagation is `src/adv_gd/propagation.py`.

## 3. Data

| Graph | What it is | Size as loaded | Source | In git? |
|---|---|---|---|---|
| HepTh (`cit-HepTh`) | citations between physics papers | 27,769 nodes, 352,285 edges (undirected) | SNAP, <https://snap.stanford.edu/data/cit-HepTh.html>; only `cit-HepTh.txt` is used | no (`data/cit-HepTH/` is ignored) |
| Google+ (`gplus`) | a Google+ social network | 107,614 nodes, 12,238,285 edges (undirected) | SNAP ego-Gplus, file `gplus_combined.txt` at the repo root | no (ignored) |
| ca-GrQc | small arXiv graph (one graph, shipped relabelled) | 5,241 nodes, 14,484 edges | inherited course data | yes (`data/small_ca_grqc/`) |
| Report 1 pair | the course's own labelled pair | 26,956 and 27,756 nodes, 27,770 true pairs | inherited course data | yes (`data/labeled_dev/`) |

The paper's FB graph was never found, so Google+ was uploaded in its place on 2026-11-08. ca-GrQc was used only for graph statistics. See `data/README.md` for details and checksums.

**Noisy pairs.** `src/beta_noise_generator/perturbation.py` makes a pair from one parent graph. Each copy deletes each edge with chance β (the noise level), on its own, drops nodes left with no edge, and gets new random ids. The share of edges still in both copies (the overlap) is about (1−β)². For β = 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 the overlap is 0.81, 0.64, 0.49, 0.36, 0.25, 0.16, 0.09, 0.04. The **pair seed** fixes which edges are deleted and is stored in the pair's `stats.json`. A pair directory is named `<parent>_b<100β>_s<pair seed>`, for example `cit-HepTh_b30_s1`. HepTh pairs live in `runs/sweep_nominal/`, Google+ pairs in `runs/pilot_gplus/`. Pairs are not in git; they are rebuilt from the parent and the seed (Section 7).

## 4. Experiments

All entries of the logbook, in its order. "Planned test" (confirmatory) means the predictions were written and approved before the run; "early result" (exploratory) means they were not. "Mixed" means some records of the entry are confirmatory and some exploratory. "Logged after the fact" means the entry was written on 2026-12-15 from job logs and documents, after an audit of the job history found runs with no entry. Dates are plan → result. The entry files are in the logbook's `experiments/` folder.

| Id | Dates | Question | Data | Status | Outcome in one line | Logbook file |
|---|---|---|---|---|---|---|
| L0 | by 2026-10-07, logged 2026-12-15 | What Adv-GD gave on HepTh during development, before runs wrote records | HepTh | exploratory, logged after the fact | χ 0.9131 at β 0.1 against the paper's about 0.97; the alignment step lands in one of two modes per restart; raw outputs not kept | `exp_L0.tex` |
| L0.1 | 2026-10-08, logged 2026-12-15 | First cluster runs: the course baseline grid and the first Adv-GD suite | HepTh, another noise model | exploratory, logged after the fact | Seed-based grid (144 cells) and seed-free grid (30 cells) ran; 2 of 24 Adv-GD cells finished, the others stopped with a CUDA error; no cluster run record survives | `exp_L0_1.tex` |
| L1 | → 2026-10-12 | First Adv-GD rebuild against seed-free baselines | HepTh, another noise model | exploratory | Adv-GD and Centrality only decline slowly with noise; every other baseline collapses in one step | `exp_L1.tex` |
| L1.1 | 2026-10-18 → 2026-10-22 | The same with the paper's noise model, a fixed IsoRank, and repeats | HepTh | mixed | Our Adv-GD anchor precision is below the paper's at all five β | `exp_L1_1.tex` |
| L1.2 | 2026-10-18, logged 2026-12-15 | Did the IsoRank fix and the embedding-cache fix do what they claim? | HepTh, another noise model | exploratory, logged after the fact | Fixed IsoRank χ 0.9302 to 0.6835 on four pairs, about 0.001 on two; the fixed cache code gave one shared embedding across three nodes in one CPU run; the sparse product on the RTX 6000 Ada was not repeatable; no run record | `exp_L1_2.tex` |
| L2 | 2026-10-18 → 2026-10-22 | What L1 shows and what to run next | HepTh, β 0 | design | Some alignment is needed; the adversarial step was not shown to be needed; a GAE retrain does not reproduce | `exp_L2.tex` |
| E0 | 2026-10-22 (approved 2026-10-28) → 2026-10-29 | Does the course's Report 1 baseline give its 88.88%? | Report 1 pair | mixed | 88.73% to 88.97% over five hash seeds (median 88.82%); 3 of 5 predictions pass | `exp_E0.tex` |
| E1 | 2026-10-22 (approved 2026-10-28) → 2026-10-29 | Is Adv-GD's anchor precision below the paper's at every β, on three pairs? | HepTh, β 0.1, 0.2, 0.5 | confirmatory | Yes at all three; one prediction (the expected range at β 0.1) fails | `exp_E1.tex` |
| E2 | 2026-10-22 (approved 2026-10-28) → 2026-10-29 | What decides whether propagation ignites? | HepTh | mixed | Ignition is a cliff; neither the count of correct anchors nor their share alone decides it | `exp_E2.tex` |
| E3 | 2026-10-22 (approved 2026-10-28) → 2026-10-29 | Main test: can centrality anchors + Procrustes replace the adversarial step? | HepTh, 18 pairs, β 0 to 0.5 | mixed | Yes: Centrality + refine is within 0.011 of Adv-GD on all 18 pairs | `exp_E3.tex` |
| E4a | 2026-10-22 → 2026-10-29 (Google+ 2026-11-09) | Graph statistics | HepTh, ca-GrQc, Google+ | exploratory | Done; FB not found | `exp_E4a.tex` |
| E4b | 2026-10-22 → open | FB pilot | FB | design | Not run: the FB file was never found | `exp_E4b.tex` |
| E4c | 2026-10-22 → open | FB sweep | FB | design | Not run | `exp_E4c.tex` |
| MID | week 8 → 2026-10-29, revised 2026-11-09 | The proposal's three midpoint criteria | all | mixed | Two met, one partly met; the dataset criterion met as of 2026-11-09 (Google+) | `exp_MID.tex` |
| G1 | 2026-11-08 → 2026-11-10 | Google+ pilot, one pair at β 0.1 | Google+ | exploratory | Adv-GD χ 0.8188 in 10.8 GPU hours, 8.5 h of it propagation; without the adversarial step χ 0 | `exp_G1.tex` |
| G2 | 2026-11-10 → 2026-11-11 | Google+ at β 0.1 on three pairs, after speed-ups | Google+ | exploratory | Adv-GD χ 0.8274, 0.8281, 0.8167; Centrality only 0.8267, 0.8267, 0.8262 on CPU | `exp_G2.tex` |
| G3 | 2026-11-19 (approved 2026-11-22) → 2026-11-24 | All three methods at β 0.1 to 0.5 | HepTh (6 new pairs), Google+ (15 pairs) | mixed (HepTh part confirmatory) | Both our methods ignite on all Google+ pairs; Adv-GD fails on 2 of 3 pairs at β 0.5 | `exp_G3.tex` |
| G4 | 2026-11-26 → 2026-11-28 (last cell 2026-11-29) | All three methods at β 0.6 to 0.8 | Google+, 9 pairs | exploratory | Centrality only stops between 0.6 and 0.7, the other two between 0.7 and 0.8 | `exp_G4.tex` |
| G5 | 2026-11-26 → 2026-11-28; extension 2026-11-30 to 2026-12-01 | Change one part at a time (14 rows of Centrality only, 9 of Centrality + refine) | HepTh, Google+ | exploratory | On Google+ β 0.5 the gap between our two methods comes from the anchors | `exp_G5.tex` |
| G6 | 2026-11-29 → open | Is Centrality + refine more reliable than Adv-GD on Google+ at β 0.5 to 0.7? | Google+ | design | Plan only; not approved, not run | `exp_G6.tex` |
| G7 | 2026-12-05 → Part H 2026-12-06 | Which of the six fingerprint features carry the signal? | HepTh, 15 pairs (Part H); Google+ (Part G) | exploratory | See Section 5; Part G not approved, not run | `exp_G7.tex` |

## 5. Main results so far

Each item says what it was tested on. Numbers are copied from the logbook entries.

1. **Fidelity check (planned test, HepTh, β 0.1, 0.2, 0.5, 3 pairs each).** Fewer of our Adv-GD anchors are right than the paper reports: 0.9261 against 0.9974 at β 0.1, 0.9718 against 0.9794 at 0.2, 0.9024 against 0.9219 at 0.5 (`exp_E1.tex`, Table E1.2).
2. **HepTh main result (planned test, 18 pairs, β 0 to 0.5, 3 pairs per β).** Centrality + refine is within 0.011 of Adv-GD in χ on all 18 pairs. Four of five pre-registered predictions pass. The fifth (that Centrality + refine falls below half of Adv-GD at overlap 0.36 and 0.25) fails: it stays at or slightly above Adv-GD (+0.0015 to +0.0102). The refinement turns rough anchors into accurate ones: at β 0.5 the share of correct anchors goes from 0.142–0.150 to 0.901–0.913. Limits stated in the entry: HepTh only, one adversarial setting, embeddings held fixed (mostly one GAE seed), so the GAE itself is not tested (`exp_E3.tex`).
3. **Centrality only on HepTh.** It works to β 0.3 and fails from β 0.4: fed straight into propagation the same anchors give χ 0.011 and 0.004 at overlap 0.36 and 0.25 (`exp_E3.tex`, Notes). In G3 (planned test, 2 new pairs per β) it gave 0.9038 and 0.9089 at β 0.1, 0.7962 and 0.8046 at β 0.2, and 0.0044 and 0.0036 at β 0.5.
4. **Google+, β 0.1 to 0.5 (early result, 3 pairs per β, one Adv-GD run per pair).** Centrality + refine is never below Adv-GD by more than 0.0017. Centrality only ignites at every β up to 0.5 (χ about 0.51 at 0.5), unlike on HepTh. Adv-GD fails on 2 of 3 pairs at β 0.5 (χ 0.0028 and 0.0030) where both our methods ignite (`exp_G3.tex`).
5. **Google+, β 0.6 to 0.8 (early result, 3 pairs per β).** Centrality + refine: χ 0.4250–0.4333 at β 0.6, 0.2171–0.2618 at 0.7, 0.0266–0.0333 at 0.8. Centrality only: 0.3180–0.3258 at 0.6, no ignition at 0.7 (0.0089–0.0093). Adv-GD ignites on 1 of 3 pairs at 0.6 and 2 of 3 at 0.7. Over β 0.5 to 0.7, Centrality + refine ignites on 9 of 9 pairs and Adv-GD fails on 5 of 9; whether Adv-GD fails again on the same pair is not measured. Nothing ignites at β 0.8. There, Centrality + refine still has 2,083 to 2,335 correct anchors but maps only 0.0441 to 0.0601 of the matchable nodes. The logbook's hypothesis: the copies share too few edges for propagation to spread (`exp_G4.tex`).
6. **One part changed at a time (early result, mostly Google+ β 0.5, 3 pairs).** Giving Centrality + refine the candidate lists of Centrality only changes χ by at most 0.0023; giving it the anchors of Centrality only lowers χ by 0.0432 to 0.0492. So the anchors, not the candidate lists, carry the gap. Without the z-score, Centrality only does not ignite on Google+ β 0.5 (it still does on HepTh at β 0.1). Halving the pool of well-linked nodes raised χ by 0.0279 to 0.0297; that row was chosen after earlier results were known (`exp_G5.tex`).
7. **Which features matter (early result, HepTh only, 3 pairs per β, all 57 subsets of two or more of the six features).** For Centrality only, no small subset does the job: at β 0.2 no two-feature set ignites (0 of 45 cells), and at β 0.3 only sets with PageRank and four or more features ignite on all 3 pairs (13 of 57 sets). The full set has the highest mean χ at β 0.1 (0.9062) and β 0.3 (0.5947); at β 0.2 a five-feature set is 0.0015 above it. PageRank has the largest effect on the χ of Centrality only at β 0.1, 0.2 and 0.3 (+0.2693, +0.3015, +0.2317). No subset ignites at β 0.4 or 0.5 (0 of 171 cells at each). For Centrality + refine most subsets still work: cells that ignite are 154, 148, 123, 118 and 76 of 171 at β 0.1 to 0.5, against 139, 101, 51, 0 and 0 for Centrality only. At β 0.5 every set with four or five distinct features ignites on all 3 pairs; of the 22 sets with three distinct features only 3 do (degree or ego-network size, with core number and PageRank); none with two. For Centrality + refine the full set is never more than 0.0043 below the best subset at any β. **Caution:** degree and ego-network size give equal columns, and float32 rounding still makes "equal" rows differ (45 of 225 twin cells on each side). Read two-feature results only as "ignites or not"; even then 2 of 225 twin cells of Centrality + refine differ (`exp_G7.tex`, Notes and Interpretation).

The summary in the slide deck: on these two graphs, centrality anchors plus Procrustes replace the adversarial step. On HepTh this is a planned test; every Google+ result is an early result until it is repeated on fresh pairs.

## 6. Where everything is

| What | Where | In this GitHub repo? |
|---|---|---|
| Method code | `src/adv_gd/`, `src/baselines/`, `src/beta_noise_generator/`, `src/ignition_grid/`; design notes `src/adv_gd/adv_gd_protocol.md`, `src/beta_noise_generator/perturbation_protocol.md` | yes |
| Ablation driver and seed files (G5, G7) | `scripts/g5_ablation_driver.py`, `scripts/g5_seed_files.py`; checks `scripts/composite_check.py`, `scripts/propagate_replay.py`, `scripts/propagate_frontier_check.py` | yes |
| SLURM job and submit scripts, container recipe | `scripts/moes-cluster-scripts/` (see its `README.md`) | yes |
| Run records | `results/runs/<run_id>/` (`record.json`, `ledger.json`, `stderr.log`, `diff.patch` if the tree was dirty); `results/runs/index.jsonl`; `results/runs/corrections.jsonl` | yes |
| As-run analysis scripts and their outputs (G4 to G7) | `analysis/` (see `analysis/README.md`) | yes |
| Record policy, proposal, Report 1 | `docs/experiment_logging_policy.md`, `docs/proposal.md`, `docs/Project_Report_1_Seed_Based_Seed_Free_.pdf` | yes |
| Logbook (methods, state, one file per experiment, run log, record index) and slide deck | a separate private Overleaf git project, cloned into `overleaf_writeups/`, which this repo ignores; main file `main.tex`; start with `state.tex`; folders `methods/` (`meth_*.tex`), `experiments/` (`exp_*.tex`), `slides/` (`slide_main.tex`) and `reports/`; `state.tex`, `records.tex` and `references.tex` sit beside `main.tex` | no |
| Run outputs, datasets, job logs, container image | the cluster working copy and `/data/mmyatmau/Graph-De-Anonymization/` (Section 7) | no |

The logbook is built on Overleaf; it has never been compiled on the cluster (there is no TeX there).

`results/runs/index.jsonl` has 3,683 lines, one per run. After overlaying `corrections.jsonl` (222 lines, each one a status change to exploratory), 723 records are confirmatory and 2,960 exploratory. A record is confirmatory only if a numeric prediction for it was written down before it ran; pair-generation records are confirmatory by design, because the generator checks the overlap (`docs/experiment_logging_policy.md`).

## 7. What is not kept in git

The bulky outputs are deliberately untracked (`.gitignore`). 65 of these files are over 100 MB, which is why they cannot be normal git files on GitHub. Sizes below are real file sizes (sum of bytes, measured 2026-12-08), not disk usage.

| What | Size | Where | Can it be rebuilt? How |
|---|---|---|---|
| `runs/` in total | 11,464.2 MB in 13,335 files | cluster working copy, repo root | in parts, see the next rows |
| Generated noisy pairs (`G1.edgelist`, `G2.edgelist`, `mapping.txt`, `stats.json`) | `.edgelist` files: 4,519.5 MB in 174 files | `runs/<root>/<pair>/` | **Exactly.** Rerun the generator with the same parent, β and pair seed (`00_generate_adv_gd_pairs_job.sh`, or `src/adv_gd/sweep.py --generate`, which calls `perturbation.py`). The logbook records pairs regenerated byte-identical to the originals (`exp_E3.tex`, Procedure, D4). Every record holds the SHA-256 of its pair files, so a rebuild can be checked. |
| GAE embeddings `Z1.npz`, `Z2.npz` | 6,052.6 MB in 138 files (all `.npz`: 6,245.6 MB in 260 files) | `runs/<root>/<pair>/` | **No, not exactly.** A GAE retrain with the same seed, inputs and node gave different embeddings and flipped two of three outcomes (χ 0.8404 to 0.0004, 0.0001 to 0.8279, 0.9049 to 0.8961; `exp_L2.tex`); the cause is not identified. The cached file is the artefact; records store its hash (`metrics.z1_sha256`, `z2_sha256`). Without these files, Adv-GD and Centrality + refine can only be rerun on new embeddings, which may give different χ. |
| Fingerprint caches (`composite_fingerprint_G*.npz`, the rest of the `.npz` above) | included above | `runs/<root>/<pair>/` | Yes, recomputed from the pair by `composite_centrality.py` (the centrality anchors depend only on the graphs; `exp_E3.tex`, Table E3.5) |
| Text outputs: predicted matchings `out_mapping_<run_id>.txt`, anchor lists, seed files, true mappings | `.txt`: 692.7 MB in 8,678 files | `runs/<root>/<pair>/` | By rerunning the run on the same pair (and the same embeddings where used). Propagation is deterministic: one mapping had the same SHA-256 under three hash seeds (`meth_advgd.tex`). Records hold the output hashes. |
| `.json` result files beside the outputs | 6.3 MB in 3,975 files | `runs/` | By rerunning the run; the tracked `record.json` is the evidence |
| Google+ source graph `gplus_combined.txt` | 1.3 GB (1,341,774,104 bytes) | repo root, cluster | Public download: SNAP ego-Gplus. SHA-256 `c3b6e5fa980c688ef783cd6afabc0c17a635e5e7ad8f3edf8396907d3f1ab451` (recomputed 2026-12-08; the same value is in the pair-generation records). |
| HepTh source `data/cit-HepTH/` | 38 MB in total; the used edge list `cit-HepTh.txt` is 5,576,851 bytes | `data/cit-HepTH/`, cluster | Public download from SNAP (URL in Section 3); `00_generate_pairs_job.sh` fetches `cit-HepTh.txt.gz` if absent. SHA-256 of `cit-HepTh.txt`: `556bd671a7a0e15bd6921d22d9599a17b53b41c6a46b766fbaf768f1d39643b2` (recomputed 2026-12-08). The rest of the folder is the abstracts archive (about 29,000 small files), not used. |
| Job logs (SLURM output, submit logs) | 587 MB | `/data/mmyatmau/Graph-De-Anonymization/logs` | No. Logs are not evidence under the record policy, but some logbook statements (run times of the propagation step, exact submit lines) cite them. |
| Container image `graph_deanon.sif` | 3,216,859,136 bytes | `/data/mmyatmau/Graph-De-Anonymization/graph_deanon.sif` | Approximately: `build_container.sh` from `container_report1.def` (pinned package versions). The stored definition hash is `5b287be47e49cfef6b6295b652ce88518aadaa4c70f853f9764fc7324416de98`. |
| The Adv-GD paper PDF | not measured | `docs/SeedFree_Li.etal.pdf`, local only (ignored) | Public: doi:10.1145/3340531.3411970 |

**Not kept at all:**
- The analysis scripts of the experiments before G4. `analysis/` holds G4 to G7 only.
- Some helper files of G4 to G7: slide-building and tex-editing scripts, `.orig` tex inputs, a pickle (`analysis/README.md`, "Not copied").
- The FB graph of the paper: never found.
- The logbook's old separate experiment logs were merged into the entries on 2026-11-16; their last copy is in the logbook's own git history (commit `6bc7c2d`), not in this repo.

## 8. How to reproduce

**Environment.** Every job runs inside one Apptainer image built from `scripts/moes-cluster-scripts/container_report1.def`: base `python:3.12-slim` plus `git`, with `networkx==3.7`, `numpy==2.5.3`, `scipy==1.18.1`, `matplotlib==3.11.2`, `torch==2.14.1` (`requirements.txt` pins the full set). The cluster has no Python newer than 3.6 outside the container, so the submit scripts and planners on the head node are standard-library Python 3.6. Jobs are SLURM batch jobs on partition `pleiades`. GPU jobs ask for one GPU of type RTX6000ADA or QUADRORTX6000 (the container's CUDA build has no kernels for the cluster's 1080Ti node); the Google+ runs of G4 and the G7 runs asked for RTX6000ADA only (`--constraint=RTX6000ADA`). `common.sh` sets `PYTHONHASHSEED` (default 0) in every job.

Build the image once (needs 64 GB):

```bash
sbatch --partition=pleiades --cpus-per-task=8 --mem=64G --time=1:30:00 \
  --job-name=build_gda --output=/data/$USER/Graph-De-Anonymization/logs/build_gda_%j.out \
  scripts/moes-cluster-scripts/build_container.sh
```

**Steps.** Run every submit command from the repo root. Each submit script has `--dry-run` to print its `sbatch` lines first. The commands below are the ones the logbook's Rerun sections give.

1. **Get the data.** Put `cit-HepTh.txt` in `data/cit-HepTH/` and `gplus_combined.txt` at the repo root (Section 7).
2. **Make the pairs.** HepTh, as in E1: `bash scripts/moes-cluster-scripts/submit_adv_gd_suite.sh --only pairs --betas "0.1 0.2 0.5" --pair-seeds "1 2"`. Google+, as in G4: `00_generate_adv_gd_pairs_job.sh --betas 0.6 0.7 0.8 --pair-seeds 0 1 2 --beta-mode nominal --out runs/pilot_gplus --dataset gplus` with `--time=06:00:00 --mem=64G`.
3. **Adv-GD.** HepTh, as in E1: `bash scripts/moes-cluster-scripts/submit_adv_gd_suite.sh --only adv_gd --status confirmatory --betas "0.1 0.2 0.5" --pair-seeds "1 2" --align-seeds "0 1 2 3"`. Google+, as in G4: `30_adv_gd_job.sh --betas <b> --pair-seeds 0 1 2 --beta-mode nominal --out runs/pilot_gplus --dataset gplus --align-seeds 0 --status exploratory`, array 0 to 2, `--constraint=RTX6000ADA --time=48:00:00 --mem=64G`. The first Adv-GD run on a pair trains and caches the embeddings; later runs read the cache.
4. **Centrality + refine.** HepTh, as in E3: `bash scripts/moes-cluster-scripts/submit_w_control.sh --group main_ge49 --status confirmatory` (groups `main_le36_b`, `main_le36_c`, `d4_a`, `d4_bc` for the rest; `--plan` lists them). Google+, as in G4: `33_adv_gd_w_control_job.sh --arms B --betas <b> --pair-seeds 0 1 2 --pair-root runs/pilot_gplus --dataset gplus --status exploratory --allow-incomplete-records --device cuda`, array 0 to 2, `--constraint=RTX6000ADA`, after the Adv-GD cells. It needs the cached embeddings of the pair.
5. **Centrality only.** CPU: `31_baselines_job.sh --method composite_centrality --betas <b> --pair-seeds 0 1 2 --beta-mode nominal --out <pair root> --dataset <hepth|gplus> --status exploratory`.
6. **Ablations (G5, G7).** `35_g5_ablation_job.sh`, one array task per pair. G7 Part H, side C (Centrality only): `--side C --stage 2 --dataset hepth --betas 0.1 0.2 0.3 0.4 0.5 --pair-seeds 0 1 2 --pair-root runs/sweep_nominal --status exploratory --feature-subsets all --entry G7`, array 0 to 14, 2 CPUs, 24 GB. Side B (Centrality + refine): the same with `--side B --device cuda` and one RTX6000ADA GPU. The full `sbatch` lines are in `exp_G7.tex` and `exp_G5.tex` (Rerun), and the submit scripts of G4 and G5 are in `analysis/submit/`.
7. **Records.** Each run writes its own record before doing any work and closes it even on failure: `results/runs/<run_id>/record.json` (code commit and dirty flag, environment, arguments, input and output hashes, metrics), plus one line in `results/runs/index.jsonl`. After a large array, rebuild the index from the record folders: `python src/adv_gd/provenance.py --collate`.
8. **Tables.** The analysis scripts that produced the logbook tables of G4 to G7 are in `analysis/`; `analysis/README.md` lists what each reads and writes. Paths inside them are hard-coded and must be edited before a rerun.

## 9. How to check a number

1. In the logbook source, every number has a `% source:` comment on the next line. `REC <run_id> <field>` means `results/runs/<run_id>/record.json`; `IDX` means `results/runs/index.jsonl` with `corrections.jsonl` overlaid; `LOG <file>` means a job log (not in git). The abbreviations are listed at the top of `main.tex` and `state.tex`.
2. Open the record. For example, the G1 row of `state.tex` cites `REC 20261109T0059Z_gplus_combined_b10_s3_18bd87b4 metrics.chi`; that record has `kind` `adv_gd` and `metrics.chi` 0.8187997…, which the logbook rounds to 0.8188.
3. Overlay the corrections. Records are never edited; a wrong label gets a line in `corrections.jsonl` (`run_id`, `field`, `old`, `new`, reason, dates), and the later line wins. With Python 3.6 or newer:

```python
import json
idx = {}
for line in open("results/runs/index.jsonl"):
    r = json.loads(line); idx[r["run_id"]] = r
for line in open("results/runs/corrections.jsonl"):
    c = json.loads(line)
    if c["run_id"] in idx:
        idx[c["run_id"]][c["field"]] = c["new"]
```

4. To find the records of an entry, filter by `kind`, `pair`, and the `note` field (for example G7 notes start with `G7 stage 2 row F`) or the `git` field. Each entry's Rerun section gives the exact query.

## 10. Known limits and open items

- **Small samples.** Three pairs per noise level; one GAE seed (cached embeddings) for almost everything; on Google+ one Adv-GD run per pair.
- **Google+ results are early results.** They need a repeat on fresh pairs. That repeat (G6) and the Google+ part of G7 are planned but not approved or run.
- **Determinism.** GAE retraining is not reproducible on the GPU (cause not found). On two HepTh pairs, earlier Centrality + refine records with the same seed anchors gave different refinement on the same GPU model; cause not found. float32 rounding makes "equal" feature rows differ (G7); a one-anchor difference of the same kind on a Google+ pair (G5) was not retested.
- **Rows chosen after the data.** Some ablation rows of G5 (stage 3 and its extension) were picked after earlier results were known.
- **Records from a dirty tree.** Some records carry a dirty flag: for example 43 of 44 E3 records (dirty only with other records) and 627 G7 records (only `index.jsonl`, which the running jobs appended to; no code file changed). The record's `diff.patch` shows the difference.
- **Labels.** The 9 Google+ pair records of G4 are labelled confirmatory while their cells are exploratory; not corrected. For row B8 of G5 the record field `anchor_precision` describes anchors that the row does not use (use `propagated_anchors_*`).
- **A faulty node.** On one cluster node CUDA failed inside the container and the code fell back to CPU without an error; four Google+ no-adversary cells of G3 ran there, and the effect on their χ is not measured.
- **Not run.** Locating the stop points on Google+ (β 0.65 and 0.75); a propagation test at β 0.8 from true anchors; more Adv-GD restarts at β 0.5 to 0.7; FB (never found); a test of the GAE itself.
- **Comparisons not made.** No other published method was run. One-shot matchers (methods that output a full matching without propagation) are named but not designed. The paper's Google+ numbers come from different embeddings (PyTorch-BigGraph, not a GAE), so our Google+ Adv-GD numbers are not a like-for-like fidelity check.
- **Other open items** (full list in `state.tex`, "Open items"): 3.4 to 3.6 percentage points of the E0 gap between Report 1's code and our propagator are not separated; the GAE cache lock across nodes is untested; the web app of the proposal is in progress in `frontend/` and `backend/` and is not described or tested here.
