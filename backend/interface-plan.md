# Backend interface for the de-anonymization methods

The frontend selects a graph, a noise level and a method. The backend runs the method with the code in `src/` and sends the result to the frontend. Then the frontend renders the result.

## Decisions

1. The backend uses the functions in `src/`. It does not copy or rewrite the algorithms.
2. Do not change `src/`. All new code goes in `backend/`.
3. The results of the app do not have to agree with the research records. The research runs used Linux and the cluster. The app runs on Windows, and the methods must only work.

The backend uses `src/` because:
- The adapter is one file of about 100 to 150 lines. A rewrite is about 2,500 lines of `src/` code, and the team must test each line again.
- The functions in `src/` agree with the steps of the methods. Thus, each step can be a different API endpoint (see "API design").
- The project keeps one copy of each algorithm.

The adapter uses the low-level functions only. It does not use the `run()` and `main()` functions, because these functions read pair folders and write run records.

## Evidence that `src/` works on Windows

The test script `try_src_windows.py` ran on Windows with Python from miniconda (torch, networkx, scipy). The test did not change `src/` (`git status` showed no change in `src/`). The script loaded `backend/raw-datasets/facebook_test0.txt` (359 nodes, 1,250 edges) and ran Centrality only.

| Noise level | Anchors | Mapped | Correct | Chi | Time |
|---|---|---|---|---|---|
| 0.1 | 45 | 55 | 29 | 0.085 | 0.7 s |
| 0.3 | 41 | 49 | 6 | 0.020 | 0.2 s |

Chi is low on this small graph. The anchor and candidate counts are first estimates (see "Problems and workarounds", item 3).

The script `try_sweeps.py` showed that the adapter can get the mapping after each propagation sweep (see "Propagation sweeps"). The two scripts are in the Hermes scratch folder. Step 1 of "Order of work" moves them to `backend/tests/`.

## Problems and workarounds

1. **`fcntl` import.** `src/adv_gd/adv_gd.py:25` imports `fcntl`. This module is only on Linux and macOS. `src/baselines/common.py` imports `adv_gd`, thus Centrality only also stops on Windows. Workaround: before the adapter imports `src`, it puts an empty `fcntl` module in `sys.modules`. Only `_cache_lock` (`adv_gd.py:116`) uses `fcntl`, and the adapter does not use `_cache_lock`.
2. **Imports.** Each module in `src/` adds its folder to `sys.path` and imports other modules by name (`from alignment import ...`). The adapter adds `src/adv_gd`, `src/baselines` and `src/beta_noise_generator` to `sys.path` one time, at the top of the file.
3. **Parameters for large graphs.** `DATASETS` in `src/adv_gd/adv_gd.py:61` gives `n_anch` 400 to 5,000 and `m` 5,000 to 50,000. The graphs in `backend/raw-datasets/` have about 1,000 edges. The adapter sets `n_anch = min(400, n // 4)` and `m = n`. In these formulas, `n` is the number of nodes in the smaller copy. The response gives the values that the adapter used.
4. **Progress text.** Many functions write progress text when `verbose=True` (the default). The adapter sets `verbose=False`. Only the propagation sweep step reads this text (see "Propagation sweeps").

## Functions that the adapter uses

| Step | Function | File |
|---|---|---|
| Load an edge list | `load_parent(path, verbose=False)` | `src/beta_noise_generator/perturbation.py:85` |
| Make a noisy pair | `make_pair(G, beta, seed)` gives `Ga`, `Gu`, `pairs` (truth), `stats` | `src/beta_noise_generator/perturbation.py:232` |
| Fingerprint for each node | `fingerprint(G, nodes)` | `src/baselines/composite_centrality.py:128` |
| Centrality anchors and candidate lists | `match(Fa, nodes_a, Fu, nodes_u, Ga, Gu, n_anch, m, csls_k)` | `src/baselines/composite_centrality.py:414` |
| GAE embeddings | `gae_embed(G, dim, epochs, seed)` gives `(Z, nodes)` | `src/adv_gd/embedding.py:141` |
| Adv-GD alignment | `align(...)` gives `W`, `anchors`, `candidates` | `src/adv_gd/alignment.py:410` |
| Centrality + refine alignment | `align_from_seeds(..., seed_pairs, on_round=...)` | `src/adv_gd/alignment.py:478` |
| Anchor score | `evaluate_anchors(anchors, truth)` | `src/adv_gd/alignment.py:555` |
| Propagation | `propagate(Ga, Gu, anchors, candidates)` gives the mapping | `src/adv_gd/propagation.py:115` |
| Chi and gamma | `evaluate(mapping, truth, matchable)` | `src/adv_gd/propagation.py:286` |

## API design

```mermaid
flowchart LR
  subgraph FE[frontend]
    UI[graph, noise level, method]
  end
  subgraph BE[backend/app.py]
    R1[GET /graphs]
    R2[GET /methods]
    R3[POST /pair]
    R4[POST /fingerprint]
    R5[POST /anchors]
    R6[POST /candidates]
    R7[POST /embed]
    R8[POST /align]
    R9[POST /propagate]
    R10[POST /deanonymize]
    R11[GET /jobs/id]
  end
  subgraph AD[backend/deanon.py]
    C[(cache, key = request inputs)]
    Q[job thread]
  end
  subgraph SRC[src, not changed]
    S1[load_parent, make_pair]
    S2[fingerprint, match]
    S3[gae_embed]
    S4[align, align_from_seeds]
    S5[propagate, evaluate]
  end
  UI -- "request: PairInputs, method, gae_seed" --> BE
  BE -. "response: result object, JobAccepted or ApiError" .-> UI
  R1 & R2 & R3 & R4 & R5 & R6 & R9 & R10 --> C
  R7 & R8 --> Q --> C
  R11 --> Q
  Q -. "Job with result" .-> R11
  C --> S1 & S2 & S3 & S4 & S5
  S1 & S2 & S3 & S4 & S5 -. "graphs, arrays, dicts" .-> C
  C -. "result object (JSON)" .-> BE
```

The two sequences below show the requests and the responses of a fast step and a slow step.

```mermaid
sequenceDiagram
  participant FE as frontend
  participant API as app.py
  participant AD as deanon.py
  participant S as src
  FE->>API: POST /propagate {graph, beta, pair_seed, method: centrality}
  API->>AD: propagate_step(inputs)
  AD->>AD: cache lookup (pair, anchors)
  AD->>S: make_pair, fingerprint, match, propagate, evaluate
  S-->>AD: Ga, Gu, truth, anchors, mapping, chi, gamma
  AD-->>API: PropagateResult
  API-->>FE: 200 PropagateResult
  FE->>API: POST /align {graph, beta, pair_seed, method: adv_gd, gae_seed}
  API->>AD: start job
  API-->>FE: 202 JobAccepted {job_id, poll}
  AD->>S: gae_embed x2, align
  FE->>API: GET /jobs/<id>
  API-->>FE: 200 Job {status: running, result: null}
  S-->>AD: W, anchors, candidates
  FE->>API: GET /jobs/<id>
  API-->>FE: 200 Job {status: done, result: AlignResult}
```

### Requests and cache

Each request contains all of its inputs: `graph`, `beta`, `pair_seed`, and for some steps `method` and `gae_seed`. The backend keeps no session. The same inputs give the same pair and the same result. Thus, the adapter keeps results in a cache, and the inputs are the key. A step request uses the cache for the earlier steps. For example, `/anchors` uses the pair from `/pair`.

### Endpoints

Each endpoint gives one response object. "Response objects" gives the fields of each object.

| Route | Request body | Response (HTTP status) | Speed |
|---|---|---|---|
| `GET /graphs` | | `GraphList` (200) | fast |
| `GET /methods` | | `MethodList` (200) | fast |
| `POST /pair` | `PairInputs` | `PairResult` (200) | fast |
| `POST /fingerprint` | `PairInputs` | `FingerprintResult` (200) | fast |
| `POST /anchors` | `PairInputs`, `method` | `AnchorResult` (200) | fast for Centrality only |
| `POST /candidates` | `PairInputs` | `CandidateResult` (200) | fast |
| `POST /embed` | `PairInputs`, `gae_seed` | `JobAccepted` (202). The job result is `EmbedResult` | slow (job) |
| `POST /align` | `PairInputs`, `method`, `gae_seed` | `JobAccepted` (202). The job result is `AlignResult` | slow (job) |
| `POST /propagate` | `PairInputs`, `method`, `gae_seed` | `PropagateResult` (200), or `JobAccepted` (202) for a slow method | as the method |
| `POST /deanonymize` | `PairInputs`, `method`, `gae_seed` | `DeanonymizeResult` (200), or `JobAccepted` (202) for a slow method | as the method |
| `GET /jobs/<id>` | | `Job` (200). The `result` field contains the result object of the step | fast |
| all routes | | `ApiError` (400, 404 or 500) | |

`/deanonymize` and the step endpoints use the same adapter functions. Thus, the two paths give the same result for the same inputs.

`GET /methods` gives the same format as `graph-methods.json`, because `SelectMethod.jsx` reads this format. The route `/graph-methods.json` also stays and gives the same response.

### Response objects

The types below use TypeScript format. The adapter makes these objects from the values that `src` gives.

```ts
// Shared types
type PairInputs = { graph: string; beta: number; pair_seed: number }
type NodeId = string               // "a:17" is node 17 of Ga, "u:203" is node 203 of Gu
type CyNode = { data: { id: NodeId; label: string } }
type CyEdge = { data: { id: string; source: NodeId; target: NodeId; shared: boolean } }
type CyGraph = { nodes: CyNode[]; edges: CyEdge[] }
type MatchPair = [a: NodeId, u: NodeId, correct: boolean]
type ApiError = { error: "bad_request" | "not_found" | "job_failed" | "internal"; message: string; field?: string }

// Catalog
type GraphList = { graphs: { name: string; nodes: number; edges: number }[] }
type MethodList = { methods: Record<"centrality" | "adv_gd" | "centrality_refine",
                    { label: string; description: string; slow: boolean; steps: string[] }> }

// Steps
type PairResult = {
  inputs: PairInputs
  Ga: CyGraph
  Gu: CyGraph
  truth: [a: NodeId, u: NodeId][]
  stats: { nodes_a: number; nodes_u: number; edges_a: number; edges_u: number;
           shared_edges: number; overlap_ratio: number; matchable_nodes: number }
}
type FingerprintResult = {
  inputs: PairInputs
  features: ["degree", "clustering", "egonet_size", "k_core", "pagerank", "eigenvector"]
  a: Record<NodeId, number[]>      // six z-scored values, in the order of `features`
  u: Record<NodeId, number[]>
}
type AnchorResult = {
  inputs: PairInputs; method: "centrality"
  params: { n_anch: number; csls_k: number }
  anchors: MatchPair[]; found: number; correct: number; precision: number
}
type CandidateResult = {
  inputs: PairInputs
  params: { m: number; top: 10 }
  candidates: Record<NodeId, [u: NodeId, correct: boolean][]>
  recall: number                    // share of lists that contain the true partner
}
type EmbedResult = {
  inputs: PairInputs; gae_seed: number; dim: number; epochs: number
  projection: { a: Record<NodeId, [x: number, y: number]>; u: Record<NodeId, [x: number, y: number]> }
  seconds: number
}
type AlignResult = {
  inputs: PairInputs; method: "adv_gd" | "centrality_refine"; gae_seed: number
  W: number[][]                     // dim x dim
  anchors: MatchPair[]; found: number; correct: number; precision: number
  rounds: { round: number; found: number; correct: number }[]   // empty for adv_gd
  seconds: number
}
type PropagateResult = {
  inputs: PairInputs; method: string
  params: Record<string, number>
  anchors: MatchPair[]
  sweeps: { sweep: number; stage: 0 | 1; added: MatchPair[] }[]
  mapped: number; correct: number; chi: number; gamma: number
  seconds: number
}
type DeanonymizeResult = {
  pair: PairResult
  anchors: AnchorResult | AlignResult
  propagate: PropagateResult
}

// Jobs
type JobAccepted = { job_id: string; status: "queued"; poll: string }   // poll = "/jobs/<id>"
type Job = {
  job_id: string
  status: "queued" | "running" | "done" | "failed"
  step: "embed" | "align" | "propagate" | "deanonymize"
  created: string; finished: string | null
  result: EmbedResult | AlignResult | PropagateResult | DeanonymizeResult | null
  error: ApiError | null
}
```

Notes on the objects:
- The two copies use the same node names (`"0"` to `"n-1"`, from `relabel_random` in `perturbation.py`). Thus, the adapter adds the prefix `a:` or `u:` to each node name. Then the two copies can be in one Cytoscape graph.
- `CyNode` and `CyEdge` use the format of `backend/cyto-datasets/*.json`. The adapter adds `shared` to each edge. `shared` is true when the edge is in the two copies.
- `correct` in `MatchPair` comes from the truth of the pair. Each copy is made from a parent graph, thus the truth is always known in this app.
- `projection` in `EmbedResult` is a 2D projection of the GAE embeddings. The adapter calculates it with NumPy (principal components).
- `features` uses the names of `FEATURES` in `src/baselines/composite_centrality.py:65`.

### Propagation sweeps

`propagate` does all sweeps in one call and has no callback. The adapter gets the result of each sweep from two properties of `propagate`:
- The mapping keeps the order in which propagation accepted the pairs.
- With `verbose=True`, `propagate` writes the number of new pairs of each sweep (`sweep 1 stage 0 +81`).

The adapter runs `propagate` one time, reads the counts, and divides the mapping into one part for each sweep. `try_sweeps.py` compared each part with a different run that stopped after the same number of sweeps (`max_sweeps=k`). All parts were equal:
- Noise level 0.0: 78 anchors, then sweeps added 81, 2, 0, 0.
- Noise level 0.1: 45 anchors, then sweeps added 8, 1, 0, 1, 0.

The API cannot show the scores and margins in a sweep. To show these values, the adapter must copy the loop of `propagate` (about 150 lines). This is not in the plan.

## Files

```
backend/
  deanon.py                     new: the adapter (imports, cache, steps, jobs, JSON format)
  app.py                        add the routes in "API design"
  graphing/graph-methods.json   replace the placeholders with the three methods
  tests/                        new: try_src_windows.py, try_sweeps.py, route tests
  runs/                         new, gitignored: job results
```

The app does not write to `results/runs/`.

## Frontend changes

- `SelectMethod.jsx`: no change. It shows all methods in the methods response.
- Add a noise level control (0.0 to 0.8) and a pair seed field.
- `Graph.jsx`: render `Ga` and `Gu` side by side. Connect the mapped nodes. Show correct pairs in green and incorrect pairs in red. Show chi and gamma.
- Add a sweep control that shows the mapping after each sweep.
- For a slow method, show the job status. Get the status again each second.

## Order of work

Each step has a check. Do not start the next step before the check gives PASS.

1. **Adapter and Centrality only.** Write the imports, the `fcntl` workaround, `load_graph`, `make_noisy_pair` and `run_centrality`. Move the two test scripts to `backend/tests/`. Check: the two scripts give the values in "Evidence" again.
2. **Step endpoints for Centrality only.** Add `/graphs`, `/methods`, `/pair`, `/fingerprint`, `/anchors`, `/candidates`, `/propagate` and `/deanonymize`. Check: each route gives a response. An unknown graph or a noise level out of the range 0 to 0.8 gives 400. The same request two times gives the same response.
3. **Frontend for Centrality only.** Add the noise level control, the two graphs, the colors, chi and the sweep control. Check: in the browser, select a graph, a noise level and the method. Then step through the sweeps.
4. **Slow methods.** Add the job thread, `/embed`, `/align`, `/jobs/<id>`, Adv-GD and Centrality + refine. Check: the two methods finish on the demo graphs on a CPU. The job status changes from `running` to `done`.
5. **Parameters for small graphs.** Try different `n_anch` and `m` values on the demo graphs. Check: write the values and their chi in this file.

## G2TA integration

G2TA is integrated as a parallel method pipeline. It does not reuse the
`/pair` -> `/anchors` -> `/propagate` sequence because its semantics differ:
it creates one shuffled copy, calibrates a structural-feature score, and
resolves one-to-one links with a score gap.

The implementation keeps the G2TA source in `src/G2TA/` and adds the adapter
in `backend/g2ta_adapter.py`. The adapter imports the reusable functions from
G2TA rather than calling its CLI or copying its algorithm. The API exposes:

```text
POST /g2ta/run
```

with `graph`, `edge_noise`, `seed`, `graph_type`, `noise_mode`,
`calibration_fraction`, `bandwidth`, and `min_gap`. The response contains the
two Cytoscape graphs, calibration pairs, top candidates, accepted links,
metrics, and stage timings. The existing `Jobs` system can wrap this route
later if larger graphs need background execution.

The graph catalog now includes the five files in `data/visualization/`.
Those graphs are useful for the demo, but G2TA's current calibration pairs are
sampled from synthetic ground truth. The UI must label that as demo
calibration; real uploaded graphs will need user-provided seed pairs.

The frontend exposes G2TA-specific controls for graph direction, directed
noise mode, calibration fraction, and minimum score gap. It renders the
calibration pairs and resolved links through the existing Cytoscape match
view. G2TA currently reports stage-level progress; detailed per-candidate
streaming is intentionally deferred so the algorithm remains unchanged.

## Open questions

1. Can users upload a graph, or only select a graph from `raw-datasets/`? Upload adds file limits and input checks.
2. Can the frontend also accept a pair with its truth (two graphs and a mapping file)?
3. Must the backend run on a computer that has no torch? `match` uses torch for CSLS. Thus, Centrality only also uses torch.
