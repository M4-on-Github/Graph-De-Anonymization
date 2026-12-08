"""src/ needs two things to import on Windows:
an empty `fcntl` module (src/adv_gd/adv_gd.py imports it at the top, and only
its cache lock uses it) and the src folders on sys.path (src imports its
modules by bare name).
"""
import contextlib
import io
import re
import sys
import threading
import time
import types
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent
REPO = BACKEND.parent
RAW_DATASETS = BACKEND / "raw-datasets"
VISUAL_DATASETS = REPO / "data" / "visualization"

sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
for sub in ("src/beta_noise_generator", "src/baselines", "src/adv_gd"):
    path = str(REPO / sub)
    if path not in sys.path:
        sys.path.insert(0, path)

from alignment import align, align_from_seeds, evaluate_anchors  # noqa: E402
from composite_centrality import FEATURES, candidate_recall, fingerprint, match  # noqa: E402
from embedding import gae_embed  # noqa: E402
from perturbation import load_parent, make_pair  # noqa: E402
from propagation import evaluate, propagate  # noqa: E402

BETA_MAX = 0.8
MIN_NODES = 8
GAE = {"dim": 16, "epochs": 200, "lr": 0.05}
ADV_CFG = {"n_restarts": 1, "disc_hidden": 256, "adv_epochs": 1, "adv_steps": 200}
SWEEP_LINE = re.compile(r"sweep\s+(\d+)\s+stage\s+(\d)\s+\+([\d,]+)")

METHODS = {
    "centrality": {
        "label": "Centrality only",
        "description": "Anchors from a six-feature centrality fingerprint (degree, clustering, "
                       "ego-network size, core number, PageRank, eigenvector), then propagation. "
                       "No neural network.",
        "slow": False,
        "steps": ["pair", "fingerprint", "anchors", "candidates", "propagate"],
    },
    "centrality_refine": {
        "label": "Centrality + refine",
        "description": "Centrality anchors fit a map W between GAE embeddings (Procrustes), "
                       "Adv-GD's refinement rounds improve the anchors, then propagation.",
        "slow": True,
        "steps": ["pair", "fingerprint", "embed", "align", "propagate"],
    },
    "adv_gd": {
        "label": "Adv-GD",
        "description": "The published method (Li et al., CIKM '20): GAE embeddings, an "
                       "adversarially trained map W, refinement rounds, then propagation.",
        "slow": True,
        "steps": ["pair", "embed", "align", "propagate"],
    },
    "g2ta": {
        "label": "G2TA",
        "description": "Probabilistic record linkage using structural features, calibrated "
                       "cosine scores, and one-to-one candidate resolution. Demo calibration "
                       "uses synthetic ground truth; real inputs need supplied seed pairs.",
        "slow": False,
        "steps": ["pair", "features", "calibrate", "score", "resolve"],
        "input_mode": "g2ta",
    },
}
ALIGN_METHODS = ("adv_gd", "centrality_refine")


class ApiError(Exception):
    def __init__(self, status, error, message, field=None):
        super().__init__(message)
        self.status = status
        self.error = error
        self.message = message
        self.field = field

    def to_json(self):
        body = {"error": self.error, "message": self.message}
        if self.field:
            body["field"] = self.field
        return body


def _dataset_paths():
    paths = {}
    for root in (RAW_DATASETS, VISUAL_DATASETS):
        if root.is_dir():
            for path in root.glob("*.txt"):
                paths.setdefault(path.stem, path)
    return paths


def graph_names():
    return sorted(_dataset_paths())


def dataset_path(graph):
    path = _dataset_paths().get(graph)
    if path is None:
        raise ApiError(404, "not_found", f"Unknown graph {graph!r}.", "graph")
    return path


def parse_pair_inputs(body):
    if not isinstance(body, dict):
        raise ApiError(400, "bad_request", "The request body must be a JSON object.")
    graph = body.get("graph")
    if graph not in graph_names():
        raise ApiError(400, "bad_request", f"Unknown graph {graph!r}.", "graph")
    try:
        beta = float(body.get("beta"))
    except (TypeError, ValueError):
        raise ApiError(400, "bad_request", "beta must be a number.", "beta")
    if not 0.0 <= beta <= BETA_MAX:
        raise ApiError(400, "bad_request", f"beta must be in [0, {BETA_MAX}].", "beta")
    pair_seed = _int_field(body, "pair_seed", 0)
    return {"graph": graph, "beta": round(beta, 4), "pair_seed": pair_seed}


def parse_method(body, allowed):
    method = body.get("method")
    if method not in allowed:
        raise ApiError(400, "bad_request", f"method must be one of {list(allowed)}.", "method")
    return method


def parse_gae_seed(body):
    return _int_field(body, "gae_seed", 0)


def _int_field(body, name, default):
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ApiError(400, "bad_request", f"{name} must be a non-negative integer.", name)
    return value


def _key(inputs):
    return inputs["graph"], inputs["beta"], inputs["pair_seed"]


def _inputs(key):
    graph, beta, pair_seed = key
    return {"graph": graph, "beta": beta, "pair_seed": pair_seed}


@lru_cache(maxsize=None)
def _parent(graph):
    return load_parent(dataset_path(graph), verbose=False)


@lru_cache(maxsize=64)
def _pair(key):
    graph, beta, pair_seed = key
    made = make_pair(_parent(graph), beta, seed=pair_seed)
    Ga, Gu = made["Ga"], made["Gu"]
    if min(Ga.number_of_nodes(), Gu.number_of_nodes()) < MIN_NODES:
        raise ApiError(400, "bad_request",
                       f"The pair has fewer than {MIN_NODES} nodes in a copy. Use a lower beta.", "beta")
    return {
        "Ga": Ga,
        "Gu": Gu,
        "truth": dict(made["pairs"]),
        "stats": made["stats"],
    }


@lru_cache(maxsize=64)
def _params(key):
    pair = _pair(key)
    n = min(pair["Ga"].number_of_nodes(), pair["Gu"].number_of_nodes())
    return {
        "n_anch": n,
        "m": n,
        "csls_k": min(5, n - 1),
        "n_adv": n,
        "dim": GAE["dim"],
        "gae_epochs": GAE["epochs"],
    }


@lru_cache(maxsize=64)
def _fingerprints(key):
    pair = _pair(key)
    nodes_a, nodes_u = list(pair["Ga"].nodes()), list(pair["Gu"].nodes())
    return nodes_a, fingerprint(pair["Ga"], nodes_a), nodes_u, fingerprint(pair["Gu"], nodes_u)


@lru_cache(maxsize=64)
def _centrality(key):
    t0 = time.time()
    pair, params = _pair(key), _params(key)
    nodes_a, Fa, nodes_u, Fu = _fingerprints(key)
    m = match(Fa, nodes_a, Fu, nodes_u, pair["Ga"], pair["Gu"], n_anch=params["n_anch"],
              m=params["m"], csls_k=params["csls_k"], verbose=False)
    return {"anchors": m["anchors"], "candidates": m["candidates"], "seconds": time.time() - t0}


@lru_cache(maxsize=32)
def _embeddings(key, gae_seed):
    t0 = time.time()
    pair, params = _pair(key), _params(key)
    Za, nodes_a = gae_embed(pair["Ga"], dim=params["dim"], epochs=params["gae_epochs"], lr=GAE["lr"],
                            seed=gae_seed, device="cpu", verbose=False)
    Zu, nodes_u = gae_embed(pair["Gu"], dim=params["dim"], epochs=params["gae_epochs"], lr=GAE["lr"],
                            seed=gae_seed, device="cpu", verbose=False)
    return {"Za": Za, "nodes_a": nodes_a, "Zu": Zu, "nodes_u": nodes_u, "seconds": time.time() - t0}


@lru_cache(maxsize=32)
def _alignment(key, method, gae_seed):
    t0 = time.time()
    pair, params, emb = _pair(key), _params(key), _embeddings(key, gae_seed)
    truth = pair["truth"]
    rounds = []

    def on_round(rnd, pairs):
        rounds.append({"round": rnd, "found": len(pairs),
                       "correct": sum(1 for a, u in pairs if truth.get(a) == u)})

    if method == "adv_gd":
        res = align(emb["Za"], emb["nodes_a"], emb["Zu"], emb["nodes_u"], pair["Ga"], pair["Gu"],
                    n_adv=params["n_adv"], n_anch=params["n_anch"], m=params["m"],
                    cfg={**ADV_CFG, "csls_k": params["csls_k"]}, seed=gae_seed, device="cpu", verbose=False)
    else:
        seeds = _centrality(key)["anchors"]
        if not seeds:
            raise ApiError(400, "bad_request", "Centrality found no anchors to start from.", "graph")
        res = align_from_seeds(emb["Za"], emb["nodes_a"], emb["Zu"], emb["nodes_u"], pair["Ga"],
                               pair["Gu"], n_anch=params["n_anch"], m=params["m"],
                               seed_pairs=seeds, cfg={"csls_k": params["csls_k"]}, device="cpu",
                               verbose=False, on_round=on_round)
    return {"W": res["W"], "anchors": res["anchors"], "candidates": res["candidates"],
            "rounds": rounds, "seconds": time.time() - t0}


_capture_lock = threading.Lock()


def _propagate_with_sweeps(Ga, Gu, anchors, candidates):
    log = io.StringIO()
    with _capture_lock, contextlib.redirect_stderr(log), contextlib.redirect_stdout(io.StringIO()):
        mapping = propagate(Ga, Gu, anchors, candidates, verbose=True)
    counts = [(int(s), int(f), int(n.replace(",", ""))) for s, f, n in SWEEP_LINE.findall(log.getvalue())]
    order = list(mapping.items())
    start = len(order) - sum(n for _, _, n in counts)
    sweeps, pos = [], start
    for sweep, stage, n in counts:
        sweeps.append({"sweep": sweep, "stage": stage, "added": order[pos:pos + n]})
        pos += n
    return mapping, order[:start], sweeps


@lru_cache(maxsize=64)
def _propagation(key, method, gae_seed):
    t0 = time.time()
    pair = _pair(key)
    source = _centrality(key) if method == "centrality" else _alignment(key, method, gae_seed)
    mapping, kept, sweeps = _propagate_with_sweeps(pair["Ga"], pair["Gu"], source["anchors"],
                                                   source["candidates"])
    score = evaluate(mapping, pair["truth"], pair["stats"].get("matchable_nodes"))
    return {"anchors": kept, "sweeps": sweeps, "score": score,
            "seconds": source["seconds"] + time.time() - t0}


def _a(node):
    return f"a:{node}"


def _u(node):
    return f"u:{node}"


def _match_pair(a, u, truth):
    return [_a(a), _u(u), truth.get(a) == u]


def _cy_graph(G, other, to_other, prefix):
    nodes = [{"data": {"id": f"{prefix}{n}", "label": str(n)}} for n in G.nodes()]
    edges = []
    for x, y in G.edges():
        x2, y2 = to_other.get(x), to_other.get(y)
        shared = x2 is not None and y2 is not None and other.has_edge(x2, y2)
        edges.append({"data": {"id": f"{prefix}{x}-{y}", "source": f"{prefix}{x}",
                               "target": f"{prefix}{y}", "shared": shared}})
    return {"nodes": nodes, "edges": edges}


def _anchor_summary(anchors, truth):
    score = evaluate_anchors(anchors, truth)
    return {"anchors": [_match_pair(a, u, truth) for a, u in anchors], "found": score["found"],
            "correct": score["correct"], "precision": _number(score["precision"])}


def _number(x):
    x = float(x)
    return None if x != x else x


def _params_json(key, method):
    p = _params(key)
    if method == "centrality":
        return {k: p[k] for k in ("n_anch", "m", "csls_k")}
    return {k: p[k] for k in ("n_anch", "m", "csls_k", "n_adv", "dim", "gae_epochs")}


def list_graphs():
    graphs = []
    for name in graph_names():
        G = _parent(name)
        graphs.append({"name": name, "nodes": G.number_of_nodes(), "edges": G.number_of_edges()})
    return {"graphs": graphs}


def list_methods():
    return {"methods": METHODS}


def pair_result(inputs):
    key = _key(inputs)
    pair = _pair(key)
    truth = pair["truth"]
    back = {u: a for a, u in truth.items()}
    s = pair["stats"]
    return {
        "inputs": _inputs(key),
        "Ga": _cy_graph(pair["Ga"], pair["Gu"], truth, "a:"),
        "Gu": _cy_graph(pair["Gu"], pair["Ga"], back, "u:"),
        "truth": [[_a(a), _u(u)] for a, u in truth.items()],
        "stats": {
            "nodes_a": pair["Ga"].number_of_nodes(),
            "nodes_u": pair["Gu"].number_of_nodes(),
            "edges_a": s["edges_a"],
            "edges_u": s["edges_u"],
            "shared_edges": s["shared_edges"],
            "overlap_ratio": s["overlap_ratio"],
            "matchable_nodes": s["matchable_nodes"],
        },
    }


def fingerprint_result(inputs):
    key = _key(inputs)
    nodes_a, Fa, nodes_u, Fu = _fingerprints(key)
    return {
        "inputs": _inputs(key),
        "features": list(FEATURES),
        "a": {_a(n): [float(v) for v in Fa[i]] for i, n in enumerate(nodes_a)},
        "u": {_u(n): [float(v) for v in Fu[i]] for i, n in enumerate(nodes_u)},
    }


def anchors_result(inputs, method):
    if method != "centrality":
        raise ApiError(400, "bad_request",
                       f"{method} gets its anchors from alignment. Use POST /align.", "method")
    key = _key(inputs)
    truth = _pair(key)["truth"]
    return {"inputs": _inputs(key), "method": method,
            "params": {k: _params(key)[k] for k in ("n_anch", "csls_k")},
            **_anchor_summary(_centrality(key)["anchors"], truth)}


def candidates_result(inputs):
    key = _key(inputs)
    pair = _pair(key)
    truth = pair["truth"]
    candidates = _centrality(key)["candidates"]
    recall = candidate_recall(candidates, truth, pair["Gu"])["candidate_recall"]
    return {
        "inputs": _inputs(key),
        "params": {"m": _params(key)["m"], "top": 10},
        "candidates": {_a(a): [[_u(u), truth.get(a) == u] for u in us] for a, us in candidates.items()},
        "recall": _number(recall),
    }


def _projection(Z, nodes, prefix):
    X = np.asarray(Z, dtype=np.float64)
    X = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    P = X @ vt[:2].T
    return {f"{prefix}{n}": [float(P[i, 0]), float(P[i, 1])] for i, n in enumerate(nodes)}


def embed_result(inputs, gae_seed):
    key = _key(inputs)
    emb = _embeddings(key, gae_seed)
    params = _params(key)
    return {
        "inputs": _inputs(key), "gae_seed": gae_seed, "dim": params["dim"],
        "epochs": params["gae_epochs"],
        "projection": {"a": _projection(emb["Za"], emb["nodes_a"], "a:"),
                       "u": _projection(emb["Zu"], emb["nodes_u"], "u:")},
        "seconds": emb["seconds"],
    }


def align_result(inputs, method, gae_seed):
    key = _key(inputs)
    res = _alignment(key, method, gae_seed)
    truth = _pair(key)["truth"]
    return {
        "inputs": _inputs(key), "method": method, "gae_seed": gae_seed,
        "W": res["W"].tolist(),
        **_anchor_summary(res["anchors"], truth),
        "rounds": res["rounds"],
        "seconds": res["seconds"],
    }


def propagate_result(inputs, method, gae_seed):
    key = _key(inputs)
    res = _propagation(key, method, gae_seed)
    truth = _pair(key)["truth"]
    score = res["score"]
    return {
        "inputs": _inputs(key), "method": method,
        "params": _params_json(key, method),
        "anchors": [_match_pair(a, u, truth) for a, u in res["anchors"]],
        "sweeps": [{"sweep": s["sweep"], "stage": s["stage"],
                    "added": [_match_pair(a, u, truth) for a, u in s["added"]]} for s in res["sweeps"]],
        "mapped": score["mapped"], "correct": score["correct"],
        "chi": _number(score["chi"]), "gamma": _number(score["gamma"]),
        "seconds": res["seconds"],
    }


def deanonymize_result(inputs, method, gae_seed):
    anchors = anchors_result(inputs, method) if method == "centrality" else align_result(inputs, method, gae_seed)
    return {"pair": pair_result(inputs), "anchors": anchors,
            "propagate": propagate_result(inputs, method, gae_seed)}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Jobs:
    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="deanon-job")
        self._jobs = {}
        self._lock = threading.Lock()

    def submit(self, step, fn, *args):
        job_id = uuid.uuid4().hex[:12]
        job = {"job_id": job_id, "status": "queued", "step": step, "created": _now(),
               "finished": None, "result": None, "error": None}
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run, job, fn, args)
        return {"job_id": job_id, "status": "queued", "poll": f"/jobs/{job_id}"}

    def _run(self, job, fn, args):
        job["status"] = "running"
        try:
            job["result"] = fn(*args)
            job["status"] = "done"
        except ApiError as e:
            job["error"] = e.to_json()
            job["status"] = "failed"
        except Exception as e:
            job["error"] = {"error": "job_failed", "message": f"{type(e).__name__}: {e}"}
            job["status"] = "failed"
        job["finished"] = _now()

    def get(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise ApiError(404, "not_found", f"No job {job_id!r}.")
        return dict(job)


jobs = Jobs()
