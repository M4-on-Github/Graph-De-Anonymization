"""Backend adapter for the G2TA probabilistic record-linkage method.

G2TA has different input semantics from the existing beta-pair methods: it
constructs one anonymized copy, calibrates scores from known pairs, and then
resolves a one-to-one assignment.  Keep that pipeline here while reusing the
implementation in ``src/G2TA``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from random import Random
from time import perf_counter

import networkx as nx
import numpy as np

BACKEND = Path(__file__).resolve().parent
REPO = BACKEND.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from deanon import ApiError, dataset_path, graph_names  # noqa: E402
from src.G2TA.g2ta_main import build_feature_table, make_shuffled_graph  # noqa: E402
from src.G2TA.probabilistic_record_linkage import (  # noqa: E402
    cosine_similarity_matrix,
    resolve_links,
    score_candidate_pairs,
)

MAX_EDGE_NOISE = 1.0
TOP_CANDIDATES = 10


def _number(value):
    value = float(value)
    return None if not np.isfinite(value) else value


def _int_field(body, name, default=0):
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ApiError(400, "bad_request", f"{name} must be a non-negative integer.", name)
    return value


def parse_inputs(body):
    """Validate and normalize a G2TA request."""
    if not isinstance(body, dict):
        raise ApiError(400, "bad_request", "The request body must be a JSON object.")

    graph = body.get("graph")
    if graph not in graph_names():
        raise ApiError(400, "bad_request", f"Unknown graph {graph!r}.", "graph")
    dataset_path(graph)  # Validate the path before starting a job.

    raw_noise = body.get("edge_noise", body.get("beta", 0.0))
    try:
        edge_noise = float(raw_noise)
    except (TypeError, ValueError):
        raise ApiError(400, "bad_request", "edge_noise must be a number.", "edge_noise")
    if not 0.0 <= edge_noise <= MAX_EDGE_NOISE:
        raise ApiError(400, "bad_request", "edge_noise must be in [0, 1].", "edge_noise")

    graph_type = body.get("graph_type", "undirected")
    if graph_type not in ("directed", "undirected"):
        raise ApiError(400, "bad_request", "graph_type must be directed or undirected.", "graph_type")

    noise_mode = body.get("noise_mode", "individual")
    if noise_mode not in ("individual", "reciprocal", "density"):
        raise ApiError(400, "bad_request",
                       "noise_mode must be individual, reciprocal, or density.", "noise_mode")
    if graph_type == "undirected" and noise_mode != "individual":
        raise ApiError(400, "bad_request",
                       "reciprocal and density noise modes require a directed graph.", "noise_mode")

    raw_fraction = body.get("calibration_fraction", 0.2)
    try:
        calibration_fraction = float(raw_fraction)
    except (TypeError, ValueError):
        raise ApiError(400, "bad_request",
                       "calibration_fraction must be a number.", "calibration_fraction")
    if not 0.0 < calibration_fraction < 1.0:
        raise ApiError(400, "bad_request",
                       "calibration_fraction must be between 0 and 1.", "calibration_fraction")

    raw_bandwidth = body.get("bandwidth", 0.02)
    try:
        bandwidth = float(raw_bandwidth)
    except (TypeError, ValueError):
        raise ApiError(400, "bad_request", "bandwidth must be a number.", "bandwidth")
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ApiError(400, "bad_request", "bandwidth must be positive.", "bandwidth")

    raw_gap = body.get("min_gap", 0.1)
    try:
        min_gap = float(raw_gap)
    except (TypeError, ValueError):
        raise ApiError(400, "bad_request", "min_gap must be a number.", "min_gap")
    if not np.isfinite(min_gap) or min_gap < 0:
        raise ApiError(400, "bad_request", "min_gap must be non-negative.", "min_gap")

    return {
        "graph": graph,
        "edge_noise": round(edge_noise, 6),
        "seed": _int_field(body, "seed", body.get("pair_seed", 0)),
        "graph_type": graph_type,
        "noise_mode": noise_mode,
        "calibration_fraction": calibration_fraction,
        "bandwidth": bandwidth,
        "min_gap": min_gap,
    }


def _load_graph(path: Path, graph_type: str):
    graph_class = nx.DiGraph if graph_type == "directed" else nx.Graph
    graph = nx.read_edgelist(path, create_using=graph_class, nodetype=str)
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    if graph.number_of_nodes() < 3:
        raise ApiError(400, "bad_request", "G2TA needs at least three graph nodes.", "graph")
    if graph.number_of_edges() == 0:
        raise ApiError(400, "bad_request", "G2TA needs a graph with at least one edge.", "graph")
    return graph


def _cy_graph(graph, other, to_other, prefix):
    nodes = [{"data": {"id": f"{prefix}{node}", "label": str(node)}} for node in graph.nodes()]
    edges = []
    for index, (source, target) in enumerate(graph.edges()):
        other_source = to_other.get(source)
        other_target = to_other.get(target)
        shared = (
            other_source is not None
            and other_target is not None
            and other.has_edge(other_source, other_target)
        )
        edges.append({
            "data": {
                "id": f"{prefix}e:{index}",
                "source": f"{prefix}{source}",
                "target": f"{prefix}{target}",
                "shared": shared,
            }
        })
    return {"nodes": nodes, "edges": edges}


def _pair_result(inputs, source, target, truth):
    inverse = {anonymous: original for original, anonymous in truth.items()}
    shared_edges = sum(
        target.has_edge(truth[source_node], truth[target_node])
        for source_node, target_node in source.edges()
    )
    edge_count = source.number_of_edges()
    return {
        "inputs": inputs,
        "Ga": _cy_graph(source, target, truth, "a:"),
        "Gu": _cy_graph(target, source, inverse, "u:"),
        "truth": [[f"a:{original}", f"u:{anonymous}"] for original, anonymous in truth.items()],
        "stats": {
            "nodes_a": source.number_of_nodes(),
            "nodes_u": target.number_of_nodes(),
            "edges_a": source.number_of_edges(),
            "edges_u": target.number_of_edges(),
            "shared_edges": int(shared_edges),
            "overlap_ratio": shared_edges / edge_count if edge_count else 1.0,
            "matchable_nodes": source.number_of_nodes(),
        },
    }


def _stage(stages, name, started, **extra):
    event = {"stage": name, "seconds": perf_counter() - started}
    event.update(extra)
    stages.append(event)


def run_g2ta(inputs):
    """Run G2TA and return a frontend-ready result object."""
    started = perf_counter()
    stages = []
    source = _load_graph(dataset_path(inputs["graph"]), inputs["graph_type"])
    target, truth = make_shuffled_graph(
        source,
        Random(inputs["seed"]),
        inputs["edge_noise"],
        inputs["noise_mode"],
    )
    _stage(stages, "pair", started, nodes=source.number_of_nodes(), edges=source.number_of_edges())

    source_ids, source_features = build_feature_table(source)
    target_ids, target_features = build_feature_table(target)
    _stage(stages, "features", started, columns=int(source_features.shape[1]))

    target_index = {node: index for index, node in enumerate(target_ids)}
    calibration_size = min(
        len(source_ids) - 1,
        max(2, round(len(source_ids) * inputs["calibration_fraction"])),
    )
    known_rows = Random(inputs["seed"]).sample(range(len(source_ids)), calibration_size)
    known_pairs = [(row, target_index[truth[source_ids[row]]]) for row in known_rows]
    calibration = [
        [f"a:{source_ids[row]}", f"u:{target_ids[column]}", True]
        for row, column in known_pairs
    ]
    _stage(stages, "calibrate", started, pairs=len(calibration))

    scale = source_features[known_rows].std(axis=0)
    scale[scale == 0] = 1.0
    similarities = cosine_similarity_matrix(source_features / scale, target_features / scale)
    left, right, scores = score_candidate_pairs(
        similarities,
        known_pairs,
        inputs["bandwidth"],
        inputs["seed"],
    )
    _stage(stages, "score", started, candidates=int(scores.size))

    candidate_rows = []
    for row_index, source_row in enumerate(left):
        order = np.argsort(-scores[row_index], kind="stable")[:TOP_CANDIDATES]
        for candidate_index in order:
            source_node = source_ids[source_row]
            target_node = target_ids[right[candidate_index]]
            candidate_rows.append({
                "a": f"a:{source_node}",
                "u": f"u:{target_node}",
                "score": _number(scores[row_index, candidate_index]),
                "correct": truth[source_node] == target_node,
            })

    resolved = resolve_links(scores, inputs["min_gap"])
    links = []
    for row_index, candidate_index in resolved:
        source_node = source_ids[left[row_index]]
        target_node = target_ids[right[candidate_index]]
        links.append([
            f"a:{source_node}",
            f"u:{target_node}",
            truth[source_node] == target_node,
        ])
    _stage(stages, "resolve", started, links=len(links))

    correct = sum(link[2] for link in links)
    predicted = len(links)
    held_out = len(left)
    precision = correct / predicted if predicted else 0.0
    recall = correct / held_out if held_out else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    replaced = sum(
        not target.has_edge(truth[source_node], truth[target_node])
        for source_node, target_node in source.edges()
    )

    return {
        "inputs": inputs,
        "pair": _pair_result(inputs, source, target, truth),
        "calibration": calibration,
        "candidates": candidate_rows,
        "links": links,
        "metrics": {
            "predicted": predicted,
            "correct": correct,
            "held_out": held_out,
            "precision": _number(precision),
            "recall": _number(recall),
            "f1": _number(f1),
            "coverage": predicted / held_out if held_out else 0.0,
            "replaced_edges": replaced,
        },
        "params": {
            "calibration_pairs": calibration_size,
            "bandwidth": inputs["bandwidth"],
            "min_gap": inputs["min_gap"],
            "top_candidates": TOP_CANDIDATES,
        },
        "stages": stages,
        "seconds": perf_counter() - started,
    }
