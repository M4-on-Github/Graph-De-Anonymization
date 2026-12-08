"""Evaluate joint assignment on the fixed directed cit-HepTH test split."""

import argparse
from random import Random

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .g2ta_main import REPO_ROOT, build_feature_table, load_hepth_sample, make_shuffled_graph


#AI-GENERATED-FUNCTION
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", nargs="+", type=float, default=[0, 0.01, 0.05, 0.10])
    args = parser.parse_args()
    if any(not 0 <= noise <= 1 for noise in args.noise):
        parser.error("edge replacement fractions must be between 0 and 1")

    seed = 6767
    graph = load_hepth_sample(REPO_ROOT / "data/cit-HepTH/cit-HepTh.txt", 5000)
    source_ids, source_features = build_feature_table(graph)
    known = Random(seed).sample(range(len(source_ids)), 1000)
    held_out = np.setdiff1d(np.arange(len(source_ids)), known)
    test = np.random.default_rng(seed).permutation(held_out)[1000:]
    scale = source_features[known].std(axis=0)
    scale[scale == 0] = 1

    source = nx.to_scipy_sparse_array(graph, nodelist=source_ids, dtype=np.int32, format="csr")
    source_out = source[test][:, known]
    source_in = source.T.tocsr()[test][:, known]
    print(f"Seed {seed}, {len(known)} known pairs, {len(test)} test papers")

    for noise in args.noise:
        shuffled, truth = make_shuffled_graph(graph, Random(seed), noise)
        target_ids, target_features = build_feature_table(shuffled)
        target_index = {node: i for i, node in enumerate(target_ids)}
        anchors = [target_index[truth[source_ids[i]]] for i in known]
        # Ground truth defines membership in the closed-world test pool.
        # Candidate order comes from the shuffled graph, independent of the answers.
        test_pool = {truth[source_ids[i]] for i in test}
        candidates = [i for i, node in enumerate(target_ids) if node in test_pool]

        target = nx.to_scipy_sparse_array(
            shuffled, nodelist=target_ids, dtype=np.int32, format="csr"
        )
        target_out = target[candidates][:, anchors]
        target_in = target.T.tocsr()[candidates][:, anchors]
        shared = (source_out @ target_out.T + source_in @ target_in.T).toarray()
        distance = cdist(
            source_features[test] / scale,
            target_features[candidates] / scale,
            metric="cityblock",
        )
        replaced = sum(
            not shuffled.has_edge(truth[a], truth[b]) for a, b in graph.edges
        )
        for weight in (0, 0.5):
            rows, columns = linear_sum_assignment(distance - weight * shared)
            tp = sum(
                truth[source_ids[test[row]]] == target_ids[candidates[column]]
                for row, column in zip(rows, columns)
            )
            fp = len(rows) - tp
            fn = len(test) - tp
            tn = len(test) * len(candidates) - tp - fp - fn
            print(
                f"Noise {noise:.0%}, replaced {replaced:,}, citation weight {weight:g}, "
                f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, "
                f"precision={tp / len(rows):.2%}, recall={tp / len(test):.2%}"
            )


if __name__ == "__main__":
    main()
