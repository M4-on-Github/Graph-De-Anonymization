import networkx as nx
import pytest

import deanon
from composite_centrality import match
from propagation import evaluate, propagate


def inputs(beta, pair_seed=1, graph="facebook_test0"):
    return deanon.parse_pair_inputs({"graph": graph, "beta": beta, "pair_seed": pair_seed})


@pytest.mark.parametrize("beta", [0.1, 0.3])
def test_centrality_equals_a_direct_src_run(beta):
    key = deanon._key(inputs(beta))
    pair, params = deanon._pair(key), deanon._params(key)
    nodes_a, Fa, nodes_u, Fu = deanon._fingerprints(key)
    m = match(Fa, nodes_a, Fu, nodes_u, pair["Ga"], pair["Gu"], n_anch=params["n_anch"],
              m=params["m"], csls_k=params["csls_k"], verbose=False)
    mapping = propagate(pair["Ga"], pair["Gu"], m["anchors"], m["candidates"], verbose=False)
    want = evaluate(mapping, pair["truth"], pair["stats"]["matchable_nodes"])
    got = deanon.propagate_result(inputs(beta), "centrality", 0)
    assert (got["mapped"], got["correct"]) == (want["mapped"], want["correct"])
    assert len(got["anchors"]) == len(m["anchors"])


@pytest.mark.parametrize("beta", [0.0, 0.1])
def test_sweep_parts_equal_runs_stopped_after_that_many_sweeps(beta):
    key = deanon._key(inputs(beta))
    pair = deanon._pair(key)
    source = deanon._centrality(key)
    res = deanon._propagation(key, "centrality", 0)
    seen = list(res["anchors"])
    for k, sweep in enumerate(res["sweeps"], start=1):
        seen += sweep["added"]
        stopped = propagate(pair["Ga"], pair["Gu"], source["anchors"], source["candidates"],
                            max_sweeps=k, verbose=False)
        assert list(stopped.items()) == seen


def test_same_inputs_give_the_same_result():
    deanon._propagation.cache_clear()
    deanon._centrality.cache_clear()
    first = deanon.propagate_result(inputs(0.2), "centrality", 0)
    deanon._propagation.cache_clear()
    deanon._centrality.cache_clear()
    second = deanon.propagate_result(inputs(0.2), "centrality", 0)
    first.pop("seconds")
    second.pop("seconds")
    assert first == second


def test_node_ids_of_the_two_copies_do_not_collide():
    p = deanon.pair_result(inputs(0.1))
    ids_a = {n["data"]["id"] for n in p["Ga"]["nodes"]}
    ids_u = {n["data"]["id"] for n in p["Gu"]["nodes"]}
    assert all(i.startswith("a:") for i in ids_a)
    assert all(i.startswith("u:") for i in ids_u)
    assert not ids_a & ids_u
    shared = sum(e["data"]["shared"] for e in p["Ga"]["edges"])
    assert shared == p["stats"]["shared_edges"]


@pytest.fixture
def small_graphs(tmp_path, monkeypatch):
    for name, n, m in (("tiny15", 15, 60), ("tiny30", 30, 100)):
        G = nx.gnm_random_graph(n, m, seed=n)
        nx.write_edgelist(G.subgraph(max(nx.connected_components(G), key=len)), tmp_path / f"{name}.txt", data=False)
    monkeypatch.setattr(deanon, "RAW_DATASETS", tmp_path)
    return ["tiny15", "tiny30"]


@pytest.mark.parametrize("method", ["centrality", "centrality_refine", "adv_gd"])
def test_every_method_runs_on_vis_sized_graphs(small_graphs, method):
    for graph in small_graphs:
        r = deanon.propagate_result(inputs(0.1, graph=graph), method, 0)
        assert 0 < r["mapped"] and 0 <= r["correct"] <= r["mapped"]
        assert len(r["anchors"]) + sum(len(s["added"]) for s in r["sweeps"]) == r["mapped"]
