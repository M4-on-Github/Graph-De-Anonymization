import time

import pytest

import app as app_module
import deanon

PAIR = {"graph": "facebook_test0", "beta": 0.1, "pair_seed": 1}


@pytest.fixture(scope="module")
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def wait_for_job(client, accepted, limit=900):
    assert accepted["status"] == "queued" and accepted["poll"] == f"/jobs/{accepted['job_id']}"
    seen = set()
    deadline = time.time() + limit
    while time.time() < deadline:
        job = client.get(accepted["poll"]).get_json()
        seen.add(job["status"])
        if job["status"] in ("done", "failed"):
            return job, seen
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_catalog(client):
    graphs = client.get("/graphs").get_json()["graphs"]
    assert {"facebook_test0", "facebook_test1", "facebook_test2"} <= {g["name"] for g in graphs}
    methods = client.get("/methods").get_json()["methods"]
    assert {"centrality", "centrality_refine", "adv_gd", "g2ta"} <= set(methods)
    assert methods["centrality"]["slow"] is False and methods["adv_gd"]["slow"] is True


def test_existing_route_still_works(client):
    r = client.get("/graph-methods.json")
    assert r.status_code == 200 and "methods" in r.get_json()


def test_pair(client):
    r = client.post("/pair", json=PAIR)
    assert r.status_code == 200
    p = r.get_json()
    assert p["inputs"] == PAIR
    assert set(p["stats"]) == {"nodes_a", "nodes_u", "edges_a", "edges_u", "shared_edges",
                               "overlap_ratio", "matchable_nodes"}
    assert len(p["truth"]) == p["stats"]["matchable_nodes"]
    edge = p["Ga"]["edges"][0]["data"]
    assert set(edge) == {"id", "source", "target", "shared"}


def test_g2ta_route(client):
    r = client.post("/g2ta/run", json={
        "graph": "02_star_outer_ring",
        "edge_noise": 0.0,
        "seed": 1,
        "graph_type": "undirected",
        "noise_mode": "individual",
        "calibration_fraction": 0.2,
        "min_gap": 0.0,
    })
    assert r.status_code == 200
    result = r.get_json()
    assert result["pair"]["stats"]["nodes_a"] == 50
    assert result["pair"]["stats"]["nodes_u"] == 50
    assert [stage["stage"] for stage in result["stages"]] == [
        "pair", "features", "calibrate", "score", "resolve"
    ]
    assert result["metrics"]["predicted"] == len(result["links"])


def test_fingerprint(client):
    f = client.post("/fingerprint", json=PAIR).get_json()
    assert f["features"] == ["degree", "clustering", "egonet_size", "k_core", "pagerank", "eigenvector"]
    assert all(len(v) == 6 for v in f["a"].values())


def test_anchors_and_candidates(client):
    a = client.post("/anchors", json={**PAIR, "method": "centrality"}).get_json()
    assert a["found"] == len(a["anchors"]) and a["correct"] == sum(m[2] for m in a["anchors"])
    c = client.post("/candidates", json=PAIR).get_json()
    assert c["params"]["top"] == 10
    assert all(len(v) == 10 for v in c["candidates"].values())


def test_propagate_and_deanonymize_agree(client):
    p = client.post("/propagate", json={**PAIR, "method": "centrality"}).get_json()
    assert len(p["anchors"]) + sum(len(s["added"]) for s in p["sweeps"]) == p["mapped"]
    d = client.post("/deanonymize", json={**PAIR, "method": "centrality"}).get_json()
    assert set(d) == {"pair", "anchors", "propagate"}
    d["propagate"].pop("seconds")
    p.pop("seconds")
    assert d["propagate"] == p


def test_same_request_same_response(client):
    first = client.post("/anchors", json={**PAIR, "method": "centrality"}).get_json()
    second = client.post("/anchors", json={**PAIR, "method": "centrality"}).get_json()
    assert first == second


@pytest.mark.parametrize("route, body, field", [
    ("/pair", {**PAIR, "graph": "nope"}, "graph"),
    ("/pair", {**PAIR, "beta": 0.9}, "beta"),
    ("/pair", {**PAIR, "beta": "x"}, "beta"),
    ("/pair", {**PAIR, "pair_seed": -1}, "pair_seed"),
    ("/propagate", {**PAIR, "method": "magic"}, "method"),
    ("/anchors", {**PAIR, "method": "adv_gd"}, "method"),
    ("/align", {**PAIR, "method": "centrality"}, "method"),
])
def test_bad_input_gives_400(client, route, body, field):
    r = client.post(route, json=body)
    assert r.status_code == 400
    err = r.get_json()
    assert err["error"] == "bad_request" and err["field"] == field and err["message"]


def test_unknown_job_and_route_give_404(client):
    assert client.get("/jobs/nope").get_json()["error"] == "not_found"
    assert client.get("/jobs/nope").status_code == 404
    r = client.get("/no-such-route")
    assert r.status_code == 404 and r.get_json()["error"] == "not_found"


def test_embed_job(client):
    r = client.post("/embed", json={**PAIR, "gae_seed": 0})
    assert r.status_code == 202
    job, _ = wait_for_job(client, r.get_json())
    assert job["status"] == "done", job["error"]
    res = job["result"]
    assert res["dim"] == deanon.GAE["dim"] and all(len(v) == 2 for v in res["projection"]["a"].values())


@pytest.mark.parametrize("method", ["centrality_refine", "adv_gd"])
def test_slow_method_jobs(client, method):
    r = client.post("/align", json={**PAIR, "method": method, "gae_seed": 0})
    assert r.status_code == 202
    job, _ = wait_for_job(client, r.get_json())
    assert job["status"] == "done", job["error"]
    assert job["step"] == "align"
    r = client.post("/propagate", json={**PAIR, "method": method, "gae_seed": 0})
    assert r.status_code == 202
    job, _ = wait_for_job(client, r.get_json())
    assert job["status"] == "done", job["error"]
    assert job["result"]["method"] == method and job["result"]["mapped"] >= len(job["result"]["anchors"])
