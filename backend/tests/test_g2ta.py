import g2ta_adapter


def request(**overrides):
    body = {
        "graph": "03_two_communities",
        "edge_noise": 0.05,
        "seed": 6767,
        "graph_type": "undirected",
        "noise_mode": "individual",
        "calibration_fraction": 0.2,
        "bandwidth": 0.02,
        "min_gap": 0.0,
    }
    body.update(overrides)
    return g2ta_adapter.parse_inputs(body)


def test_g2ta_is_deterministic_on_visual_graph():
    first = g2ta_adapter.run_g2ta(request())
    second = g2ta_adapter.run_g2ta(request())
    assert first["pair"] == second["pair"]
    assert first["calibration"] == second["calibration"]
    assert first["links"] == second["links"]
    assert first["metrics"] == second["metrics"]


def test_directed_noise_mode_is_supported():
    result = g2ta_adapter.run_g2ta(request(
        graph="04_grid_5x10",
        graph_type="directed",
        noise_mode="reciprocal",
        edge_noise=0.1,
    ))
    assert result["pair"]["stats"]["nodes_a"] == 50
    assert result["pair"]["stats"]["nodes_u"] == 50
    assert result["metrics"]["predicted"] == len(result["links"])
