from flask import Flask, jsonify, request
from flask_cors import CORS
import os
import json

import deanon
import g2ta_adapter
from deanon import ApiError

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_FOLDER = "cyto-datasets"

@app.route('/cyto-datasets')
def get_datasets():
    files = [
        f for f in os.listdir(DATASET_FOLDER)
        if f.endswith('.json')
    ]
    return jsonify(files)

@app.route('/graph-methods.json')
def get_graph_methods():
    file_path = os.path.join(
        BASE_DIR,
        '..',
        'backend',
        'graphing',
        'graph-methods.json'
    )

    file_path = os.path.abspath(file_path)

    
    with open(file_path, 'r') as file:
        data = json.load(file)

    return jsonify(data)

@app.route('/cyto-datasets/<filename>')
def get_dataset(filename):
    if not filename.endswith('.json') or os.path.basename(filename) != filename:
        return jsonify({"error": "Invalid filename"}), 400

    filepath = os.path.join(DATASET_FOLDER, filename)

    if not os.path.isfile(filepath):
        return jsonify({"error": "Dataset not found"}), 404

    with open(filepath, 'r') as file:
        data = json.load(file)

    return jsonify(data)


@app.errorhandler(ApiError)
def handle_api_error(error):
    return jsonify(error.to_json()), error.status


@app.errorhandler(404)
def handle_not_found(error):
    return jsonify({"error": "not_found", "message": "No such route."}), 404


@app.errorhandler(500)
def handle_internal(error):
    return jsonify({"error": "internal", "message": str(getattr(error, "original_exception", error))}), 500


def _body():
    return request.get_json(silent=True) or {}


@app.route('/graphs')
def get_graphs():
    return jsonify(deanon.list_graphs())


@app.route('/methods')
def get_methods():
    return jsonify(deanon.list_methods())


@app.route('/pair', methods=['POST'])
def post_pair():
    return jsonify(deanon.pair_result(deanon.parse_pair_inputs(_body())))


@app.route('/fingerprint', methods=['POST'])
def post_fingerprint():
    return jsonify(deanon.fingerprint_result(deanon.parse_pair_inputs(_body())))


@app.route('/anchors', methods=['POST'])
def post_anchors():
    body = _body()
    inputs = deanon.parse_pair_inputs(body)
    return jsonify(deanon.anchors_result(inputs, deanon.parse_method(body, deanon.METHODS)))


@app.route('/candidates', methods=['POST'])
def post_candidates():
    return jsonify(deanon.candidates_result(deanon.parse_pair_inputs(_body())))


@app.route('/embed', methods=['POST'])
def post_embed():
    body = _body()
    inputs = deanon.parse_pair_inputs(body)
    accepted = deanon.jobs.submit("embed", deanon.embed_result, inputs, deanon.parse_gae_seed(body))
    return jsonify(accepted), 202


@app.route('/align', methods=['POST'])
def post_align():
    body = _body()
    inputs = deanon.parse_pair_inputs(body)
    method = deanon.parse_method(body, deanon.ALIGN_METHODS)
    accepted = deanon.jobs.submit("align", deanon.align_result, inputs, method, deanon.parse_gae_seed(body))
    return jsonify(accepted), 202


def _run_or_submit(step, fn):
    body = _body()
    inputs = deanon.parse_pair_inputs(body)
    method = deanon.parse_method(body, deanon.METHODS)
    gae_seed = deanon.parse_gae_seed(body)
    if deanon.METHODS[method]["slow"]:
        return jsonify(deanon.jobs.submit(step, fn, inputs, method, gae_seed)), 202
    return jsonify(fn(inputs, method, gae_seed))


@app.route('/propagate', methods=['POST'])
def post_propagate():
    return _run_or_submit("propagate", deanon.propagate_result)


@app.route('/deanonymize', methods=['POST'])
def post_deanonymize():
    return _run_or_submit("deanonymize", deanon.deanonymize_result)


@app.route('/g2ta/run', methods=['POST'])
@app.route('/g2ta', methods=['POST'])
def post_g2ta():
    return jsonify(g2ta_adapter.run_g2ta(g2ta_adapter.parse_inputs(_body())))


@app.route('/jobs/<job_id>')
def get_job(job_id):
    return jsonify(deanon.jobs.get(job_id))


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
