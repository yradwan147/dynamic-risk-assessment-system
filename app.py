"""Flask reporting & monitoring API for the dynamic risk system.

Endpoints
---------
POST /prediction      — predict on a CSV given by `?filename=...`
GET  /scoring         — F1 score of the deployed model on test data
GET  /summarystats    — per-column mean/median/std of finaldata.csv
GET  /diagnostics     — per-column NA % + ingestion/training timings + outdated pkgs
"""
import json
import os

from flask import Flask, jsonify, request

from diagnostics import (
    dataframe_summary,
    execution_time,
    missing_data,
    model_predictions,
    outdated_packages_list,
)
from scoring import score_model

app = Flask(__name__)
app.secret_key = '1652d576-484a-49fd-913a-6879acfa6ba4'

with open('config.json', 'r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])


@app.route('/prediction', methods=['POST', 'OPTIONS'])
def predict():
    """Predict on a CSV provided via `?filename=path/to/file.csv`."""
    filename = request.args.get('filename') or request.json.get('filename')
    preds = model_predictions(filename)
    return jsonify(preds)


@app.route('/scoring', methods=['GET', 'OPTIONS'])
def scoring():
    """F1 score of the deployed model against the test data."""
    return jsonify(score_model())


@app.route('/summarystats', methods=['GET', 'OPTIONS'])
def summarystats():
    """Mean / median / std for each numeric column of finaldata.csv."""
    return jsonify(dataframe_summary())


@app.route('/diagnostics', methods=['GET', 'OPTIONS'])
def diagnostics():
    """Combined diagnostics — NA percentages, timings, outdated packages."""
    return jsonify({
        'missing_data':      missing_data(),
        'execution_time':    execution_time(),
        'outdated_packages': outdated_packages_list(),
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True, threaded=True)
