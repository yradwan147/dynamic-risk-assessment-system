"""End-to-end automation:

1. Compare the source-data folder against the ingested-files audit log.
2. If there is no new data → exit.
3. If new data was found, ingest + score on the new data.
4. Compare the new score to the deployed model's `latestscore.txt`.
5. If the new score is *worse* → model drift → retrain, redeploy, re-report.
"""
import json
import os
import sys

import ingestion
import training
import scoring
import deployment
import diagnostics
import reporting

with open('config.json', 'r') as f:
    config = json.load(f)

input_folder_path = config['input_folder_path']
prod_deployment_path = os.path.join(config['prod_deployment_path'])

# === Step 1: read ingestedfiles.txt and find new data ===
ingested_log = os.path.join(prod_deployment_path, 'ingestedfiles.txt')
already_ingested = set()
if os.path.exists(ingested_log):
    with open(ingested_log) as f:
        for line in f:
            stripped = line.strip()
            if stripped.endswith('.csv'):
                already_ingested.add(stripped)

source_files = {
    f for f in os.listdir(input_folder_path) if f.endswith('.csv')
}
new_files = source_files - already_ingested
print(f'Source files : {sorted(source_files)}')
print(f'Already done : {sorted(already_ingested)}')
print(f'New          : {sorted(new_files)}')

if not new_files:
    print('No new files — exiting.')
    sys.exit(0)

# === Step 2: ingest the new data ===
ingestion.merge_multiple_dataframe()

# === Step 3: check for model drift ===
deployed_score_path = os.path.join(prod_deployment_path, 'latestscore.txt')
with open(deployed_score_path) as f:
    deployed_score = float(f.read().strip())
new_score = scoring.score_model()  # uses freshly-ingested data + still-deployed model
print(f'Deployed score: {deployed_score:.4f}   New score: {new_score:.4f}')

if new_score >= deployed_score:
    print('Score did not degrade — no drift. Exiting.')
    sys.exit(0)

# === Step 4: drift → retrain + redeploy + re-report ===
print('Drift detected — retraining and redeploying.')
training.train_model()
scoring.score_model()
deployment.store_model_into_pickle()
diagnostics.dataframe_summary()
reporting.score_model()
print('Full process complete.')
