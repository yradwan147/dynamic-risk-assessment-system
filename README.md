# Dynamic Risk Assessment System

End-to-end MLOps system that ingests new data, detects model drift, retrains
when needed, and exposes predictions / scoring / diagnostics through a Flask
API.

## Files

* `ingestion.py`   — read every CSV in `input_folder_path`, dedupe, write
  `finaldata.csv` and `ingestedfiles.txt`.
* `training.py`    — fit a logistic-regression classifier on `finaldata.csv`,
  pickle as `trainedmodel.pkl`.
* `scoring.py`     — score the deployed model on the test data, write F1 to
  `latestscore.txt`.
* `deployment.py`  — copy `trainedmodel.pkl`, `latestscore.txt`,
  `ingestedfiles.txt` to `prod_deployment_path`.
* `diagnostics.py` — predictions, summary stats (mean/median/mode/std), NA
  percentages, ingestion + training timings, outdated-package check.
* `reporting.py`   — confusion matrix on the test data → `confusionmatrix.png`.
* `app.py`         — Flask API with `/prediction`, `/scoring`, `/summarystats`,
  `/diagnostics` endpoints.
* `apicalls.py`    — exercises every endpoint and dumps the responses to
  `apireturns.txt`.
* `fullprocess.py` — automation script: detect new data → ingest → check for
  drift → retrain + redeploy + re-report when score degrades.
* `cronjob.txt`    — example crontab entry that schedules `fullprocess.py`
  every 10 minutes.

## Configuration

Edit `config.json` to point each stage at the right folder. The default
configuration runs the *practice* scenario:

```json
{
  "input_folder_path":   "practicedata",
  "output_folder_path":  "ingesteddata",
  "test_data_path":      "testdata",
  "output_model_path":   "practicemodels",
  "prod_deployment_path":"production_deployment"
}
```

To run the *production* scenario, switch `input_folder_path` to
`sourcedata` and `output_model_path` to `models`.

## Running the pipeline

```bash
python3 ingestion.py     # writes finaldata.csv + ingestedfiles.txt
python3 training.py      # writes trainedmodel.pkl
python3 scoring.py       # writes latestscore.txt
python3 deployment.py    # copies artifacts to prod_deployment_path
python3 reporting.py     # writes confusionmatrix.png
python3 diagnostics.py   # prints predictions, summary, timings, missing %, outdated
```

## Running the API

```bash
python3 app.py            # Flask on http://0.0.0.0:8000
python3 apicalls.py       # in another shell — writes apireturns.txt
```

## Automation

Once the pipeline runs end-to-end manually, schedule full-cycle automation
with cron:

```bash
crontab cronjob.txt
```

`fullprocess.py` will: read `ingestedfiles.txt`, look for unseen files in
`input_folder_path`, ingest them, score the deployed model on the new data,
and only retrain + redeploy if the score has degraded.
