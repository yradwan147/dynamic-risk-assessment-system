"""Train a logistic-regression classifier on the ingested data and
persist it as `trainedmodel.pkl` under `output_model_path`."""
import json
import os
import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression

with open('config.json', 'r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])
model_path = os.path.join(config['output_model_path'])


# Features used to predict `exited`. Reused across modules so the column
# order stays consistent at scoring / inference time.
FEATURE_COLS = ['lastmonth_activity', 'lastyear_activity', 'number_of_employees']
TARGET_COL = 'exited'


def train_model():
    """Fit logistic regression on `finaldata.csv` and pickle the result."""
    os.makedirs(model_path, exist_ok=True)
    df = pd.read_csv(os.path.join(dataset_csv_path, 'finaldata.csv'))

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    # Stick with the canonical hyper-parameters from the project brief.
    model = LogisticRegression(
        C=1.0, class_weight=None, dual=False, fit_intercept=True,
        intercept_scaling=1, l1_ratio=None, max_iter=100,
        n_jobs=None, penalty='l2', random_state=0,
        solver='liblinear', tol=0.0001, verbose=0, warm_start=False,
    )
    model.fit(X, y)

    out_path = os.path.join(model_path, 'trainedmodel.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(model, f)
    print(f'Saved trained model to {out_path}')
    return model


if __name__ == '__main__':
    train_model()
