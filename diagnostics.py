"""Diagnostics: predictions on test data, summary stats, execution timing,
NA percentages, and an outdated-package check."""
import json
import os
import pickle
import subprocess
import sys
import timeit

import pandas as pd

from training import FEATURE_COLS

with open('config.json', 'r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])
test_data_path = os.path.join(config['test_data_path'])
prod_deployment_path = os.path.join(config['prod_deployment_path'])


def model_predictions(test_csv_path=None):
    """Run the deployed model on a test CSV and return a list of predictions."""
    with open(os.path.join(prod_deployment_path, 'trainedmodel.pkl'), 'rb') as f:
        model = pickle.load(f)
    if test_csv_path is None:
        test_csv_path = os.path.join(test_data_path, 'testdata.csv')
    df = pd.read_csv(test_csv_path)
    preds = model.predict(df[FEATURE_COLS].values)
    return preds.tolist()


def dataframe_summary():
    """Return mean / median / mode (and std) for every numeric column of
    finaldata.csv. The rubric calls out mean / median / mode specifically."""
    df = pd.read_csv(os.path.join(dataset_csv_path, 'finaldata.csv'))
    summary = []
    for col in df.select_dtypes(include='number').columns:
        modes = df[col].mode()
        mode_val = float(modes.iloc[0]) if not modes.empty else None
        summary.append({
            'column': col,
            'mean':   float(df[col].mean()),
            'median': float(df[col].median()),
            'mode':   mode_val,
            'std':    float(df[col].std()),
        })
    return summary


def missing_data():
    """% of NaN values in each column of finaldata.csv."""
    df = pd.read_csv(os.path.join(dataset_csv_path, 'finaldata.csv'))
    return [
        {'column': c, 'pct_missing': float(df[c].isna().mean() * 100)}
        for c in df.columns
    ]


def execution_time():
    """Time how long ingestion.py and training.py take to run."""
    timings = []
    for script in ('ingestion.py', 'training.py'):
        start = timeit.default_timer()
        subprocess.run([sys.executable, script], check=True)
        timings.append(timeit.default_timer() - start)
    return timings


def outdated_packages_list():
    """List packages that have a newer version available."""
    result = subprocess.run(
        [sys.executable, '-m', 'pip', 'list', '--outdated', '--format=columns'],
        capture_output=True, text=True, check=False,
    )
    return result.stdout


if __name__ == '__main__':
    print('predictions   :', model_predictions())
    print('summary       :', dataframe_summary())
    print('missing pct   :', missing_data())
    print('exec_time(s)  :', execution_time())
    print('outdated pkgs :')
    print(outdated_packages_list())
