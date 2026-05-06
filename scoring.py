"""Score the trained model on the held-out test data and persist the
F1 score for downstream drift checks."""
import json
import os
import pickle

import pandas as pd
from sklearn import metrics

from training import FEATURE_COLS, TARGET_COL

with open('config.json', 'r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])
test_data_path = os.path.join(config['test_data_path'])
model_path = os.path.join(config['output_model_path'])


def score_model():
    """Load the trained model and the test set, compute F1, and persist."""
    with open(os.path.join(model_path, 'trainedmodel.pkl'), 'rb') as f:
        model = pickle.load(f)

    test_df = pd.read_csv(os.path.join(test_data_path, 'testdata.csv'))
    X = test_df[FEATURE_COLS].values
    y = test_df[TARGET_COL].values
    preds = model.predict(X)
    f1 = metrics.f1_score(y, preds)

    with open(os.path.join(model_path, 'latestscore.txt'), 'w') as f:
        f.write(f'{f1}\n')
    print(f'F1 score on test data: {f1:.4f}  (saved to latestscore.txt)')
    return f1


if __name__ == '__main__':
    score_model()
