"""Reporting: render the deployed model's confusion matrix on the test
data and save it as `confusionmatrix.png` under the model output folder."""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn import metrics

from diagnostics import model_predictions
from training import TARGET_COL

with open('config.json', 'r') as f:
    config = json.load(f)

test_data_path = os.path.join(config['test_data_path'])
model_path = os.path.join(config['output_model_path'])


def score_model():
    """Plot the confusion matrix for the deployed model on the test set."""
    test_csv = os.path.join(test_data_path, 'testdata.csv')
    test_df = pd.read_csv(test_csv)
    y_true = test_df[TARGET_COL].values
    y_pred = model_predictions(test_csv)

    cm = metrics.confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['stayed', 'exited'],
                yticklabels=['stayed', 'exited'])
    ax.set_title('Deployed-model confusion matrix (test data)')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    fig.tight_layout()

    os.makedirs(model_path, exist_ok=True)
    out_path = os.path.join(model_path, 'confusionmatrix.png')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Confusion matrix saved to {out_path}')


if __name__ == '__main__':
    score_model()
