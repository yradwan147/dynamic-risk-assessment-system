"""Deployment: copy the trained model, the latest score, and the
ingested-files audit log into the production deployment folder."""
import json
import os
import shutil

with open('config.json', 'r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])
model_path = os.path.join(config['output_model_path'])
prod_deployment_path = os.path.join(config['prod_deployment_path'])


def store_model_into_pickle():
    """Copy `trainedmodel.pkl`, `latestscore.txt`, and `ingestedfiles.txt`
    into the production deployment directory."""
    os.makedirs(prod_deployment_path, exist_ok=True)
    artifacts = [
        (os.path.join(model_path, 'trainedmodel.pkl'),
         os.path.join(prod_deployment_path, 'trainedmodel.pkl')),
        (os.path.join(model_path, 'latestscore.txt'),
         os.path.join(prod_deployment_path, 'latestscore.txt')),
        (os.path.join(dataset_csv_path, 'ingestedfiles.txt'),
         os.path.join(prod_deployment_path, 'ingestedfiles.txt')),
    ]
    for src, dst in artifacts:
        shutil.copyfile(src, dst)
        print(f'  copied {src} → {dst}')


if __name__ == '__main__':
    store_model_into_pickle()
