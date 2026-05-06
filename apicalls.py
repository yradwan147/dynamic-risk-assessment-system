"""Hit each Flask endpoint and write a combined report into the model
folder so we have an offline record of what the live API was returning."""
import json
import os

import requests

URL = "http://127.0.0.1:8000"

with open('config.json', 'r') as f:
    config = json.load(f)
model_path = os.path.join(config['output_model_path'])
test_data_path = os.path.join(config['test_data_path'])


def _safe(req_fn):
    """Call `req_fn`; return parsed JSON if it works, otherwise the error."""
    try:
        r = req_fn()
        try:
            return r.json()
        except ValueError:
            return r.text
    except Exception as exc:  # noqa: BLE001
        return f'ERROR: {exc!r}'


response1 = _safe(lambda: requests.post(
    f'{URL}/prediction',
    params={'filename': os.path.join(test_data_path, 'testdata.csv')},
    timeout=120,
))
response2 = _safe(lambda: requests.get(f'{URL}/scoring',     timeout=120))
response3 = _safe(lambda: requests.get(f'{URL}/summarystats', timeout=120))
response4 = _safe(lambda: requests.get(f'{URL}/diagnostics', timeout=120))

responses = {
    'prediction':   response1,
    'scoring':      response2,
    'summarystats': response3,
    'diagnostics':  response4,
}

os.makedirs(model_path, exist_ok=True)
out_path = os.path.join(model_path, 'apireturns.txt')
with open(out_path, 'w') as f:
    json.dump(responses, f, indent=2, default=str)
print(f'Wrote API responses to {out_path}')
