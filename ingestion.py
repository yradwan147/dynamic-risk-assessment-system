"""Data ingestion: read every csv from `input_folder_path`, deduplicate,
write out `finaldata.csv`, and record the source file names in
`ingestedfiles.txt`."""
import json
import os
from datetime import datetime

import pandas as pd

with open('config.json', 'r') as f:
    config = json.load(f)

input_folder_path = config['input_folder_path']
output_folder_path = config['output_folder_path']


def merge_multiple_dataframe():
    """Read every CSV in `input_folder_path`, concatenate, deduplicate,
    and write `finaldata.csv` plus an audit list of source files."""
    os.makedirs(output_folder_path, exist_ok=True)

    frames = []
    sources = []
    for fname in sorted(os.listdir(input_folder_path)):
        if not fname.endswith('.csv'):
            continue
        path = os.path.join(input_folder_path, fname)
        df = pd.read_csv(path)
        frames.append(df)
        sources.append(fname)

    if not frames:
        raise RuntimeError(f'No CSV files found in {input_folder_path!r}')

    combined = pd.concat(frames, ignore_index=True).drop_duplicates()
    combined.to_csv(os.path.join(output_folder_path, 'finaldata.csv'),
                    index=False)

    with open(os.path.join(output_folder_path, 'ingestedfiles.txt'), 'w') as f:
        f.write(f'Ingested at: {datetime.now().isoformat(timespec="seconds")}\n')
        f.write(f'Source folder: {input_folder_path}\n')
        for s in sources:
            f.write(s + '\n')

    print(f'Ingested {len(sources)} file(s) → '
          f'{combined.shape[0]} rows × {combined.shape[1]} cols')
    return combined


if __name__ == '__main__':
    merge_multiple_dataframe()
