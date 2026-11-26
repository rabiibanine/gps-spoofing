"""Step 6: generate the dataset (many simulated runs), split by run, and save it."""

import os

from gps_spoofing.config import Config, DatasetConfig
from gps_spoofing.dataset import (
    add_normalized,
    generate_records,
    save_dataset,
    split_by_run,
)

base = Config(control_from_estimate=True)
dcfg = DatasetConfig()

print(f"generating {dcfg.n_runs} runs...")
records = generate_records(base, dcfg)
split = split_by_run(records, dcfg)
norms = add_normalized(split)

os.makedirs(os.path.dirname(dcfg.path), exist_ok=True)
save_dataset(dcfg.path, split, norms, base, dcfg)
print(f"saved to {dcfg.path}")
for part, runs in split.items():
    print(f"  {part:<6}{len(runs):>4} runs")
