"""Mean and standard deviation over the three seeds of the final Level 1 setting.

Reads results/<name>_seed{0,1,2}_{val,test}.json (written by level1_cnn.py --test),
prints mean +- sd of accuracy and macro-F1, and saves them with save_results, so the
README's Level 1 row comes from a file. Trains nothing.

Run:
    python level1_summary.py            # name defaults to level1_cnn
Writes results/<name>_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

from mustcite import save_results

name = sys.argv[1] if len(sys.argv) > 1 else "level1_cnn"
SEEDS = [0, 1, 2]

summary, files = {}, []
for split in ["val", "test"]:
    runs = []
    for seed in SEEDS:
        path = Path(f"results/{name}_seed{seed}_{split}.json")
        runs.append(json.loads(path.read_text())["metrics"])
        files.append(str(path))
    for metric in ["accuracy", "macro_f1"]:
        values = np.array([r[metric] for r in runs])
        # sample standard deviation (ddof=1): the spread we would expect between seeds
        summary[f"{split}_{metric}_mean"] = float(values.mean())
        summary[f"{split}_{metric}_sd"] = float(values.std(ddof=1))
        summary[f"{split}_{metric}_per_seed"] = values.tolist()
        print(f"{split:4s} {metric:9s} {100 * values.mean():.1f} +- {100 * values.std(ddof=1):.1f}  "
              f"(seeds: {', '.join(f'{100 * v:.1f}' for v in values)})")

save_results(f"{name}_summary", summary, {"seeds": SEEDS, "files": files, "sd": "sample, ddof=1"})
