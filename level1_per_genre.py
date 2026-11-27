"""Per-genre recall for Level 0 and Level 1, on validation and test.

Recall of a genre = correct clips of that genre / all clips of that genre (100 each here),
read from the confusion matrices already saved in results/ (rows = true genre). For
Level 1 it is the mean over the three seeds. Trains nothing.

Run:
    python level1_per_genre.py
Writes results/per_genre_recall.json.
"""
import json
from pathlib import Path

import numpy as np

from mustcite import save_results


def recall(name):
    m = json.loads(Path(f"results/{name}.json").read_text())["metrics"]
    cm = np.array(m["confusion_matrix"])
    return m["labels"], cm.diagonal() / cm.sum(axis=1)


table = {}
for split in ["val", "test"]:
    labels, level0 = recall(f"level0_fma_{split}")
    level1 = np.mean([recall(f"level1_cnn_seed{s}_{split}")[1] for s in [0, 1, 2]], axis=0)
    table[split] = {g: {"level0": float(a), "level1_mean": float(b)}
                    for g, a, b in zip(labels, level0, level1)}

print(f"{'genre':14s} {'L0 val':>7s} {'L1 val':>7s} {'L0 test':>8s} {'L1 test':>8s}")
for g in table["val"]:
    v, t = table["val"][g], table["test"][g]
    print(f"{g:14s} {v['level0']:7.2f} {v['level1_mean']:7.2f} {t['level0']:8.2f} {t['level1_mean']:8.2f}")

save_results("per_genre_recall", table,
             {"level0": "level0_fma_{val,test}", "level1": "level1_cnn_seed{0,1,2}_{val,test}, mean"})
