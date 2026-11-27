"""Learning curve for one Level 1 run: training and validation loss, and validation
accuracy, per epoch, with the kept (best) epoch marked.

Reads the "history" saved in results/<name>_val.json by level1_cnn.py; trains nothing.

Run:
    python level1_figure.py level1_cnn_seed0
Writes figures/<name>_curve.png.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

name = sys.argv[1] if len(sys.argv) > 1 else "level1_cnn_seed0"
record = json.loads(Path(f"results/{name}_val.json").read_text())
history = record["metrics"]["history"]
best = record["config"]["best_epoch"]
epochs = [h["epoch"] for h in history]

fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))

ax_loss.plot(epochs, [h["train_loss"] for h in history], label="training")
if "val_loss" in history[0]:  # runs before 11/27 saved no validation loss
    ax_loss.plot(epochs, [h["val_loss"] for h in history], label="validation")
ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")

ax_acc.plot(epochs, [h["val_accuracy"] for h in history], color="tab:orange", label="validation")
ax_acc.axhline(1 / 8, color="gray", linestyle=":", label="chance (12.5%)")
ax_acc.set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy")

for ax in (ax_loss, ax_acc):
    ax.axvline(best, color="gray", linestyle="--", label=f"kept epoch ({best})")
    ax.legend()

fig.suptitle(f"Level 1 CNN: {name}")
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig(f"figures/{name}_curve.png", dpi=150)
print(f"Wrote figures/{name}_curve.png")
