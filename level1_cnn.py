"""Level 1: a small CNN on cached log-mel spectrograms (FMA-small, 8 genres).

Needs the cache written by level1_cache_mels.py (mels.npy and index.csv on Drive), and
fma_metadata/tracks.csv, used only to add artist names to the prediction files.

Training: random 10-second crops of the training clips, a new crop every epoch.
Validation: each 30 s clip is cut into three 10 s crops that cover it; the scores of the
three crops are averaged, giving one prediction per track. After every epoch the model is
scored on validation, and the epoch with the best validation accuracy is kept.

Run on Colab (T4 GPU), from the repository folder:
    python level1_cnn.py --epochs 1 --name level1_smoke   # quick check that it runs
    python level1_cnn.py                                  # validation only
    python level1_cnn.py --schedule cosine --epochs 60 --name level1_cnn_cosine
Final setting, three seeds, test once per seed (only after all choices are made):
    python level1_cnn.py <final options> --seed 0 --name level1_cnn_seed0 --test   (same for 1, 2)

Writes results/<name>_val.json and results/<name>_val_predictions.csv
(with --test, also results/<name>_test.json and results/<name>_test_predictions.csv).
"""
import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from mustcite import save_results

p = argparse.ArgumentParser()
p.add_argument("--cache", default="/content/drive/MyDrive/fma_cache")
p.add_argument("--meta", default="/content/fma_metadata")
p.add_argument("--name", default="level1_cnn", help="results/<name>_val.json etc.")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--weight-decay", type=float, default=1e-4)
p.add_argument("--dropout", type=float, default=0.3)
p.add_argument("--schedule", choices=["constant", "cosine"], default="constant",
               help="cosine: lower the learning rate smoothly to 0 by the last epoch")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--test", action="store_true", help="also evaluate on test: do this only once")
args = p.parse_args()

CROP = 431                   # 10 s of audio: 10 * 22050 / 512 = 430.7 frames
FRAMES = 1292                # a full 30 s clip in the cache
EVAL_STARTS = [0, 430, 861]  # three 10 s crops that together cover the 30 s clip

# --- fix the random seeds (Python, NumPy, PyTorch) ---
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
rng = np.random.default_rng(args.seed)  # used for shuffling and random crops

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
print("Device:", device, gpu)
start = time.time()

# --- load the cache ---
index = pd.read_csv(f"{args.cache}/index.csv")  # row, track_id, genre, split
print("Loading mels.npy into memory (about 2.6 GB)...")
mels = np.load(f"{args.cache}/mels.npy")        # (7994, 128, 1292), float16
assert len(mels) == len(index)

tracks = pd.read_csv(f"{args.meta}/tracks.csv", index_col=0, header=[0, 1])
index["artist"] = tracks.loc[index["track_id"], ("artist", "name")].to_numpy()

labels = sorted(index["genre"].unique())        # same alphabetical order as Level 0
y_all = index["genre"].map({g: i for i, g in enumerate(labels)}).to_numpy()
rows = {s: index.loc[index["split"] == s, "row"].to_numpy()
        for s in ["training", "validation", "test"]}
print({s: len(r) for s, r in rows.items()})

# --- one mean and std over all training values (not validation or test) ---
total, total_sq, count = 0.0, 0.0, 0
for i in range(0, len(rows["training"]), 200):
    x = mels[rows["training"][i:i + 200]].astype(np.float64)
    total, total_sq, count = total + x.sum(), total_sq + (x ** 2).sum(), count + x.size
MEAN = total / count
STD = float(np.sqrt(total_sq / count - MEAN ** 2))
print(f"Training mean {MEAN:.3f}, std {STD:.3f}")


def to_tensor(x):
    """float16 numpy (B, 128, frames) -> normalized float32 tensor (B, 1, 128, frames)."""
    x = torch.from_numpy(x).to(device).float()
    return ((x - MEAN) / STD).unsqueeze(1)


# --- the model: 4 conv blocks, then average over frequency and time, then a linear layer ---
def block(c_in, c_out):
    # 3x3 convolution, batch norm, ReLU, then halve height and width
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                         nn.ReLU(), nn.MaxPool2d(2))


model = nn.Sequential(
    block(1, 16), block(16, 32), block(32, 64), block(64, 128),  # (128, 431) -> (8, 26)
    nn.AdaptiveAvgPool2d(1), nn.Flatten(),                       # one 128-number summary
    nn.Dropout(args.dropout),
    nn.Linear(128, len(labels)),                                 # one score per genre
).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model: {n_params:,} parameters")


def train_batch(idx):
    starts = rng.integers(0, FRAMES - CROP + 1, size=len(idx))  # a random 10 s crop per clip
    x = np.stack([mels[i, :, s:s + CROP] for i, s in zip(idx, starts)])
    return to_tensor(x), torch.from_numpy(y_all[idx]).to(device)


@torch.no_grad()
def predict(split_rows):
    """Scores per track (n, 8): the average of the scores of the three 10 s crops."""
    model.eval()
    out = []
    for i in range(0, len(split_rows), 64):
        idx = split_rows[i:i + 64]
        scores = sum(model(to_tensor(mels[idx, :, s:s + CROP])) for s in EVAL_STARTS)
        out.append(scores.cpu() / len(EVAL_STARTS))
    return torch.cat(out)


# --- train, keeping the epoch with the best validation accuracy ---
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
             if args.schedule == "cosine" else None)
loss_fn = nn.CrossEntropyLoss()
y_va = torch.from_numpy(y_all[rows["validation"]])
best_acc, best_epoch, best_state, history = -1.0, 0, None, []

for epoch in range(1, args.epochs + 1):
    model.train()
    order = rng.permutation(rows["training"])
    loss_sum = 0.0
    for i in range(0, len(order), args.batch):
        x, y = train_batch(order[i:i + args.batch])
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_sum += loss.item() * len(y)
    if scheduler is not None:
        scheduler.step()  # one step per epoch
    val_scores = predict(rows["validation"])
    val_loss = loss_fn(val_scores, y_va).item()
    val_acc = (val_scores.argmax(1) == y_va).float().mean().item()
    history.append({"epoch": epoch, "train_loss": loss_sum / len(order),
                    "val_loss": val_loss, "val_accuracy": val_acc})
    print(f"epoch {epoch:2d}  train loss {loss_sum / len(order):.4f}  val loss {val_loss:.4f}  "
          f"val acc {val_acc:.4f}  {(time.time() - start) / 60:.1f} min")
    if val_acc > best_acc:
        best_acc, best_epoch = val_acc, epoch
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
print(f"Best epoch {best_epoch}: validation accuracy {best_acc:.4f}")


def evaluate(y_true, y_pred):
    """Copy of evaluate() in level0_fma.py: same metrics, keys and label order."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


config = {
    "task": "FMA-small genre classification",
    "model": "Level 1: 4-block CNN on log-mel spectrograms (128 mels, 10 s crops)",
    **vars(args),
    "crop_frames": CROP,
    "eval_crops": EVAL_STARTS,
    "train_mean": MEAN,
    "train_std": STD,
    "n_params": n_params,
    "best_epoch": best_epoch,
    "n_train": len(rows["training"]),
    "n_val": len(rows["validation"]),
    "n_test": len(rows["test"]),
    "gpu": gpu,
    "chance_accuracy": 1 / len(labels),
}


def report(split, short):
    r = rows[split]
    true = np.array(labels)[y_all[r]]
    pred = np.array(labels)[predict(r).argmax(1).numpy()]
    metrics = evaluate(true, pred)
    if split == "validation":
        metrics["history"] = history  # loss and accuracy per epoch, for the learning curve
    config["minutes"] = round((time.time() - start) / 60, 1)
    save_results(f"{args.name}_{short}", metrics, config)
    # one row per track, for the per-genre and artist bootstrap analysis in Level 3
    pd.DataFrame({"track_id": index.loc[r, "track_id"].to_numpy(),
                  "artist": index.loc[r, "artist"].to_numpy(),
                  "genre": true, "predicted": pred}).to_csv(
        f"results/{args.name}_{short}_predictions.csv", index=False)


report("validation", "val")
if args.test:
    report("test", "test")
