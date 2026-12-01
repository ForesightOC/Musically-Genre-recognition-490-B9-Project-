"""Level 2: the Audio Spectrogram Transformer (AST), pretrained, fine-tuned on FMA-small.

Pretrained model: MIT/ast-finetuned-audioset-10-10-0.4593 (Gong et al., Interspeech 2021).
It is a ViT-Base transformer (12 layers, 87M parameters) that cuts a spectrogram into 16x16
patches. It was initialized from an ImageNet ViT, then trained on AudioSet (about 2 million
10 s YouTube clips, 527 sound classes, many of them music genres and instruments).
Fine-tuning: replace its 527-class head with a new 8-class linear layer, then train the whole
network with a small learning rate for a few epochs.

Needs the cache written by level2_cache_fbank.py (fbank.npy, index.csv), copied to local
disk first because reading random crops from Drive is slow:
    !cp -r /content/drive/MyDrive/fma_ast_cache /content/

Same protocol as level1_cnn.py: training uses a random crop of each clip every epoch;
validation cuts each 30 s clip into three crops that cover it and averages their scores;
the model is scored on validation after every epoch, and the best epoch is kept.
Here a crop is 1024 frames = 10.24 s, the input length AST was pretrained on.

Run on Colab (T4 GPU), from the repository folder:
    python level2_ast.py --epochs 1 --train-limit 400 --name level2_smoke  # timing check
    python level2_ast.py --seed 0 --name level2_ast_seed0 --test             # then seeds 1, 2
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
from transformers import ASTForAudioClassification, get_linear_schedule_with_warmup

from mustcite import save_results

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"

p = argparse.ArgumentParser()
p.add_argument("--cache", default="/content/fma_ast_cache")
p.add_argument("--meta", default="/content/fma_metadata")
p.add_argument("--name", default="level2_ast", help="results/<name>_val.json etc.")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--weight-decay", type=float, default=0.01)
p.add_argument("--warmup", type=float, default=0.1, help="fraction of steps with rising lr")
p.add_argument("--freeze", type=int, default=0,
               help="freeze the patch embedding and the lowest N of the 12 layers (faster)")
p.add_argument("--train-limit", type=int, default=0, help="use only N training clips (timing check)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--test", action="store_true", help="also evaluate on test: do this only once")
args = p.parse_args()

CROP = 1024                  # 10.24 s at 10 ms per frame: AST's pretraining input length
FRAMES = 2998                # a full 30 s clip in the cache
EVAL_STARTS = [0, 987, 1974]  # three 10.24 s crops that together cover the 30 s clip

# --- fix the random seeds (Python, NumPy, PyTorch); the new head is initialized from these ---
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

# --- load the cache (memory-mapped: crops are read from disk when needed) ---
index = pd.read_csv(f"{args.cache}/index.csv")      # row, track_id, genre, split
fbank = np.load(f"{args.cache}/fbank.npy", mmap_mode="r")  # (7994, 2998, 128), float16
assert len(fbank) == len(index)

tracks = pd.read_csv(f"{args.meta}/tracks.csv", index_col=0, header=[0, 1])
index["artist"] = tracks.loc[index["track_id"], ("artist", "name")].to_numpy()

labels = sorted(index["genre"].unique())        # same alphabetical order as Levels 0 and 1
y_all = index["genre"].map({g: i for i, g in enumerate(labels)}).to_numpy()
rows = {s: index.loc[index["split"] == s, "row"].to_numpy()
        for s in ["training", "validation", "test"]}
if args.train_limit:
    rows["training"] = rows["training"][:args.train_limit]
print({s: len(r) for s, r in rows.items()})

# --- the model: pretrained AST, with a new 8-class head (the old 527-class head is dropped) ---
model = ASTForAudioClassification.from_pretrained(
    MODEL, num_labels=len(labels), ignore_mismatched_sizes=True,
    id2label=dict(enumerate(labels)), label2id={g: i for i, g in enumerate(labels)},
).to(device)
if args.freeze:
    frozen = [model.audio_spectrogram_transformer.embeddings,
              *model.audio_spectrogram_transformer.encoder.layer[:args.freeze]]
    for part in frozen:
        for param in part.parameters():
            param.requires_grad = False
n_params = sum(p.numel() for p in model.parameters())
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: {n_params:,} parameters, {n_trainable:,} trained")


def to_tensor(x):
    """float16 numpy (B, frames, 128), already normalized by the extractor -> float32 tensor."""
    return torch.from_numpy(np.ascontiguousarray(x)).to(device).float()


def train_batch(idx):
    starts = rng.integers(0, FRAMES - CROP + 1, size=len(idx))  # a random 10.24 s crop per clip
    x = np.stack([fbank[i, s:s + CROP] for i, s in zip(idx, starts)])
    return to_tensor(x), torch.from_numpy(y_all[idx]).to(device)


@torch.no_grad()
def predict(split_rows):
    """Scores per track (n, 8): the average of the scores of the three 10.24 s crops."""
    model.eval()
    out = []
    for i in range(0, len(split_rows), 32):
        clips = fbank[split_rows[i:i + 32]]      # read 32 full clips once, then crop
        scores = 0
        for s in EVAL_STARTS:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                scores = scores + model(to_tensor(clips[:, s:s + CROP])).logits.float()
        out.append((scores / len(EVAL_STARTS)).cpu())
    return torch.cat(out)


# --- train: AdamW, linear warmup then linear decay (the BERT fine-tuning recipe) ---
steps_per_epoch = (len(rows["training"]) + args.batch - 1) // args.batch
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=args.lr, weight_decay=args.weight_decay)
scheduler = get_linear_schedule_with_warmup(
    opt, int(args.warmup * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs)
# mixed precision: the forward pass runs in float16 (about 2x faster on a T4); the scaler
# multiplies the loss so that small float16 gradients don't round to zero
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
loss_fn = nn.CrossEntropyLoss()
y_va = torch.from_numpy(y_all[rows["validation"]])
best_acc, best_epoch, best_state, history = -1.0, 0, None, []

for epoch in range(1, args.epochs + 1):
    model.train()
    order = rng.permutation(rows["training"])
    loss_sum = 0.0
    for step, i in enumerate(range(0, len(order), args.batch), 1):
        x, y = train_batch(order[i:i + args.batch])
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            loss = loss_fn(model(x).logits.float(), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        scheduler.step()  # one step per batch
        loss_sum += loss.item() * len(y)
        if step % 100 == 0:
            print(f"  epoch {epoch} step {step}/{steps_per_epoch}  loss {loss.item():.3f}  "
                  f"{(time.time() - start) / 60:.1f} min")
    val_scores = predict(rows["validation"])
    val_loss = loss_fn(val_scores, y_va).item()
    val_acc = (val_scores.argmax(1) == y_va).float().mean().item()
    history.append({"epoch": epoch, "train_loss": loss_sum / len(order),
                    "val_loss": val_loss, "val_accuracy": val_acc})
    print(f"epoch {epoch:2d}  train loss {loss_sum / len(order):.4f}  val loss {val_loss:.4f}  "
          f"val acc {val_acc:.4f}  {(time.time() - start) / 60:.1f} min")
    if val_acc > best_acc:
        best_acc, best_epoch = val_acc, epoch
        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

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
    "model": f"Level 2: AST ({MODEL}), pretrained on AudioSet, fine-tuned, 10.24 s crops",
    **vars(args),
    "crop_frames": CROP,
    "eval_crops": EVAL_STARTS,
    "precision": "mixed float16",
    "n_params": n_params,
    "n_trainable": n_trainable,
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
    # one row per track, for the per-genre and artist analysis in Level 3
    pd.DataFrame({"track_id": index.loc[r, "track_id"].to_numpy(),
                  "artist": index.loc[r, "artist"].to_numpy(),
                  "genre": true, "predicted": pred}).to_csv(
        f"results/{args.name}_{short}_predictions.csv", index=False)


report("validation", "val")
if args.test:
    report("test", "test")
