"""Cache the input features that the Audio Spectrogram Transformer (AST) expects.

AST was pretrained on AudioSet with its own features: 16 kHz audio, 128 Kaldi mel filterbanks,
25 ms windows every 10 ms, normalized with AudioSet's mean and std. These differ from the
Level 1 cache (22.05 kHz, librosa mels, 23 ms hop), so a pretrained AST would see unfamiliar
input. This script computes AST's own features with its Hugging Face feature extractor, for
exactly the clips in the Level 1 cache (the same 7,994 clips; the 6 broken ones stay out).

Run on Colab from the repository folder, with fma_small.zip unzipped to /content and Drive mounted:

    python level2_cache_fbank.py --audio /content/fma_small \
        --level1-index /content/drive/MyDrive/fma_cache/index.csv \
        --out /content/drive/MyDrive/fma_ast_cache

Writes to --out:
    fbank.npy   float16 array, shape (7994, 2998, 128): (clip, time frame, mel bin), normalized
    index.csv   the same rows as the Level 1 index: row, track_id, genre, split
Writes results/level2_cache_report.json. About 6.1 GB; trains nothing, uses no labels.
"""
import argparse
import os
import shutil
import time
from multiprocessing import Pool

import librosa
import numpy as np
import pandas as pd
import torch
from transformers import ASTFeatureExtractor

from mustcite import save_results

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000                      # AST was pretrained on 16 kHz audio
FRAMES = 2998                   # 30 s at a 10 ms hop: 1 + (480000 - 400) // 160

p = argparse.ArgumentParser()
p.add_argument("--audio", default="/content/fma_small")
p.add_argument("--level1-index", default="/content/drive/MyDrive/fma_cache/index.csv")
p.add_argument("--out", default="/content/drive/MyDrive/fma_ast_cache")
p.add_argument("--local", default="/content/fbank.npy", help="written here first, then copied")
args = p.parse_args()

# max_length=FRAMES: keep the whole 30 s clip (the default, 1024 frames, would cut it at 10.24 s).
# Shorter clips are padded with zeros after normalization, as the extractor does by default.
extractor = ASTFeatureExtractor.from_pretrained(MODEL, max_length=FRAMES)


def audio_path(track_id):
    tid = f"{track_id:06d}"
    return os.path.join(args.audio, tid[:3], tid + ".mp3")


def features(track_id):
    torch.set_num_threads(1)  # one thread per worker process, so the workers don't compete
    y, _ = librosa.load(audio_path(track_id), sr=SR, mono=True, duration=30.0)
    x = extractor(y, sampling_rate=SR, return_tensors="np")["input_values"][0]  # (FRAMES, 128)
    return x.astype(np.float16)


if __name__ == "__main__":
    start = time.time()
    index = pd.read_csv(args.level1_index)  # same clips, same row order as Level 1
    n = len(index)
    out = np.lib.format.open_memmap(args.local, mode="w+", dtype=np.float16, shape=(n, FRAMES, 128))
    with Pool(os.cpu_count()) as pool:
        # imap keeps the input order, so result i belongs to index row i
        for i, x in enumerate(pool.imap(features, index["track_id"], chunksize=8)):
            out[i] = x
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{n} done, {(time.time() - start) / 60:.1f} min")
    out.flush()
    del out

    os.makedirs(args.out, exist_ok=True)
    print("Copying to Drive...")
    shutil.copy(args.local, os.path.join(args.out, "fbank.npy"))
    index.to_csv(os.path.join(args.out, "index.csv"), index=False)

    report = {"n_cached": n, "cached_per_split": index["split"].value_counts().to_dict(),
              "minutes": round((time.time() - start) / 60, 1)}
    config = {"model": MODEL, "sr": SR, "frames": FRAMES, "n_mels": 128,
              "features": "ASTFeatureExtractor: Kaldi fbank, 25 ms window, 10 ms hop, "
                          "normalized with AudioSet mean and std", "dtype": "float16"}
    save_results("level2_cache_report", report, config)
