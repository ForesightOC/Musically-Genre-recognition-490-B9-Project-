"""Level 3: how much of each model's validation-test gap comes from genres dominated by one artist?

No training: this script reads the per-track predictions that Levels 0, 1 and 2 already saved
(results/<run>_{val,test}_predictions.csv) and the artist names in tracks.csv. Runs on a CPU in
seconds.

"Dominated" is fixed from the metadata only, before looking at any gap: a genre is dominated if
one artist has at least half of its clips in validation or in test (see results/level3_artists.json).
That rule picks Folk (test), Hip-Hop (validation and test) and Instrumental (test).

For each level it measures the validation-test gap (val accuracy minus test accuracy) in four ways:
  all        all 8 genres, every clip counts once (the usual accuracy)
  rest       the same, but only the 5 genres that are not dominated, in both splits
  dominated  only the 3 dominated genres
  artist     every artist counts once inside its genre, then the 8 genres are averaged
Levels 1 and 2 have three seeds: a clip's score is the fraction of seeds that got it right, so
every accuracy here is the mean over the seeds; the seed standard deviation of the gap is also given.

Bootstrap: are the gaps larger than chance? Clips by one artist are not independent, so the
95% interval resamples artists (within each genre and split), and, for comparison, single clips.

Run:
    python level3_gap.py
Writes results/level3_gap.json and figures/level3_gap.png.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from mustcite import save_results

META = "fma_metadata"
SHARE = 0.5          # a genre is dominated if one artist has at least this share of its clips
B = 2000             # bootstrap resamples
SEED = 0
RUNS = {             # results/<run>_{val,test}_predictions.csv
    "Level 0": ["level0_fma"],
    "Level 1": [f"level1_cnn_seed{s}" for s in range(3)],
    "Level 2": [f"level2_ast_seed{s}" for s in range(3)],
}
SPLITS = {"val": "validation", "test": "test"}

# --- which genres are dominated by one artist (metadata only) ---
tracks = pd.read_csv(f"{META}/tracks.csv", index_col=0, header=[0, 1])
small = tracks[tracks[("set", "subset")] == "small"]
meta = pd.DataFrame({"genre": small[("track", "genre_top")], "split": small[("set", "split")],
                     "artist": small[("artist", "name")]})
labels = sorted(meta["genre"].unique())
top_share = {g: {s: meta[(meta.genre == g) & (meta.split == s)].artist.value_counts(normalize=True).iloc[0]
                 for s in SPLITS.values()} for g in labels}
dominated = [g for g in labels if max(top_share[g].values()) >= SHARE]
rest = [g for g in labels if g not in dominated]
print("Dominated genres:", dominated)


def evaluate(y_true, y_pred):
    """Copy of evaluate() in level0_fma.py: same metrics, keys and label order."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def load(runs, short):
    """One row per track: genre, artist, and c = fraction of the runs that predicted it right."""
    frames = []
    for run in runs:
        df = pd.read_csv(f"results/{run}_{short}_predictions.csv")
        # check: the CSV gives the same accuracy as the run's results file
        saved = json.load(open(f"results/{run}_{short}.json"))["metrics"]["accuracy"]
        assert abs(evaluate(df.genre, df.predicted)["accuracy"] - saved) < 1e-9, run
        frames.append(df.set_index("track_id"))
    out = frames[0][["genre", "artist"]].copy()
    out["c"] = np.mean([(f.genre == f.predicted).to_numpy() for f in frames], axis=0)
    return out


def measures(df):
    """The four accuracies of one split (see the docstring), plus recall per genre."""
    artist_acc = df.groupby(["genre", "artist"]).c.mean().groupby("genre").mean()
    return {
        "all": df.c.mean(),
        "rest": df[df.genre.isin(rest)].c.mean(),
        "dominated": df[df.genre.isin(dominated)].c.mean(),
        "artist": artist_acc.mean(),
        "per_genre": df.groupby("genre").c.mean().to_dict(),
    }


def boot_acc(df, genres, by_artist, rng):
    """B bootstrap accuracies over the given genres: within each genre, draw as many artists
    (or clips) as it has, with replacement, and pool the drawn clips."""
    right, count = np.zeros(B), np.zeros(B)
    for g in genres:
        d = df[df.genre == g]
        units = d.groupby("artist").c if by_artist else d.groupby(d.index).c
        s, n = units.sum().to_numpy(), units.size().to_numpy()
        pick = rng.integers(0, len(s), size=(B, len(s)))
        right += s[pick].sum(1)
        count += n[pick].sum(1)
    return right / count


def interval(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


results = {}
for level, runs in RUNS.items():
    data = {short: load(runs, short) for short in SPLITS}
    m = {short: measures(df) for short, df in data.items()}
    r = {k: {"val": float(m["val"][k]), "test": float(m["test"][k]),
             "gap": float(m["val"][k] - m["test"][k])} for k in ["all", "rest", "dominated", "artist"]}
    r["per_genre"] = {g: {"val": float(m["val"]["per_genre"][g]), "test": float(m["test"]["per_genre"][g]),
                          "gap": float(m["val"]["per_genre"][g] - m["test"]["per_genre"][g])}
                      for g in labels}
    # seed-to-seed spread of the gap (Levels 1 and 2 only)
    if len(runs) > 1:
        per_seed = [{short: measures(load([run], short)) for short in SPLITS} for run in runs]
        r["gap_sd_over_seeds"] = {k: float(np.std([p["val"][k] - p["test"][k] for p in per_seed], ddof=1))
                                  for k in ["all", "rest", "dominated", "artist"]}
    # bootstrap intervals of the gap; val and test are resampled independently
    r["gap_95ci"] = {}
    for name, genres in [("all", labels), ("rest", rest)]:
        for unit, by_artist in [("artists", True), ("clips", False)]:
            rng = np.random.default_rng(SEED)
            gap = boot_acc(data["val"], genres, by_artist, rng) - boot_acc(data["test"], genres, by_artist, rng)
            r["gap_95ci"][f"{name}_resample_{unit}"] = interval(gap)
    results[level] = r

# --- print the main table (percentage points) ---
print(f"\n{'':8s} {'gap all':>8s} {'gap rest':>9s} {'gap dom':>8s} {'gap artist':>11s}   95% CI all (artists)")
for level, r in results.items():
    ci = r["gap_95ci"]["all_resample_artists"]
    print(f"{level:8s} {100 * r['all']['gap']:8.1f} {100 * r['rest']['gap']:9.1f} "
          f"{100 * r['dominated']['gap']:8.1f} {100 * r['artist']['gap']:11.1f}   "
          f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]")

save_results("level3_gap", {"dominated_genres": dominated, "rest_genres": rest, "levels": results},
             {"rule": f"dominated if one artist has >= {SHARE:.0%} of a genre's clips in val or test",
              "top_artist_share": {g: {s: float(v) for s, v in d.items()} for g, d in top_share.items()},
              "runs": RUNS, "bootstrap_resamples": B, "seed": SEED,
              "seeds_combined": "per clip, the fraction of seeds that predicted it right"})

# --- figure: left, the gap per genre; right, the gap on all vs non-dominated genres ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
colors = {"Level 0": "#9e9e9e", "Level 1": "#4c78a8", "Level 2": "#f58518"}
x = np.arange(len(labels))
for i, (level, r) in enumerate(results.items()):
    ax1.bar(x + (i - 1) * 0.27, [100 * r["per_genre"][g]["gap"] for g in labels], 0.27,
            color=colors[level], label=level)
for i, g in enumerate(labels):
    if g in dominated:
        ax1.axvspan(i - 0.45, i + 0.45, color="#f2e6c9", zorder=0)
ax1.axhline(0, color="black", lw=0.8)
ax1.set_xticks(x, [g + ("*" if g in dominated else "") for g in labels], rotation=30, ha="right")
ax1.set_ylabel("val − test recall (points)")
ax1.set_title("Gap per genre (* = one artist has ≥ 50% of a split)")
ax1.legend(frameon=False)

for i, (level, r) in enumerate(results.items()):
    for j, name in enumerate(["all", "rest"]):
        lo, hi = r["gap_95ci"][f"{name}_resample_artists"]
        g = 100 * r[name]["gap"]
        ax2.errorbar(i + (j - 0.5) * 0.3, g, yerr=[[g - 100 * lo], [100 * hi - g]], fmt="o" if j == 0 else "s",
                     color=colors[level], mfc="white" if j else colors[level], capsize=3)
ax2.axhline(0, color="black", lw=0.8)
ax2.set_xticks(range(3), list(results))
ax2.set_ylabel("val − test accuracy (points)")
ax2.set_title("All genres (●) vs. the 5 others (□)\n95% interval, resampling artists")
fig.tight_layout()
fig.savefig("figures/level3_gap.png", dpi=200)
print("Saved figures/level3_gap.png")
