# Osabo Christopher – CSCI 490 Course Project: Music Genre Classification (FMA-small)

CSCI 490-B9 Deep Learning, NIU, Fall 2026

**AI tool use:** I used Claude (Anthropic) to choose the dataset, to write the first version of `level0_fma.py`, and to draft parts of this README, which I edited. Claude Code (Claude Opus 5.5) in VS Code set up Git and GitHub, changed how `level0_fma.py` saves its results, wrote `data_check.py`, adapted `AGENTS.md`, filled in the README's data and Level 0 tables from the files in `results/`, and ran `level0_fma.py` and `data_check.py` to produce the committed results. Every number here comes from a file in `results/`. I can explain every line of the code.

**AI tool use for the progress report:** Claude Code (Claude Opus 5.5) wrote `level1_cnn.py`, `level1_figure.py`, `level1_summary.py`, `level1_per_genre.py` and `level3_artists.py`, adapted `level1_cache_mels.py` from a script I supplied, added the Level 1 row to the results table, corrected two facts in sections 3 and 4 (the corrupted-audio check and librosa instead of torchaudio), and checked the numbers in section 7 against the files in `results/`. I ran the caching and all training runs on Colab, chose the settings on validation, and wrote section 7.

**AI tool use for Level 2, Level 3 and the final report:** Claude Code (Claude Opus 5.5) wrote `level2_cache_fbank.py`, `level2_ast.py` and `level3_gap.py`, made `level0_fma.py` also save per-track predictions (re-running it gave the same numbers), ran `level3_gap.py`, wrote the "How to reproduce" section, drafted the abstract and introduction of the report, rebuilt the report's LaTeX source in `report/`, and checked the report's numbers against `results/`. I ran the caching and the Level 2 runs on Colab, and wrote the Level 3 answer and the discussion in the report.

## 1. Task

The input is a 30-second music clip, and the output is one of 8 top-level genres: Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop or Rock. The Level 0 baseline does not read the audio directly: its input is the 140 MFCC summary statistics that FMA provides for each track.

**Example:** track 112528, "Fix yourself" by Action Will Be Taken. Label: Rock.

## 2. Motivation

Music platforms that accept uploads, such as the Free Music Archive, rely on artists to tag their own tracks, and those tags are often missing or inconsistent. A model that predicts genre from the audio could suggest or check tags at upload time, and help recommend new tracks that have no listening history yet. The task is hard because genre is defined by people, not by the sound alone: Experimental, International and Pop are broad categories that overlap with the others. The model also has to work on artists it has never heard, which is why my split keeps each artist in one set. My Level 0 baseline shows the difficulty: 50.3% on validation but 41.6% on test, against 12.5% for guessing.

## 3. Data

The data is FMA-small from the Free Music Archive dataset (Defferrard et al., ISMIR 2017, https://github.com/mdeff/fma): 8,000 clips of 30 seconds, balanced across 8 genres, 7.2 GiB of audio. The dataset's metadata is licensed CC BY 4.0, and each audio track keeps its own license from its artist.

I use the official split in `tracks.csv`, so results can be compared directly with the published baselines. No artist appears in more than one split, which `data_check.py` confirms by artist id, so a model cannot score well by recognizing an artist it has already heard.

Output of `data_check.py` (saved in `results/data_check.json`):

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Electronic | 800 | 100 | 100 |
| Experimental | 800 | 100 | 100 |
| Folk | 800 | 100 | 100 |
| Hip-Hop | 800 | 100 | 100 |
| Instrumental | 800 | 100 | 100 |
| International | 800 | 100 | 100 |
| Pop | 800 | 100 | 100 |
| Rock | 800 | 100 | 100 |
| **Total** | 6,400 | 800 | 800 |

Other checks from the same file: no track is missing its features, MFCC values or genre label, and no track is shorter than 30 seconds in the metadata. Albums do cross splits (58 train/validation, 49 train/test, 21 validation/test). Because no artist crosses splits, these must be albums with several artists, such as compilations. The metadata cannot show corrupted audio, so `level1_cache_mels.py` checks the clips themselves while it builds the log-mel spectrograms (`results/cache_report.json`): 6 of the 8,000 clips cannot be used, 3 because they cannot be decoded and 3 because they are shorter than 2 seconds. All 6 are in the training split, so Level 1 trains on 6,394 clips, and validation and test keep all 800 clips each.

Three examples of each class are in [samples.md](samples.md). When I read them, I noticed that some artists dominate some genres. All three Instrumental samples are by Blue Dot Sessions, and two of the three Folk samples come from one James Beaudreau album. This could lead the model to learn an artist instead of a genre, which would not carry over to validation and test, where every artist is new. Some clips may also not sound like their label: one Hip-Hop sample is an a cappella (vocals only), and one Pop sample was recorded live on the radio and is titled "Interview". I will measure how many training clips the top artists contribute to each genre, and use it as evidence for my Level 3 question.

## 4. Method

**Level 0 result** (from `results/level0_fma_val.json` and `results/level0_fma_test.json`; guessing gives 12.5%):

| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Level 0: logistic regression on MFCC summary features, C = 0.01 | 0.5025 | 0.4911 | 0.4163 | 0.4113 |

**Plan for the next levels.**

| Level | Model | Expected accuracy on validation |
|---|---|---:|
| 1 | CNN trained on log-mel spectrograms | 52–55% |
| 2 | Audio Spectrogram Transformer (AST), fine-tuned | 60–65% |
| 3 | The question below | – |

**Level 1:** a CNN I train myself on log-mel spectrograms (128 mel bins, 10-second crops, computed once with librosa and cached). I expect about 52–55% validation accuracy: a little better than Level 0, because the CNN sees how the sound changes over time instead of 140 summary numbers, but limited by the small training set (6,400 clips).

**Level 2:** the Audio Spectrogram Transformer (AST), `MIT/ast-finetuned-audioset-10-10-0.4593` from Hugging Face, pretrained on AudioSet and fine-tuned on my training split. I expect about 60–65% validation accuracy, because AudioSet pretraining already includes music and instruments. Published FMA-small results go much higher, but many use different splits, so I don't expect to match them.

**Level 3 question:** Why is test accuracy about 9 points below validation (50.3% vs 41.6%), and does the gap shrink with a better model?

Evidence that would answer it:

- **Is it noise?** Bootstrap the 800 validation and 800 test predictions (resample 1,000 times) to get a confidence interval for the gap. If the interval includes about 0, the gap is mostly chance.
- **Which genres drop?** Compare per-genre accuracy and the confusion matrices on validation and test. If the drop is concentrated in Experimental, International and Pop, the gap comes from broad labels, not from the model.
- **Are the splits different?** Compare validation and test metadata in `tracks.csv`: number of artists, tracks per artist, upload date. For example, a test set dominated by a few unusual artists would explain a drop.
- **Does it persist?** Measure the same gap for Level 1 and Level 2. If it stays about the same, it's in the data; if it shrinks, the baseline features were the limit.

## 5. Evaluation

The classes are balanced (100 clips per genre in validation and test), so accuracy is meaningful, and I compare it with chance at 12.5%. I also report macro-F1, which weights every genre equally and would reveal a model that ignores one genre, and the confusion matrix, because which genres get confused is the core of my Level 3 question. I choose all models, hyperparameters and epochs on validation and evaluate each final model once on test. Success: Level 2 beats Level 0 on validation by at least 10 points, and I can answer the Level 3 question with the evidence above, whichever way it comes out.


## 6. Plan

| Week | What I will do |
|---|---|
| 11/6 – 11/12 | Decode the audio once and cache 10-second log-mel spectrograms; write the PyTorch Dataset and training loop; get a first CNN run on Colab |
| 11/13 – 11/19 | Tune the CNN on validation (learning rate, dropout, epochs); evaluate once on test; progress report 11/19 with Level 1 in the results table |
| 11/20 – 11/26 | Fine-tune AST on Colab within the 30-minute limit; start the Level 3 analysis (bootstrap interval, per-genre accuracy for Levels 0 and 1) (Thanksgiving week, lighter) |
| 11/27 – 12/1 | Evaluate AST once on test; finish the Level 3 comparison across all three levels; make the slides; presentation 12/1 |
| 12/2 – 12/3 | Backup presentation date (12/3); start the IEEE final report |

## 7. Progress report

**(a) What I built.** The input is a 10-second crop of a log-mel spectrogram (1 × 128 mel bands × 431 frames), normalized with the mean and standard deviation of the training clips only. The CNN has four blocks, each with a 3×3 convolution, batch norm, ReLU and 2×2 max-pooling, with 16, 32, 64 and 128 channels. Global average pooling reduces the result to 128 numbers, followed by dropout 0.3 and a linear layer with 8 outputs, one per genre: 98,664 parameters in total. Training uses a new random crop of each clip every epoch. For evaluation, each 30-second clip is cut into three 10-second crops, and their scores are averaged. I used AdamW (learning rate 1e-3, weight decay 1e-4, batch 64) and tried two schedules on validation: a constant learning rate for 30 epochs (best epoch 25, 59.0% validation accuracy) and a cosine schedule from 1e-3 to 0 over 60 epochs (best epoch 42, 61.8%). I chose the cosine schedule and kept the epoch with the best validation accuracy in every run.

**(b) How it compares.** Over three seeds, the CNN reaches 63.0 ± 1.1% accuracy on validation and 54.5 ± 2.4% on test (macro-F1 62.0 ± 0.9 and 54.6 ± 2.2), against 50.3% and 41.6% for Level 0 and 12.5% for guessing. That is above the 52–55% I expected in the proposal. The likely reason is the input: Level 0 sees 140 MFCC statistics averaged over the whole clip, while the CNN sees how the spectrogram changes over time and learns its own features from it. Random crops during training and averaging three crops at evaluation probably help too. I did not run experiments that separate these effects; the training setup (AdamW with a cosine schedule) mattered less, about 2.8 points between my two runs.

Past the average (results/per_genre_recall.json): the CNN improves most on Experimental, Hip-Hop, Instrumental and International (16–28 points of recall on validation), genres with distinctive textures that summary statistics blur. Pop does not improve on validation (18% → 19%), where 41 of its 100 tracks are by one artist. Folk improves on test (18% → 40%) but stays far below Folk on validation (81%), because 91 of the 100 Folk test tracks are by one artist, Big Blood.

![Level 1 learning curve, seed 0](figures/level1_cnn_seed0_curve.png)

Training loss falls steadily from 1.72 to 1.03, while validation loss is noisy for the first 40 epochs and then levels off around 1.13–1.15 without rising, so the model does not clearly overfit; the kept epoch, 42, is on that plateau. The flattening coincides with the cosine schedule's learning rate getting small.

**(c) What works, what doesn't.** Cosine schedule with 60 epochs improved validation accuracy from 59.0% to 61.8% and macro-F1 from 0.570 to 0.609 over the constant schedule with 30 epochs. I changed two things at once (the schedule and the number of epochs), so I can't say which caused the gain. The seed-to-seed standard deviation is 1.1 points (range 61.8–63.9), so a 2.8-point gap is probably more than seed noise, but the constant schedule ran with one seed only; I would need three seeds of it to be sure.

Broken clips: 6 of the 8,000 clips could not be used (results/cache_report.json). Three could not be decoded, and three are under 2 seconds long. All six are in the training split, so Level 1 trains on 6,394 clips instead of 6,400, while validation and test are complete (800 each) and identical to the clips Level 0 was scored on.

**(d) What I will change.** Level 2: fine-tune the Audio Spectrogram Transformer (MIT/ast-finetuned-audioset-10-10-0.4593) on the same split.

Level 3, revised: Level 1 and the artist counts changed my question. In the test set, 91 of the 100 Folk tracks are by one artist, Big Blood, and in Level 0, Folk recall drops from 79% on validation to 18% on test. Folk loses 61 correct clips, the largest drop of any genre; overall, Level 0 gets 69 fewer clips right on test (402 vs 333). A better model did not close the gap: Level 1 loses 8.5 points from validation to test, Level 0 8.6, and Folk loses 41 correct clips on average over the seeds, the largest drop of any genre, while Level 1 gets 68 fewer clips right overall (504 vs 436); Experimental (−27) and International (−18) also drop. Other genres are also dominated by single artists in validation and test (68 of 100 Hip-Hop test tracks are by The Impossebulls, and 50 of 100 Instrumental test tracks are by Squire Tuck), while no training artist has more than 26% of its genre (results/level3_artists.json). My new question: how much of each model's validation–test gap comes from genres dominated by a single artist? Evidence: per-genre recall on validation and test for Levels 0, 1 and 2; accuracy recomputed with each artist weighted equally; and a bootstrap that resamples artists rather than clips, because clips by the same artist are not independent.

**(e) Level 2 (added for the presentation).**
*What I ran.* `level2_ast.py` fine-tunes the Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`, 86.2M parameters), a ViT-Base pretrained on ImageNet and then on AudioSet (about 2M clips, 527 sound classes). I replaced its output layer with an 8-genre linear head and trained the whole network with AdamW: learning rate 2×10⁻⁵, 3 epochs, linear warmup (10%) and decay, batch 8. The input is AST's own features (16 kHz audio, 128 filterbanks, 10 ms hop) on 10.24-second crops; at evaluation, the scores of three crops per clip are averaged, as in Level 1. I kept the epoch with the best validation accuracy and evaluated each of 3 seeds once on test.

*How it compares.* AST beats the Level 1 CNN by 3.4 points on validation (66.3 vs 63.0) and 7.0 on test (61.4 vs 54.5), and varies less between seeds. Its validation–test gap is 4.9 points, against 8.5 for Level 1 and 8.6 for Level 0. I think pretraining is the main reason: the CNN learns only from 6,394 clips, while AST has already heard millions. But AST also differs in its input features and architecture, and my runs do not separate these effects. The errors look like Level 1's: on test, Instrumental is called Folk 29 times and Folk is called Experimental 25 times (on average over the three seeds), while Hip-Hop (87%) and Electronic (81%) are the easiest. Folk test recall is still only 45%, against 84% on validation, which supports my Level 3 question.

## Results

Accuracy and macro-F1, %. 800 validation and 800 test clips, 100 per genre.
Levels 1–2: mean ± sample standard deviation over seeds 0, 1, 2. Settings chosen on validation; test used once per seed.

| Level | Model | Val acc | Val macro-F1 | Test acc | Test macro-F1 | Results files |
|---|---|---|---|---|---|---|
| – | Chance (always one genre) | 12.5 | – | 12.5 | – | – |
| 0 | Logistic regression on MFCC statistics (1 run) | 50.3 | 49.1 | 41.6 | 41.1 | `results/level0_fma_{val,test}.json` |
| 1 | CNN on log-mel spectrograms, cosine schedule | 63.0 ± 1.1 | 62.0 ± 0.9 | 54.5 ± 2.4 | 54.6 ± 2.2 | `results/level1_cnn_summary.json` |
| 2 | AST, fine-tuned | 66.3 ± 0.8 | 65.7 ± 0.9 | 61.4 ± 0.5 | 61.4 ± 0.7 | `results/level2_ast_summary.json` |

Level 3 (where the validation–test gap comes from) is in section VI of [report.pdf](report.pdf); its numbers are in `results/level3_gap.json` and `results/level3_artists.json`, and its figure is `figures/level3_gap.png`.

## How to reproduce

Run the scripts in this order. Each one writes its numbers to `results/` (and figures to `figures/`).

**1. Level 0 and the data check (laptop, CPU, a few minutes).** Download https://os.unil.cloud.switch.ch/fma/fma_metadata.zip (about 342 MiB) and unzip it next to the scripts, so that `fma_metadata/tracks.csv` exists. Then:

```
pip install -r requirements.txt
python level0_fma.py          # Level 0: chooses C on validation, then val and test once
python data_check.py          # class counts per split, artist overlap
python level3_artists.py      # artists per genre and split
```

**2. Colab setup (T4 GPU), once per session.** Mount Google Drive, then clone this repository and get the data:

```
%cd /content
!git clone https://github.com/ForesightOC/Musically-Genre-recognition-490-B9-Project- project
!wget -q https://os.unil.cloud.switch.ch/fma/fma_metadata.zip && unzip -q fma_metadata.zip
!wget -q https://os.unil.cloud.switch.ch/fma/fma_small.zip && unzip -q fma_small.zip   # 7.2 GiB of audio
%cd /content/project
```

**3. Level 1: CNN on log-mel spectrograms (Colab).** The cache is built once and saved to Drive.

```
python level1_cache_mels.py --audio /content/fma_small --meta /content/fma_metadata --out /content/drive/MyDrive/fma_cache
python level1_cnn.py --schedule cosine --epochs 60 --seed 0 --name level1_cnn_seed0 --test   # about 11 min
python level1_cnn.py --schedule cosine --epochs 60 --seed 1 --name level1_cnn_seed1 --test
python level1_cnn.py --schedule cosine --epochs 60 --seed 2 --name level1_cnn_seed2 --test
python level1_summary.py                        # mean ± sd over the 3 seeds
python level1_figure.py level1_cnn_seed0        # learning curve
python level1_per_genre.py                      # recall per genre, Levels 0 and 1
```

The two validation-only runs that chose the schedule were `python level1_cnn.py` (constant, 30 epochs, `results/level1_cnn_val.json`) and `python level1_cnn.py --schedule cosine --epochs 60 --name level1_cnn_cosine`.

**4. Level 2: fine-tuned AST (Colab).** The cache of AST input features (about 6 GB) is built once, saved to Drive, and copied to local disk before training.

```
python level2_cache_fbank.py --audio /content/fma_small --level1-index /content/drive/MyDrive/fma_cache/index.csv --out /content/drive/MyDrive/fma_ast_cache
!cp -r /content/drive/MyDrive/fma_ast_cache /content/
python level2_ast.py --seed 0 --name level2_ast_seed0 --test   # about 28 min
python level2_ast.py --seed 1 --name level2_ast_seed1 --test
python level2_ast.py --seed 2 --name level2_ast_seed2 --test
python level1_summary.py level2_ast             # mean ± sd over the 3 seeds
```

**5. Level 3 (laptop, CPU, seconds).** Copy the Level 1 and 2 files from Colab's `results/` into `results/` here (they are in this repository), then:

```
python level3_gap.py          # val-test gap on all vs non-dominated genres, artist bootstrap
```

`mustcite.py` and the `data/` folder come from the course starter repository. This project only uses `save_results` from `mustcite.py`, and `level0_task_*.py` are the starter's unused examples.

## Data source

Defferrard, Benzi, Vandergheynst and Bresson, "FMA: A Dataset for Music Analysis", ISMIR 2017. https://github.com/mdeff/fma
