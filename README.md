# candlestick-vision-news-fusion

YOLOv8 trained from scratch to detect candlestick patterns on synthetic charts, a ResNet18 next-day trend CNN,
plus RNN/BiLSTM/Transformer news sentiment fused with chart embeddings for next-day market direction.
Time-split evaluation with date-grouped bootstrap CIs.

**Team:** Shahmeer Amir (23I-0626), Faizan Ur Rehman Khan (23I-3021)

## Repository layout

```
assignment.md              full task description (Parts 1 and 2)
context.md                 project context / hand-off notes for collaborators and coding agents
requirements.txt
Data/                      raw data (git-ignored, see below)
part1/
  part1_vision.ipynb       executed notebook (Kaggle, Tesla T4) — Part 1 deliverable
  part1_vision.py          editable source of the notebook (jupytext percent format)
  outputs/                 weights, result CSVs, embeddings, figures
part2/
  part2_nlp_fusion.ipynb   executed notebook — Part 2 deliverable
  part2_nlp_fusion.py      editable source of the notebook (jupytext percent format)
  outputs/                 result CSVs, weights, figures
report/
  main.tex                 combined LaTeX report (Parts 1 and 2)
  main.pdf                 compiled final report
  Part1_Report.docx        earlier Word draft of Part 1 (superseded by main.pdf)
  build_report.js          generates the .docx (docx-js)
  make_diagrams.py         black-and-white method diagrams
  figs/                    figures used in the report
```

## Data

Put the four files from Google Classroom into `Data/`:
`sp500_stocks.csv`, `sp500_companies.csv` (prices, Part 1), `dataset.csv` (sentiment texts) and
`sp500_headlines_2008_2024.csv` (headlines) for Part 2.

## Part 1 — Reading candlestick charts

### Setup (Kaggle, recommended)
1. Upload the `Data/` files as a private Kaggle dataset and attach it to a notebook.
2. Upload `part1/part1_vision.ipynb`; Settings → Accelerator **GPU T4**, Internet **on**.
3. **Run All** (~4.5 h: chart rendering ~6 min, three YOLO runs ~70 min each, CNN ~1 min, embeddings ~5 min).
   The data folder is found automatically; outputs go to `/kaggle/working`.

Locally: `pip install -r requirements.txt` and run the notebook with the data in `./Data` (outputs go to `./out`).
A GPU is needed for the YOLO runs. `SMOKE=1` runs a tiny version for testing.

### Cells
| Section | What it does |
|---|---|
| 0 Setup | imports, paths, seed; installs ultralytics 8.3.40 on Kaggle |
| 1 Data | data quality, price jumps, return histograms + kurtosis, market basket |
| 2 Time split | train 2010–17, val 2018, test 2019–20, recent 2023–24 |
| 3 Pattern rules | OHLC rules for the 8 patterns + unit checks |
| 4–5 Charts | rendering (640×640, random styles), YOLO labels, dataset checks, EDA plots |
| 6 YOLOv8 | Runs A/B/C (no / standard / chart-safe augmentation), evaluation, themes, robustness, failure cases |
| 7 Trend CNN | ResNet18, baselines, date-grouped bootstrap CIs |
| 8 Embeddings | 128-d CNN embeddings of the market basket for Part 2 |
| 9–10 | summary and discussion |

Finished YOLO runs and the CNN are detected and skipped on re-runs (`RETRAIN = False`).
To regenerate the notebook from the source: `jupytext --to ipynb part1/part1_vision.py`.

### Outputs (`part1/outputs/`)
`best_yolo.pt` (Run C), `trend_cnn.pt`, `detection_results.csv`, `trend_results.csv`,
`chart_embeddings.npy` + `embedding_index.csv` (market basket), `market_basket.csv`, `chart_meta.csv`,
`cnn_history.csv`, `figures/`.

### Headline results
- YOLOv8n (Run C, chart-safe augmentation): test mAP@50 **0.785**, mAP@50-95 **0.763**; Run A 0.694, Run B 0.618 (mAP@50-95).
- Trend CNN: test accuracy 0.512, 95 % CI [0.464, 0.563] over 119 days — not better than chance or the majority baseline.

## Part 2 — News sentiment and fusion

The Part 2 notebook cleans the sentiment corpus, trains a simple RNN, a BiLSTM and a Transformer from
scratch for 3-class sentiment, scores the headlines into daily news features and compares price-only,
news-only (dated `t` and `t−1`), chart-only and fusion logistic models for the next-day direction of the
market basket from Part 1.

### Setup and run
1. Part 2 needs the four `Data/` files and the Part 1 outputs (`part1/outputs/chart_embeddings.npy` and
   `embedding_index.csv`); the path logic finds both locally and on Kaggle.
2. Locally: `pip install -r requirements.txt`, then run `part2/part2_nlp_fusion.ipynb` top to bottom
   (CPU is enough, about 1.5 h for all training; a T4 GPU takes a few minutes).
3. `RETRAIN=1` forces a full retrain. By default the notebook loads `outputs/sentiment_bundle.pt` and
   `outputs/hyperparameter_log.csv` when they exist, so a re-run skips the slow training cells but still
   recomputes every number and figure from the saved weights.
4. To regenerate the notebook from the source: `jupytext --to ipynb part2/part2_nlp_fusion.py`.

### Cells
| Section | What it does |
|---|---|
| 0 Setup | imports, paths, seed, all hyperparameters |
| 1 Data and EDA | cleaning, language filter, duplicates, split, vocabulary, class/length/top-word plots, headlines |
| 2–3 Sentiment | majority baseline and simple RNN, BiLSTM, Transformer; curves, confusion matrix, failure cases, 3 hyperparameter experiments |
| 4 Fusion | daily news features, chart PCA, price/news/chart/fusion logistic models, date-grouped bootstrap CIs, paired comparisons |
| 5–6 | headline-shuffle sanity check, efficiency, results summary, discussion |

### Outputs (`part2/outputs/`)
`sentiment_results.csv`, `market_results.csv`, `hyperparameter_log.csv`, `market_comparisons.csv`,
`sentiment_bundle.pt` (all three trained sentiment models), `best_sentiment.pt` (best on validation
macro-F1), `best_fusion.joblib`, `figures/`.

### Headline results
- Sentiment (test, 3,226 texts): BiLSTM macro-F1 **0.648**, Transformer 0.642, simple RNN 0.625;
  majority class 0.333.
- Next-day basket direction on 2019–2020 and 2023–2024-03-04: see the report; the date-grouped intervals
  are wide and no model is reliably better than always predicting the more common training direction.

## Who did what
| Member | Contribution |
|---|---|
| Shahmeer Amir | Part 1: data audit, chart rendering and pattern rules, YOLOv8 detection (Runs A/B/C, evaluation, robustness, failure cases); Part 2: text cleaning and EDA, headline timing rule, majority and simple RNN baselines, BiLSTM, hyperparameter experiments |
| Faizan Ur Rehman Khan | Part 1: trend CNN, its baselines, date-grouped bootstrap evaluation, market-basket embeddings; Part 2: Transformer encoder, daily news features, price/news/chart/fusion models, bootstrap comparisons, headline-shuffle check, efficiency |

Both members wrote and reviewed the report. AI assistants were used to help understand concepts and write code.
