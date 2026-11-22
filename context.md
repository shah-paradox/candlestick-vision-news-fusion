# Project context (hand-off for collaborators and coding agents)

Read this first, then `assignment.md` (the full task). Status as of 2026-11-22: **Part 1 is finished and run;
Part 2 has not been started.**

## 1. What the project is
University deep-learning project, two parts, 100 points each.
- **Part 1 (done):** draw candlestick charts from daily prices, auto-label 8 patterns, train YOLOv8 from scratch
  (3 augmentation runs), train a CNN for next-day direction, export chart embeddings of a "market basket".
- **Part 2 (to do):** financial-sentiment models (simple RNN baseline, BiLSTM, Transformer encoder, all trained
  from scratch, **no BERT/FinBERT, no LLM APIs**), then predict the next-day direction of the market basket from
  daily news features, the Part 1 chart embedding, and past returns, and fuse them. Deliverable:
  `part2_nlp_fusion.ipynb`, `sentiment_results.csv`, `market_results.csv`, `hyperparameter_log.csv`, plots,
  best sentiment and fusion weights, README section, requirements.txt. See `assignment.md` Part 2 for every
  required table and check.

Team: Shahmeer Amir (23I-0626), Faizan Ur Rehman Khan (23I-3021).

## 2. Repository layout
```
Data/                         raw data, git-ignored (get it from Google Classroom)
  sp500_stocks.csv            daily OHLCV, columns: date,open,high,low,close,volume,symbol (289 MB)
  sp500_companies.csv         symbol, company, sector, ...
  dataset.csv                 Part 2 sentiment data: columns sentiment,text (positive/neutral/negative, ~32.6k rows)
  sp500_headlines_2008_2024.csv  Part 2 headlines: columns Title,Date,CP; 2008-01-02 .. 2024-03-04
part1/part1_vision.ipynb      executed Part 1 notebook (Kaggle T4) — do not edit by hand
part1/part1_vision.py         source of that notebook (jupytext percent format); edit this, then
                              `jupytext --to ipynb part1/part1_vision.py`
part1/outputs/                all Part 1 artefacts (see section 4)
part2/                        empty — put part2_nlp_fusion.ipynb and its outputs here
report/                       Part1_Report.docx + generator (node build_report.js, needs npm `docx`)
```

## 3. Fixed design decisions (keep these consistent in Part 2)
- **Tickers.** Set A (trains the Part 1 models): AAPL MSFT NVDA ORCL JPM BAC GS JNJ PFE UNH XOM CVX.
  Set B (market basket only): ADBE INTC WFC MS MRK ABT COP SLB. Four sectors: IT, Financials, Health Care, Energy.
  All 20 have all 3,774 trading days from 2010-01-04 to 2024-12-31, with no zero-volume and no high==low days.
- **Market basket** (Part 2 target): each Set B ticker's OHLC divided by its own close on 2010-01-04, times 100;
  daily mean over the 8 tickers; volume = sum. Already saved as `part1/outputs/market_basket.csv`
  (columns date,open,high,low,close,volume; 2010-01-04 .. 2024-12-31).
- **Periods:** train 2010–2017, val 2018, test 2019–2020, recent 2023–2024. 2021–2022 are unused.
  Part 2's recent period is **2023-01-01 .. 2024-03-04** (the news file ends there).
  Part 2 rule: day t belongs to a period only if t **and** t+1 are both in it. Never shuffle.
- **Target (Part 2):** up = basket close[t+1] > basket close[t]. The `CP` column in the headline file is the real
  S&P 500 close. It may only be used to sanity-check the basket (e.g. correlation of daily returns), **never as
  a model input or target**.
- **No leakage:** anything used to predict t+1 must be known at the close of t. For news, state a timing rule
  (e.g. headlines dated t are used for t+1, assuming they appeared before the close), and also report the safer
  rule using only headlines dated t−1 or earlier (required by Task 5.1). Anything fitted on test data scores zero.
- **Statistics:** bootstrap CIs (≥1,000 resamples) over test days; compare every model with the price-only
  model and the majority-class reference by bootstrapping the difference on the same resampled days.
  Majority class = the more common direction in the training years. ROC-AUC = n/a for the majority reference.

## 4. Part 1 outputs that Part 2 uses
| File | Content |
|---|---|
| `chart_embeddings.npy` | float32 array (3745, 128); row i = CNN embedding of the basket chart of the 30 trading days **ending on** `embedding_index.date[i]` |
| `embedding_index.csv` | columns `row,date,cnn_prob_up`; dates 2010-02-16 .. 2024-12-31, every trading day |
| `market_basket.csv` | basket OHLCV (target and price-only features) |
| `trend_cnn.pt` | ResNet18 state_dict (`TrendNet` class in part1_vision.py, section 7), 43.0 MB |

How to align them: the embedding for date t uses prices up to and including t, so it is a valid feature for
predicting t+1. Join on `date`. Fixed embedding chart style: light theme, no grid, volume panel on, no MA.

**Important properties of the embedding (affects Part 2 analysis):**
- 102 of the 128 dimensions are exactly 0 on every day (ReLU units that never fire); only ~25 vary.
  Drop the constant columns, then use PCA or strong regularisation (the task explicitly warns about overfitting
  with ~2,000 training days).
- The CNN has **no predictive skill**: test accuracy 0.512, 95% CI [0.464, 0.563], ROC-AUC 0.489, and it predicts
  "up" for 93% of test images. Early stopping kept the epoch-1 weights. Expect the chart-only model to be about
  chance level; this is a valid finding.
- The CNN was trained on Set A charts from 2010–2017. That overlaps in time with the basket's training years
  (Discussion question 3 in Part 2 asks about this).
- Cost for the efficiency table (Task 5.2): drawing one chart ≈ 232 ms on one CPU core + CNN 3.3 ms per image on
  a T4; ResNet18 + head ≈ 11.2 M parameters.

## 5. Part 1 results (for reference and the combined report)
- YOLOv8n from scratch, 60 epochs, ~69 min/run on a T4. Test mAP@50-95: A (no aug) 0.694, B (standard aug)
  0.618, **C (chart-safe aug) 0.763** (mAP@50 0.785). Best run = C (validation mAP@50-95 0.781).
- Run C mAP@50 per theme 0.782–0.797, recent 0.782, JPEG-480 0.760, unseen sepia theme 0.508 (−0.28).
- Weakest classes: Hammer (0.55), Morning Star (0.63), Shooting Star (0.65); trend-dependent or rare.
- Trend models, test (119 days): majority 0.511, logistic regression on 5 returns 0.531 (AUC 0.533), CNN 0.512.
  No model is significantly better than chance; the same holds on recent.
- Up-day share: 51.3% in 2010–2017 (Set A), so the majority class is "up".

## 6. Environment notes / gotchas (learned the hard way on Kaggle)
- Kaggle currently runs Python 3.13 with torch 2.11. Pin `ultralytics==8.3.40`.
- Kaggle pre-installs ray/wandb/mlflow. Ultralytics' Ray Tune callback crashed training; we disable all
  integrations with `ultralytics.settings.update({...: False})` before importing YOLO (see part1_vision.py, section 6).
- Monkeypatches in notebook cells must be idempotent; re-running a patch cell caused infinite recursion once.
- `/kaggle/working` is wiped when an interactive session ends unless you use "Save Version". Download outputs.
- Part 2 sentiment data notes (from the task): the data needs further cleaning (HTML entities like `&amp;`, `<br>`
  tags, some non-English texts, emojis). Report counts and decisions. Remove duplicates **before** splitting;
  if copies of a text have different labels, drop all of them. The headline file has ~5% repeated headlines.
  Use a stratified 80/10/10 split. Use early stopping on validation loss. Choose the best model on validation,
  never on test. Run ≥3 one-at-a-time hyperparameter experiments and report validation macro-F1.
  Required sanity check: shuffle test headlines across days, rerun the news model several times, and report the
  average.

## 7. Report
The final submission must be a **LaTeX PDF of 6–10 pages** (appendices excluded), with sections Abstract,
Introduction, Part 1 Methods and Results, Part 2 Methods and Results, Discussion, Conclusion. Diagrams are
required for the chart pipeline, the YOLO and CNN models (done, in `report/figs/diag_*.png`), the text models,
and the news–chart fusion (to do). `report/Part1_Report.docx` holds the Part 1 text and figures. The Part 1
section runs about 12 pages, so it needs condensing when merged with Part 2.
