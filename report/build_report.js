// Builds report/Part1_Report.docx  (run: node report/build_report.js, with `docx` resolvable)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  HeadingLevel, BorderStyle, LevelFormat, PageBreak, Footer, PageNumber, TableOfContents, VerticalAlign,
} = require("docx");

const FIG = path.join(__dirname, "figs");
const FONT = "Arial";
const PAGE_W = 11906, MARGIN = 1300;            // A4, ~0.9 in margins
const TEXT_W = PAGE_W - 2 * MARGIN;             // DXA
const MAX_IMG_PX = Math.round(TEXT_W / 1440 * 96);

// ---------- helpers -----------------------------------------------------------------------
const runs = (text) => {
  // **bold** and _italic_ inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|(?<![\w])_[^_]+_(?![\w]))/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun(text.slice(last, m.index)));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun(text.slice(last)));
  return out;
};
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120, line: 276 },
  alignment: AlignmentType.JUSTIFIED, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (text, level = 0) => new Paragraph({ children: runs(text), numbering: { reference: "bullets", level },
  spacing: { after: 60, line: 264 } });
const N = (text) => new Paragraph({ children: runs(text), numbering: { reference: "numbers", level: 0 },
  spacing: { after: 60, line: 264 } });

let figNo = 0, tabNo = 0;
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(file, caption, widthFrac = 1.0) {
  figNo += 1;
  const f = path.join(FIG, file);
  const { w, h } = pngSize(f);
  const width = Math.round(MAX_IMG_PX * widthFrac);
  const height = Math.round(width * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width, height },
        altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Figure ${figNo}. `, bold: true, size: 18 }), new TextRun({ text: caption, size: 18 })] }),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, caption, opts = {}) {
  tabNo += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const scale = TEXT_W / total;
  const w = widths.map((x) => Math.floor(x * scale));
  w[w.length - 1] += TEXT_W - w.reduce((a, b) => a + b, 0);
  const fs_ = opts.size || 18;
  const mkRow = (cells, isHead, boldRow) => new TableRow({ tableHeader: isHead, cantSplit: true,
    children: cells.map((c, i) => new TableCell({
      borders, width: { size: w[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
      margins: { top: 45, bottom: 45, left: 90, right: 90 },
      children: [new Paragraph({ alignment: i === 0 || opts.leftAll ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: [new TextRun({ text: String(c).replace(/\*\*/g, ""), bold: isHead || boldRow || /^\*\*/.test(String(c)), size: fs_ })] })],
    })) });
  const boldRows = opts.boldRows || [];
  return [
    new Paragraph({ keepNext: true, spacing: { before: 160, after: 80 },
      children: [new TextRun({ text: `Table ${tabNo}. `, bold: true, size: 18 }), new TextRun({ text: caption, size: 18 })] }),
    new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: w,
      rows: [mkRow(header, true), ...rows.map((r, k) => mkRow(r, false, boldRows.includes(k)))] }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

// ---------- content -----------------------------------------------------------------------
const body = [];

// Title page
body.push(
  new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Reading Candlestick Charts with Deep Learning", bold: true, size: 44 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 },
    children: [new TextRun({ text: "Project Part 1: Pattern Detection with YOLOv8 and Next-Day Trend Prediction with a CNN", size: 26 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Shahmeer Amir (23I-0626)", size: 24, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 }, children: [new TextRun({ text: "Faizan Ur Rehman Khan (23I-3021)", size: 24, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "November 2026", size: 22 })] }),
  pageBreak(),
);

// Table of contents
body.push(
  new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: "Contents", bold: true, size: 30 })] }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  pageBreak(),
);

// Abstract
body.push(H1("Abstract"));
body.push(P("We teach a computer to read candlestick charts that we draw ourselves from daily S&P 500 prices. From 12 tickers we render 7,116 chart images of 30 trading days (640 × 640 px) in random visual styles, and label eight candlestick patterns automatically from open, high, low and close prices, so that no box is drawn by hand. A YOLOv8n detector trained from scratch reaches **mAP@50 = 0.785** and **mAP@50-95 = 0.763** on the 2019–2020 test period with a chart-specific augmentation set (Run C). This is clearly better than no augmentation (0.694 mAP@50-95) and than standard photo augmentation (0.618), which damages the meaning of a chart because flips reverse time or swap rising and falling prices. Detection is almost perfect for shape-only patterns (Doji, Engulfing; mAP@50 ≈ 0.96–0.98), weaker for patterns that also depend on the preceding trend (Hammer 0.55), stable across the three training themes and the 2023–2024 period, but it drops by 0.28 mAP@50 on an unseen colour theme. A ResNet18 trend classifier that predicts whether the next close is higher is **not better than chance**: its test accuracy of 0.512 (95 % date-grouped bootstrap CI 0.464–0.563, 119 test days) equals the always-up baseline (0.511) and its ROC-AUC is 0.489. We save 128-dimensional chart embeddings of a market basket for Part 2."));

// 1 Introduction
body.push(H1("1. Introduction"));
body.push(P("A candlestick chart is a picture made from four numbers per day: the open, high, low and close price. Traders look for typical shapes of one to three candles (for example a Doji or a Bullish Engulfing) and believe that some of them signal a turn in the price. This project asks two questions. First, can a vision model **detect** these patterns in a chart image? This is a perception task with an exact answer, because every pattern is defined by a rule on the prices. Second, can a vision model **predict** from the chart whether the market closes higher on the next day? This is a forecasting task, and efficient markets make it very hard: an accuracy a few points above the share of up days is already a normal result."));
body.push(P("Because we draw every chart ourselves, we also know the exact position of every candle in the image. This allows us to generate thousands of labelled images without manual work and to control every source of variation (theme, grid, volume panel, moving average). We split all data strictly by time so that no information from the future reaches a model. Part 1 also produces chart embeddings of a market basket, which Part 2 combines with news sentiment."));

// 2 Data
body.push(H1("2. Data and Exploratory Analysis"));
body.push(H2("2.1 Data source and ticker selection"));
body.push(P("We use the fixed class version of the Kaggle dataset _S&P 500 Stocks: 25 Years of Data_ (sp500_stocks.csv with daily open, high, low, close and volume; sp500_companies.csv with the GICS sector). Prices are already adjusted for splits and dividends. We keep 2010-01-04 to 2024-12-31 (3,774 trading days). In the whole file 498 tickers have data in this period; 81 of them miss days, 25 have zero-volume days, 30 have days with high = low and 14 have runs of constant prices. The placeholder rows mentioned in the task are clearly visible: SW has 2,409 zero-volume days, FERG 2,079 and AMCR 1,371."));
body.push(P("We selected 20 tickers from four sectors. All 20 have a price on every one of the 3,774 trading days, no zero-volume day, no day with high = low and no constant-price run (Table 1). Set A (12 tickers) is used to train the Part 1 models; Set B (8 tickers) is kept aside and only enters through the market basket."));
body.push(...table(["Sector", "Set A (train Part 1 models)", "Set B (market basket)"], [
  ["Information Technology", "AAPL, MSFT, NVDA, ORCL", "ADBE, INTC"],
  ["Financials", "JPM, BAC, GS", "WFC, MS"],
  ["Health Care", "JNJ, PFE, UNH", "MRK, ABT"],
  ["Energy", "XOM, CVX", "COP, SLB"],
], [2.2, 3.2, 2.4], "Selected tickers. Every ticker has 3,774 of 3,774 trading days and no missing, zero-volume, high = low or constant-price day."));

body.push(H2("2.2 Missing days and price jumps"));
body.push(P("The reference calendar is the set of dates on which at least half of all tickers in the file have a price. None of the 20 selected tickers misses a day of this calendar. We then listed every day with an absolute daily return above 12 % (99 ticker-days) together with the ratio of its volume to the median volume of the previous 20 days. 55 of these days fall in the COVID-19 crash and the oil price war of March–April 2020, 27 are company events with a volume spike of three times normal or more (for example NVDA +29.8 % on 2016-11-11 after earnings and INTC −26.1 % on 2024-08-02), and 10 fall on market-wide news days (US credit downgrade in August 2011, the vaccine announcement on 2020-11-09, the US election on 2024-11-06). The remaining 7 (volume 1.3–2.8 times normal) are also real: NVDA earnings on 2023-02-23 and 2024-02-22, the market rally after the US inflation report on 2022-11-10, the chip rally on 2024-07-31, two Morgan Stanley moves during the euro debt crisis in October 2011 and the SLB oil rebound on 2020-05-18. No jump is a data error, so **no row was removed or changed**."));

body.push(H2("2.3 Distribution of daily returns"));
body.push(...table(["Ticker", "AAPL", "MSFT", "NVDA", "ORCL", "JPM", "BAC", "GS", "JNJ", "PFE", "UNH"], [
  ["Excess kurtosis", "5.19", "7.64", "8.13", "16.07", "9.92", "9.29", "8.60", "9.04", "4.73", "9.54"],
], [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], "Excess kurtosis of daily returns (Set A, part 1 of 2; a normal distribution has 0)."));
body.push(...table(["Ticker", "XOM", "CVX", "ADBE", "INTC", "WFC", "MS", "MRK", "ABT", "COP", "SLB"], [
  ["Excess kurtosis", "7.19", "23.89", "10.74", "15.77", "7.95", "9.19", "6.69", "7.08", "15.25", "11.29"],
], [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], "Excess kurtosis of daily returns (XOM, CVX and Set B)."));
body.push(P("The return histograms are in Figure 7 (Appendix A). Every ticker has a clearly positive excess kurtosis (4.7 for PFE up to 23.9 for CVX). Returns have **fat tails**: extreme days such as ±10 % occur far more often than a normal distribution with the same volatility predicts, so the standard deviation alone understates the risk of large moves. CVX, COP and SLB are highest because of the oil crash in 2020, ORCL and INTC because of single large earnings reactions."));

body.push(H2("2.4 Market basket"));
body.push(P("The price file has no index, so we build a market series from Set B. The open, high, low and close of each Set B ticker are divided by its own close on 2010-01-04 and multiplied by 100, so that no expensive stock dominates. For each day the basket OHLC is the mean of the eight rebased series and the basket volume is the sum of the eight volumes. Figure 1 shows the basket and the time split."));
body.push(...figure("basket_split.png", "Market basket of the eight Set B tickers (2010-01-04 = 100) and the four time periods."));

body.push(H2("2.5 Time split"));
body.push(P("Train 2010–2017, validation 2018, test 2019–2020 and recent 2023–2024; 2021 and 2022 are not used. A 30-day window **and** the day after it must lie completely inside one period, so each period loses its first 29 days and its last day as window end dates (Table 5)."));
body.push(P("**Why a random split would be wrong.** Neighbouring windows share up to 29 of 30 days, and all tickers move with the same market on the same day. A random split would put nearly identical charts and the same market days into training and test, so the test score would measure memorisation of known days instead of prediction of an unseen future, and it would be too optimistic."));

body.push(H2("2.6 Survivorship bias"));
body.push(P("The price file contains only companies that are in the S&P 500 today. Companies that went bankrupt, were taken over or were removed from the index after a bad period are missing, so every stock we can choose survived 2010–2024, and stocks survive mostly because they did well. A back-test on this universe sees more winners than an investor in 2010 would have faced: average returns, the share of up days and trend-following signals all look better than they really were, and a model can learn \"prices tend to go up\" from a sample that was selected for exactly that property."));

// 3 Charts and labels
body.push(H1("3. Chart Drawing and Labelling"));
body.push(H2("3.1 Rendering"));
body.push(P("Each image shows 30 consecutive trading days of one Set A ticker and is drawn with matplotlib at 6.4 × 6.4 inches and 100 dpi (640 × 640 px). We save it without bbox_inches=\"tight\", so that the transformation from data coordinates to pixels is exact. The style is chosen at random for every image: theme (light, dark or blue-white, one third each), grid on/off, volume panel on/off and a 10-day moving average on/off (each with probability 0.5). The moving average is computed only from closes inside the window. The blue-white theme uses hollow white bodies for rising and filled blue bodies for falling candles. A fourth theme (sepia) is never used in training and only serves the robustness test. Figure 2 shows the complete pipeline; Figure 10 (Appendix B) shows one window in all 24 training styles."));
body.push(...figure("diag_pipeline.png", "Chart drawing and labelling pipeline. Labels and pixel boxes are produced by the same code that draws the chart."));
body.push(P("**Windows.** Training windows are 300 random end dates per ticker in 2010–2017 (3,600 images). Validation, test and recent windows end every 4 trading days on the **same dates for all 12 tickers**, so every date has exactly one image per ticker (Table 5). Because neighbouring evaluation windows overlap by 26 of 30 days, the effective number of independent test cases is much smaller than the number of images."));

body.push(H2("3.2 Pattern rules"));
body.push(P("For each candle we compute body = |C − O|, range = H − L, upper wick = H − max(O, C) and lower wick = min(O, C) − L. The trend before candle i uses only candles of the same window: r = C[i−1] / C[i−6] − 1; it is a down-trend if r < −1 %, an up-trend if r > +1 %, and undefined for the first six candles. Table 4 gives every rule with its thresholds."));
body.push(...table(["Pattern", "Candles", "Rule (all thresholds)"], [
  ["Doji", "1", "body ≤ 0.10 · range"],
  ["Hammer", "1", "down-trend; body > 0.10 · range; lower wick ≥ 2 · body; upper wick ≤ 0.15 · range"],
  ["Shooting Star", "1", "up-trend; body > 0.10 · range; upper wick ≥ 2 · body; lower wick ≤ 0.15 · range"],
  ["Marubozu", "1", "body ≥ 0.90 · range and range ≥ 0.5 · median range of the window"],
  ["Bullish Engulfing", "2", "c1 falling, c2 rising; O2 ≤ C1; C2 ≥ O1; body2 > body1"],
  ["Bearish Engulfing", "2", "c1 rising, c2 falling; O2 ≥ C1; C2 ≤ O1; body2 > body1"],
  ["Morning Star", "3", "c1 falling with body1 ≥ 0.6 · range1; body2 ≤ 0.3 · body1 and max(O2, C2) ≤ middle of c1 body; c3 rising with C3 > middle of c1 body"],
  ["Evening Star", "3", "c1 rising with body1 ≥ 0.6 · range1; body2 ≤ 0.3 · body1 and min(O2, C2) ≥ middle of c1 body; c3 falling with C3 < middle of c1 body"],
], [1.7, 0.8, 6.0], "Pattern rules. Hammer and Shooting Star require the trend because the same shape without it is a different pattern (hanging man, inverted hammer).", { leftAll: true }));
body.push(P("**Days with almost no range.** If range < 0.1 % of the close, the candle is treated as flat and is excluded from every pattern, because its body and wick ratios are meaningless (division by almost zero). The selected tickers have no day with high = low, so this rule rarely fires; it protects the rules rather than changing the labels."));
body.push(P("**Boxes.** Every pattern whose candles all lie inside the window gets a box. Boxes of different patterns may overlap and one candle may belong to several patterns. A box runs horizontally from the left edge of the first candle to the right edge of the last (body width 0.6 days) and vertically from the lowest low to the highest high of its candles, with 2 px padding. The corners are converted to pixels with ax.transData and written in YOLO format (class, centre x, centre y, width, height, normalised by 640). The **trend label** is next_day_up = 1 if the close of the first trading day after the window is higher than the last close in the window."));

body.push(H2("3.3 Dataset and class balance"));
body.push(...table(["Split", "Period", "Images", "Distinct end dates", "Pattern boxes", "Share next_day_up = 1"], [
  ["train", "2010–2017", "3,600", "1,693", "26,457", "0.522"],
  ["val", "2018", "672", "56", "5,133", "0.528"],
  ["test", "2019–2020", "1,428", "119", "10,398", "0.511"],
  ["recent", "2023–2024", "1,416", "118", "10,801", "0.510"],
], [1, 1.3, 1, 1.4, 1.3, 1.6], "Image datasets (Set A only; evaluation dates are shared by all 12 tickers)."));
body.push(...table(["Pattern", "Train", "Val", "Test", "Recent", "Share of train boxes"], [
  ["Doji", "11,574", "2,185", "4,342", "4,800", "43.7 %"],
  ["Bearish Engulfing", "3,972", "944", "1,623", "1,794", "15.0 %"],
  ["Bullish Engulfing", "3,600", "554", "1,385", "1,245", "13.6 %"],
  ["Marubozu", "3,443", "627", "1,348", "1,258", "13.0 %"],
  ["Hammer", "1,006", "167", "435", "356", "3.8 %"],
  ["Shooting Star", "988", "229", "520", "412", "3.7 %"],
  ["Evening Star", "986", "199", "382", "536", "3.7 %"],
  ["Morning Star", "888", "228", "363", "400", "3.4 %"],
], [1.8, 1, 1, 1, 1, 1.4], "Number of pattern boxes per class and split."));
body.push(P("**Imbalance** (Table 6 and Figure 8, Appendix A). Doji alone makes up 44 % of all training boxes, the four rare classes only 3–4 % each. Single-candle shapes with one loose condition (Doji, Marubozu) occur every few days. Engulfing patterns need a specific relation between two candles. Hammer and Shooting Star also need a prior trend, and Morning and Evening Star need three candles in a strict order. This is the natural frequency of these shapes in daily stock data; we did not resample it and report the detection metrics per class instead."));
body.push(P("The share of up days (Figure 9, Appendix A) is close to one half everywhere: 51.3 % in the training years, between 48.5 % (2015) and 55.2 % (2019) per year, and 51.1 % and 51.0 % in the test and recent images. A model that always says \"up\" is therefore already right about 51 % of the time."));

// 4 YOLO
body.push(H1("4. Pattern Detection with YOLOv8"));
body.push(H2("4.1 Model and training settings"));
body.push(P("We use YOLOv8n built from its configuration file yolov8n.yaml (Figure 3). No pretrained weights are loaded (pretrained=False, amp=False, so the AMP check does not download a checkpoint). The model has 3.01 M parameters and 8.2 GFLOPs. All three runs use identical settings (Table 7); only the augmentation changes."));
body.push(...figure("diag_yolo.png", "YOLOv8n architecture as used here: CSPDarknet backbone, PAN-FPN neck and an anchor-free decoupled head at three scales."));
body.push(...table(["Setting", "Value"], [
  ["Model", "YOLOv8n from yolov8n.yaml, random initialisation, 8 classes"],
  ["Epochs / early stopping", "60 fixed epochs, no early stopping; best epoch chosen by validation fitness"],
  ["Image size, batch", "640 × 640, batch 32"],
  ["Optimiser", "SGD, lr0 = 0.01, final lr factor 0.01, momentum 0.937, weight decay 5e-4, 3 warm-up epochs"],
  ["Other", "seed 42, deterministic = True, AMP off, close_mosaic = 10, images cached in RAM"],
  ["Software / hardware", "Ultralytics 8.3.40, PyTorch 2.11 (CUDA 13.0), Python 3.13, NVIDIA Tesla T4 16 GB (Kaggle)"],
  ["Training time", "Run A 69.1 min, Run B 69.5 min, Run C 69.6 min"],
], [2.2, 6.3], "YOLOv8 training settings, identical for Runs A, B and C.", { leftAll: true }));

body.push(H2("4.2 Augmentation runs"));
body.push(P("**Run A** sets every Ultralytics augmentation to zero (HSV, rotation, translation, scale, shear, perspective, both flips, mosaic, mixup, copy-paste, erasing). Ultralytics also applies light Albumentations transforms (Blur, MedianBlur, ToGray and CLAHE, p = 0.01 each) when the package is installed. We switched these off in **all three runs** by patching the Albumentations class so that its transform is empty; the training log still prints the list when the class is built, but the transforms are never applied. **Run B** uses standard augmentation: horizontal flip p = 0.5, vertical flip p = 0.2, mosaic 1.0, rotation ±10°, shear ±5° and colour jitter (hue 0.015, saturation 0.7, value 0.4). **Run C** is our chart-specific set: brightness (value 0.3), scale ±10 % and shift ±5 %, plus a copy of the training set in which every image is re-compressed as JPEG (quality 30–90) with p = 0.5 and receives Gaussian pixel noise (σ = 3–10) with p = 0.5. The number of images and the labels stay the same because JPEG and noise do not change the geometry."));
body.push(...table(["Run B augmentation", "Keeps chart meaning?", "Reason"], [
  ["Horizontal flip (0.5)", "No", "Reverses time. A Bullish Engulfing read right-to-left has the large candle first; the trend before a Hammer now lies after it; Morning and Evening Star change order. The class label becomes wrong."],
  ["Vertical flip (0.2)", "No", "Swaps rising and falling prices: Hammer becomes a Shooting-Star shape, Bullish becomes Bearish Engulfing, Morning becomes Evening Star, and the candle colours no longer match the direction."],
  ["Rotation ±10°, shear ±5°", "Partly", "Tilts vertical wicks and horizontal bodies, so body/wick ratios that define Doji, Hammer and Marubozu change and the axis-aligned box becomes loose."],
  ["Mosaic", "Partly", "Each tile keeps its geometry, but four unrelated charts with different price scales are glued together and patterns at the tile edges are cut."],
  ["Colour jitter (HSV)", "Partly", "Brightness is harmless, but hue and saturation shifts can turn green candles red, i.e. change the visual cue for direction."],
], [1.7, 1.3, 5.5], "Does each Run B augmentation keep the meaning of a chart?", { leftAll: true }));

body.push(H2("4.3 Results of the three runs"));
body.push(...table(["Run", "Augmentation", "Test P", "Test R", "Test mAP@50", "Test mAP@50-95", "Val mAP@50-95"], [
  ["A", "none", "0.644", "0.710", "0.710", "0.694", "0.716"],
  ["B", "standard", "0.618", "0.686", "0.682", "0.618", "0.633"],
  ["C", "chart-specific", "0.724", "0.726", "0.785", "0.763", "0.781"],
], [0.6, 1.5, 1, 1, 1.2, 1.4, 1.4], "Detection results on the test split (1,428 images, 10,398 boxes). P and R are the means over classes. The best run by validation mAP@50-95 is C.", { boldRows: [2] }));
body.push(...figure("yolo_loss.png", "Training (top) and validation (bottom) losses of the three runs."));
body.push(P("Run C is best on every metric and was selected as best run on validation mAP@50-95 (0.781). It improves test mAP@50-95 by 0.069 over Run A, while Run B is 0.076 **below** Run A. In Run A the validation mAP@50-95 peaked at about 0.72 around epoch 25 and then slowly fell while the training loss kept decreasing, a clear sign of over-fitting without augmentation. Run B has the highest and noisiest validation losses throughout (Figure 4): the flipped images carry labels that contradict the unflipped ones. With one run per setting a difference of about 0.01 could be noise, but gaps of about 0.07 in both directions are consistent with the reasoning in Table 8."));

body.push(H2("4.4 Best run (C): per-class results and confusion matrix"));
body.push(...table(["Class", "Test boxes", "Precision", "Recall", "mAP@50", "mAP@50-95"], [
  ["Doji", "4,342", "0.864", "0.968", "0.976", "0.963"],
  ["Hammer", "435", "0.523", "0.531", "0.552", "0.539"],
  ["Shooting Star", "520", "0.790", "0.449", "0.648", "0.627"],
  ["Marubozu", "1,348", "0.704", "0.857", "0.877", "0.843"],
  ["Bullish Engulfing", "1,385", "0.862", "0.940", "0.963", "0.951"],
  ["Bearish Engulfing", "1,623", "0.812", "0.957", "0.955", "0.943"],
  ["Morning Star", "363", "0.558", "0.560", "0.634", "0.602"],
  ["Evening Star", "382", "0.682", "0.544", "0.676", "0.636"],
  ["All (mean)", "10,398", "0.724", "0.726", "0.785", "0.763"],
], [1.8, 1.1, 1.1, 1.1, 1.1, 1.2], "Per-class test results of Run C.", { boldRows: [8] }));
body.push(P("The classes fall into two groups. Patterns defined only by the shape of the candles are detected almost perfectly (Doji, both Engulfings: mAP@50 0.955–0.976; Marubozu 0.877). Patterns that also depend on the trend before them, or that are rare, are much weaker (Hammer 0.552, Shooting Star 0.648, Morning Star 0.634, Evening Star 0.676). The trend condition compares two closes six days apart with a 1 % threshold, a small numeric difference that is hard to read from pixels."));
body.push(...figure("yolo_cm.png", "Confusion matrix of Run C on the test split (columns: true class, rows: predicted class).", 0.8));
body.push(P("The model almost never confuses two pattern classes. The only visible confusions are Shooting Star → Doji (37) and Hammer → Doji (20), i.e. candles whose body is close to the 10 % Doji threshold. Almost all errors are against the background: missed patterns (bottom row, e.g. 243 Shooting Stars and 185 Hammers) and extra detections where no rule fired (right column, e.g. 639 extra Doji and 516 extra Marubozu). These are mostly candles just on the other side of a threshold."));

body.push(H2("4.5 Themes, recent data and robustness"));
body.push(...table(["Evaluation set (Run C)", "Images", "mAP@50", "Change vs. test"], [
  ["Test, all themes", "1,428", "0.785", "–"],
  ["Test, light theme", "480", "0.783", "−0.003"],
  ["Test, dark theme", "474", "0.782", "−0.004"],
  ["Test, blue-white theme", "474", "0.797", "+0.012"],
  ["Recent 2023–2024", "1,416", "0.782", "−0.004"],
  ["Test resized to 480 × 480, JPEG quality 25", "1,428", "0.760", "−0.025"],
  ["Test redrawn in unseen sepia theme", "1,428", "0.508", "−0.277"],
], [3.6, 1, 1, 1.3], "mAP@50 of Run C per theme, on the recent set and under two robustness changes."));
body.push(P("The three training themes give nearly the same mAP@50 (0.782–0.797), and the recent period is as good as the test period (0.782). The pattern rules are scale-free, so a 2023 chart looks like a 2019 chart to the detector. Down-scaling to 480 px with strong JPEG compression costs only 0.025. This test is not fully unseen for Run C, which was trained with JPEG quality 30–90, so it mostly shows that the extra 480 px down-scaling is harmless. The **unseen sepia theme** is the real robustness test: mAP@50 drops by 0.277 to 0.508. The detector has learned to rely on the exact candle colours of the training themes (green/red, hollow/filled blue), and olive and brown candles break this cue."));
body.push(P("**Speed.** Run C needs 4.1 ms of inference per image on the T4 (0.3 ms pre-processing and 1.0 ms post-processing, about 5.4 ms in total)."));

// 5 CNN
body.push(H1("5. Next-Day Trend with a CNN"));
body.push(H2("5.1 Model, training and baselines"));
body.push(P("The input is a 30-day chart image, the output the probability that the next close is higher than the last close of the window. We use ResNet18 with ImageNet weights and replace its final layer by Linear(512 → 128) → ReLU → Dropout(0.3) → Linear(128 → 1) (Figure 6). The 128-dimensional ReLU output is the chart embedding. Images are resized to 224 × 224 and normalised with the ImageNet mean and standard deviation. We train with binary cross-entropy, AdamW (learning rate 1e-4 for the backbone and 1e-3 for the head, weight decay 1e-4), batch size 64 and at most 15 epochs, with early stopping on the 2018 validation loss (patience 3). The CNN is trained only on Set A charts up to 2017; Set B and the basket are never used for training."));
body.push(...figure("diag_cnn.png", "Trend CNN: ResNet18 backbone with a 128-d embedding layer and a sigmoid output."));
body.push(P("**Baselines.** (i) The majority class: the more common direction among all Set A trading days 2010–2017 (51.3 % up, so always \"up\"). (ii) Logistic regression on the last five daily returns of the same ticker (standardised); the regularisation strength C was chosen on 2018 from {0.001, 0.01, 0.1, 1, 10}, which gave C = 10."));
body.push(P("**Training.** The validation loss was lowest after the first epoch (0.691) and rose afterwards (0.695, 0.727, 0.731) while the training loss fell from 0.707 to 0.587. Early stopping therefore stopped after epoch 4 and restored the epoch-1 weights (training time 0.9 min). The network can fit the training charts, but nothing it learns carries over to 2018, which already indicates that the charts contain little information about the next day."));

body.push(H2("5.2 Results and confidence intervals"));
body.push(P("The confidence intervals use a bootstrap over **trading dates**: we draw the distinct window end dates with replacement (2,000 resamples) and keep all 12 images of a drawn date together, because the 12 tickers share the same market day. Differences between models are bootstrapped on the same resampled dates."));
body.push(...table(["Split", "Model", "Accuracy", "95 % CI", "F1 (up)", "ROC-AUC"], [
  ["Test", "Majority class (always up)", "0.511", "0.462 – 0.568", "0.677", "n/a"],
  ["Test", "Logistic regression, 5 returns", "0.531", "0.487 – 0.577", "0.659", "0.533"],
  ["Test", "CNN (ResNet18)", "0.512", "0.464 – 0.563", "0.663", "0.489"],
  ["Test", "CNN − Majority", "+0.001", "−0.015 – +0.017", "", ""],
  ["Test", "CNN − Logistic regression", "−0.019", "−0.053 – +0.015", "", ""],
  ["Recent", "Majority class (always up)", "0.510", "0.465 – 0.552", "0.675", "n/a"],
  ["Recent", "Logistic regression, 5 returns", "0.511", "0.472 – 0.550", "0.657", "0.495"],
  ["Recent", "CNN (ResNet18)", "0.516", "0.475 – 0.555", "0.666", "0.505"],
  ["Recent", "CNN − Majority", "+0.006", "−0.007 – +0.020", "", ""],
  ["Recent", "CNN − Logistic regression", "+0.005", "−0.016 – +0.025", "", ""],
], [0.9, 2.6, 1, 1.6, 1, 1], "Next-day direction. Test: 1,428 images on 119 distinct days; recent: 1,416 images on 118 days."));
body.push(P("The CNN reaches 0.512 test accuracy with a 95 % CI of 0.464–0.563. The interval contains 0.5, so the CNN is **not distinguishable from chance**. Its difference to the majority baseline is +0.001 (CI −0.015 to +0.017) and its ROC-AUC is 0.489, so it adds nothing over always predicting \"up\". In fact it predicts \"up\" for 1,335 of 1,428 test images (93 %; confusion matrices in Figure 16, Appendix F) and behaves almost like the majority rule. Logistic regression is 1.9 points better on test, but this difference is not significant either (CI −0.053 to +0.015) and disappears on the recent set (0.511). Accuracy by theme on the test set is 0.544 (blue-white), 0.498 (light) and 0.494 (dark); these values are based on the same 119 days and differ by noise only."));
body.push(P("**Efficiency.** The CNN needs 3.3 ms per image on the T4 (batch size 1) and the checkpoint file is 43.0 MB."));

body.push(H2("5.3 Market-basket embeddings"));
body.push(P("For every trading day from the first day with a full 30-day window in 2010 (2010-02-16) to 2024-12-31 we draw the basket chart of the 30 days ending on that day in one fixed style (light theme, no grid, volume panel on, no moving average), pass it through the trained CNN and store the 128-dimensional output of the embedding layer. The result is chart_embeddings.npy (3,745 × 128) and embedding_index.csv (row, date and the CNN up-probability). Drawing a chart takes about 232 ms on one CPU core, far more than the 3.3 ms of the CNN, so drawing dominates the cost of the chart model in Part 2. Figure 18 (Appendix F) shows horizontal bands: 102 of the 128 dimensions are exactly zero on every day (ReLU units that never activate) and only about 25 vary. This fits a CNN that learned almost nothing beyond its ImageNet features; Part 2 should drop the constant dimensions and reduce the rest with PCA or strong regularisation."));

// 6 Discussion
body.push(H1("6. Discussion"));
body.push(H3("6.1 Which standard augmentations damaged the meaning of charts?"));
body.push(P("Horizontal and vertical flips are the clearest cases: they reverse time or swap rising and falling prices, so the class name of every direction-dependent pattern becomes wrong (Table 8). Rotation and shear distort the body/wick ratios that define Doji, Hammer and Marubozu, and hue/saturation jitter can swap the colour cue for direction. The results support this. Run B, which contains all of them, is the worst run (test mAP@50-95 0.618 against 0.694 without augmentation), and its validation losses are higher and noisier throughout training. Run C keeps only transforms that preserve time and direction (brightness, small scale and shift, JPEG, noise) and is the best run (0.763); it also reduced the over-fitting seen in Run A. Augmentation itself is therefore useful for charts, but only if it respects the meaning of the axes."));
body.push(H3("6.2 Is the CNN better than chance and than the majority baseline?"));
body.push(P("No. The 95 % CI of the test accuracy (0.464–0.563) contains 0.5, and the CI of the difference to the majority baseline (−0.015 to +0.017) contains 0. The intervals are wide because the effective test size is small: the 1,428 test images come from only 119 distinct days, the 12 tickers on one day share the same market move, and neighbouring windows overlap by 26 of 30 days. Treating the 1,428 images as independent would have given an interval only about half as wide (±0.026 instead of about ±0.05) and a false impression of precision. The result agrees with the efficient-market view that a 30-day chart contains almost no information about tomorrow's direction."));
body.push(H3("6.3 Themes and test versus recent"));
body.push(P("For YOLO the three training themes differ by at most 0.016 mAP@50, so random themes in training made the detector theme-invariant within the training styles (blue-white is slightly best, possibly because hollow and filled bodies contrast strongly). The recent set matches the test set (0.782 versus 0.785) because the patterns are defined on relative prices. The invariance does not extend to unseen colours (sepia: −0.28). For the CNN the differences between themes (0.494–0.544) and between test and recent (0.512 versus 0.516) are inside the confidence intervals and carry no meaning."));
body.push(H3("6.4 Failure cases of YOLO"));
body.push(P("Appendix D (Figure 13) shows the six test images with the most errors (green: ground truth, red: prediction). Over the whole test set the most missed classes are Shooting Star (284), Hammer (210) and Marubozu (181), and the most frequent extra detections are Doji (675), Marubozu (494) and Bearish Engulfing (390). We see five causes:"));
body.push(N("**Hard thresholds.** A candle whose body is 9 % or 11 % of its range looks the same at 640 px, but only one of them is a Doji. Most extra Doji and Marubozu detections and the Hammer/Shooting Star → Doji confusions are of this kind."));
body.push(N("**Trend-dependent classes.** Hammer and Shooting Star need a 1 % move over the previous five closes; the detector often sees the right shape but cannot decide the trend condition (e.g. the missed Hammer and Shooting Star in MSFT 2020-01-03 and the missed Hammer in NVDA 2020-12-28)."));
body.push(N("**Crowded windows with overlapping boxes.** In volatile windows several patterns share candles (a Doji inside a Morning Star, two Engulfings in a row). Non-maximum suppression and the small number of three-candle examples lead to missed Stars (MSFT 2020-01-03, AAPL 2020-12-21)."));
body.push(N("**Rare classes.** Morning and Evening Star have fewer than 1,000 training boxes each, and their three-candle boxes overlap with Engulfing and Doji boxes on the same candles, which leads both to missed and to spurious Stars (spurious Morning Star in UNH 2020-01-22, missed Evening Star in ORCL 2020-07-08)."));
body.push(N("**Low-confidence detections and small candles.** Many false positives have confidence 0.25–0.5; in windows with small candles (e.g. with the volume panel on, which shrinks the price panel) a box is only a few pixels high and small position errors push the IoU below 0.5."));
body.push(H3("6.5 Running the system on a phone"));
body.push(P("YOLOv8n is small enough for a phone: 3.0 M parameters, 8.2 GFLOPs and a weight file of about 6 MB (FP16), which shrinks to about 3 MB with INT8 quantisation. Exported to TensorFlow Lite, Core ML or NCNN it should run in the order of tens of milliseconds per image on a modern phone NPU or GPU; our T4 measurement (about 5.4 ms including pre- and post-processing) is a lower bound. The ResNet18 trend model is larger (43 MB, 1.8 GFLOPs at 224 px) but would also fit, and its prediction has no value anyway. The bigger problem is the input: real screenshots use other colours, fonts, logos, indicators and crops. Our sepia test shows that an unseen colour scheme costs 0.28 mAP@50, so an app would need to crop the price panel, resize it to 640 px and fine-tune on screenshots from real trading apps, or train with colour-swapped charts."));

// 7 Conclusion
body.push(H1("7. Conclusion"));
body.push(P("Drawing the charts ourselves gave us exact pattern labels for 7,116 images at no labelling cost. A YOLOv8n trained from scratch learns to read the eight candlestick patterns well (mAP@50 0.785), especially the shape-only patterns, and is stable across themes and years. The augmentation study shows that augmentation must respect the meaning of a chart: chart-safe augmentation improved mAP@50-95 by 0.07, while standard photo augmentation with flips reduced it by 0.08. The detector depends on the colours it was trained on, which is the main obstacle for real screenshots. Reading the chart does not mean predicting the market: neither the CNN nor a logistic regression on past returns predicts the next day better than chance once the confidence interval is computed over trading days. The saved market-basket embeddings will be tested together with news sentiment in Part 2."));

// Appendix
body.push(pageBreak());
body.push(H1("Appendix"));
body.push(H2("A. Additional EDA plots"));
body.push(...figure("return_hist.png", "Histograms of daily returns 2010–2024 (log density, clipped at ±15 %). The dashed curve is a normal distribution with the same standard deviation."));
body.push(...figure("pattern_freq.png", "Pattern boxes in the 3,600 training images.", 0.75));
body.push(...figure("up_share.png", "Share of up days (next_day_up = 1) by ticker (left) and by ticker and year (right), Set A, all trading days 2010–2024."));
body.push(H2("B. Chart styles and training charts with pattern boxes"));
body.push(...figure("style_variants.png", "One AAPL window rendered in all 24 training style combinations with its automatic pattern boxes (magenta)."));
body.push(...figure("charts_boxes.png", "Twelve training charts with their automatically computed pattern boxes (first one example containing each class, then random)."));
body.push(H2("C. Test detections of Run C"));
body.push(...figure("yolo_detections.png", "Ten random test charts with the detections of Run C and their confidence scores (conf ≥ 0.25)."));
body.push(H2("D. YOLO failure cases"));
body.push(...figure("failures.png", "The six test images with the most errors (false positives + false negatives at IoU ≥ 0.5). Green: ground truth, red: prediction with confidence. Where both agree the red box covers the green one."));
body.push(H2("E. Robustness examples and Run C training copy"));
body.push(...figure("robustness.png", "The same test chart as drawn (left), resized to 480 px and saved as JPEG quality 25 (middle), and redrawn in the unseen sepia theme (right)."));
body.push(...figure("run_c_example.png", "Crop of a training chart (left) and its Run C copy with JPEG artefacts and pixel noise (right).", 0.8));
body.push(H2("F. Trend models and embeddings"));
body.push(...figure("trend_cm.png", "Confusion matrices of the three trend models on the test (top) and recent (bottom) sets."));
body.push(...figure("cnn_curves.png", "Trend CNN: training and validation loss (left), validation accuracy and ROC-AUC (right). Early stopping restored the epoch-1 weights."));
body.push(...figure("embeddings.png", "A market-basket chart in the fixed embedding style (left) and the 128-d embeddings over time (right)."));

// ---------- document -----------------------------------------------------------------------
const doc = new Document({
  creator: "Shahmeer Amir, Faizan Ur Rehman Khan",
  title: "Reading Candlestick Charts with Deep Learning – Part 1",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: "000000" } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "000000" },
        paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 25, bold: true, color: "000000" },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true, italics: true, color: "000000" },
        paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, keepLines: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 },
      margin: { top: 1300, bottom: 1300, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18 })] })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "Part1_Report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out, `(${figNo} figures, ${tabNo} tables)`);
});
