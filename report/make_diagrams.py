"""Black-and-white method diagrams for the Part 1 report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).parent / "figs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def box(ax, x, y, w, h, text, fill="white", bold=False, fs=9.5, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec="black", lw=1.2, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, text=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.2, color="black"))
    if text:
        if x0 == x1:   # vertical arrow: label to the right of the line
            ax.text(x0 + 0.12, (y0 + y1) / 2, text, ha="left", va="center", fontsize=8, style="italic")
        else:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, text, ha="center", va="bottom", fontsize=8, style="italic")


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    return fig, ax


# 1. Chart drawing and labelling pipeline -------------------------------------------------
fig, ax = canvas(11, 4.6, (0, 15), (0, 6.2))
box(ax, 0.2, 4.4, 2.6, 1.3, "sp500_stocks.csv\nOHLCV 2010–2024\n20 tickers", fs=8.5)
box(ax, 3.4, 4.4, 2.6, 1.3, "Time split\ntrain 2010–17, val 2018\ntest 2019–20\nrecent 2023–24", fs=8.5)
box(ax, 6.6, 4.4, 2.6, 1.3, "30-day window\n(Set A only), window\n+ next day in\none period", fs=8.5)
box(ax, 9.8, 4.4, 2.4, 1.3, "Random style\ntheme, grid,\nvolume, MA10", fs=8.5)
box(ax, 12.6, 4.4, 2.2, 1.3, "matplotlib\nrender\n640 × 640 PNG", fs=8.5, bold=True)
for x0, x1 in [(2.8, 3.4), (6.0, 6.6), (9.2, 9.8), (12.2, 12.6)]:
    arrow(ax, x0, 5.05, x1, 5.05)

box(ax, 6.6, 1.9, 2.6, 1.4, "Pattern rules\non OHLC: 8 classes,\n1–3 candles, trend\ninside window", fs=8.5)
box(ax, 9.8, 1.9, 2.4, 1.4, "ax.transData\ndata → pixels\nbox: lowest low\nto highest high", fs=8.5)
box(ax, 12.6, 1.9, 2.2, 1.4, "YOLO label .txt\ncls cx cy w h", fs=8.5, bold=True)
arrow(ax, 7.9, 4.4, 7.9, 3.3, "OHLC of window")
arrow(ax, 9.2, 2.6, 9.8, 2.6)
arrow(ax, 12.2, 2.6, 12.6, 2.6)
arrow(ax, 13.7, 4.4, 13.7, 3.3, "axes geometry")

box(ax, 3.4, 1.9, 2.6, 1.4, "Trend label\nnext_day_up =\nC[t+1] > C[t]", fs=8.5)
arrow(ax, 6.6, 2.6, 6.0, 2.6)
box(ax, 0.2, 1.9, 2.6, 1.4, "chart_meta.csv\nstyle, ticker, date,\nlabel, last 5\nreturns", fs=8.5, bold=True)
arrow(ax, 3.4, 2.6, 2.8, 2.6)
ax.text(7.5, 0.6, "Outputs: 3,600 train · 672 val · 1,428 test · 1,416 recent images "
        "(eval windows share end dates every 4 trading days)", ha="center", fontsize=9)
fig.savefig(OUT / "diag_pipeline.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 2. YOLOv8n -------------------------------------------------------------------------------
fig, ax = canvas(11, 4.4, (0, 15), (0, 6))
box(ax, 0.2, 2.3, 1.9, 1.4, "Chart\n640×640×3", bold=True)
box(ax, 2.6, 0.6, 3.6, 4.8, "", fill="#f2f2f2")
ax.text(4.4, 5.05, "Backbone (CSPDarknet)", ha="center", fontweight="bold", fontsize=9.5)
for i, (t, y) in enumerate([("Conv 3×3/2 → 16", 4.15), ("Conv/2 → 32 · C2f", 3.35),
                            ("Conv/2 → 64 · C2f ×2  (P3)", 2.55), ("Conv/2 → 128 · C2f ×2  (P4)", 1.75),
                            ("Conv/2 → 256 · C2f · SPPF  (P5)", 0.95)]):
    box(ax, 2.8, y, 3.2, 0.62, t, fs=8.5)
box(ax, 6.8, 0.6, 3.4, 4.8, "", fill="#f2f2f2")
ax.text(8.5, 5.05, "Neck (PAN-FPN)", ha="center", fontweight="bold", fontsize=9.5)
box(ax, 7.0, 3.6, 3.0, 0.9, "top-down: upsample\n+ concat + C2f", fs=8.5)
box(ax, 7.0, 1.4, 3.0, 0.9, "bottom-up: Conv/2\n+ concat + C2f", fs=8.5)
arrow(ax, 8.5, 3.6, 8.5, 2.3)
box(ax, 10.8, 0.6, 2.2, 4.8, "", fill="#f2f2f2")
ax.text(11.9, 5.05, "Decoupled head", ha="center", fontweight="bold", fontsize=9.5)
for y, t in [(3.8, "stride 8"), (2.6, "stride 16"), (1.4, "stride 32")]:
    box(ax, 11.0, y, 1.8, 0.8, f"{t}\nbox (DFL) | cls", fs=8)
box(ax, 13.4, 2.3, 1.5, 1.4, "NMS\n→ boxes\n8 classes", bold=True)
arrow(ax, 2.1, 3.0, 2.6, 3.0); arrow(ax, 6.2, 3.0, 6.8, 3.0); arrow(ax, 10.2, 3.0, 10.8, 3.0); arrow(ax, 13.0, 3.0, 13.4, 3.0)
ax.text(7.5, 0.1, "YOLOv8n built from yolov8n.yaml, random initialisation · 3.01 M parameters · 8.2 GFLOPs · "
        "anchor-free, losses: CIoU + DFL (box), BCE (class)", ha="center", fontsize=8.5)
fig.savefig(OUT / "diag_yolo.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 3. Trend CNN + embedding -----------------------------------------------------------------
fig, ax = canvas(11, 3.9, (0, 15), (0, 5.2))
box(ax, 0.2, 2.4, 1.9, 1.3, "Chart\nresize 224×224\nImageNet norm.", fs=8.5, bold=True)
box(ax, 2.6, 2.1, 3.6, 1.9, "ResNet18 backbone\n(ImageNet weights)\nconv1 → 4 residual stages\n→ global avg pool", fs=9)
box(ax, 6.8, 2.4, 1.7, 1.3, "512-d\nfeature", fs=9)
box(ax, 9.0, 2.4, 2.0, 1.3, "Linear 512→128\n+ ReLU", fs=9, bold=True)
box(ax, 11.5, 2.4, 1.6, 1.3, "Dropout 0.3\nLinear 128→1", fs=8.5)
box(ax, 13.5, 2.4, 1.4, 1.3, "sigmoid\nP(up)", bold=True)
for x0, x1 in [(2.1, 2.6), (6.2, 6.8), (8.5, 9.0), (11.0, 11.5), (13.1, 13.5)]:
    arrow(ax, x0, 3.05, x1, 3.05)
box(ax, 8.5, 0.3, 3.0, 1.2, "128-d embedding\nchart_embeddings.npy\n(market basket, 3,745 days)", fs=8.5, dashed=True)
arrow(ax, 10.0, 2.4, 10.0, 1.5)
ax.text(7.5, 4.6, "Trained on Set A charts 2010–2017, early stopping on 2018 (BCE loss, AdamW); "
        "never trained on Set B or the basket", ha="center", fontsize=9)
fig.savefig(OUT / "diag_cnn.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 4. Text models ---------------------------------------------------------------------------
fig, ax = canvas(11, 4.6, (0, 15), (0, 6.2))
box(ax, 0.2, 2.4, 2.2, 1.4, "headline\ntext", fs=9, bold=True)
box(ax, 3.0, 2.4, 2.4, 1.4, "lowercase, clean\nregex tokenizer\nvocab ≥ 2 + <UNK>", fs=8.5)
box(ax, 6.0, 2.4, 2.0, 1.4, "pad / truncate\n48 tokens\nembedding 100", fs=8.5)
box(ax, 8.6, 4.55, 2.8, 0.9, "Simple RNN\n1 layer, 128", fs=8.5)
box(ax, 8.6, 3.3, 2.8, 0.9, "BiLSTM\n2 layers × 128", fs=8.5)
box(ax, 8.6, 2.05, 2.8, 0.9, "Transformer\n2 blocks, 4 heads", fs=8.5)
box(ax, 12.0, 3.0, 1.5, 1.4, "masked\nmean\npool", fs=8.5)
box(ax, 13.9, 3.0, 0.9, 1.4, "Linear\n→ 3", fs=8.5, bold=True)
for x0, x1 in [(2.4, 3.0), (5.4, 6.0), (8.0, 8.6)]:
    arrow(ax, x0, 3.1, x1, 3.1)
for y in [5.0, 3.75, 2.5]:
    arrow(ax, 11.4, y, 12.0, 3.6)
arrow(ax, 13.5, 3.7, 13.9, 3.7)
ax.text(7.5, 1.1, "Cross-entropy, Adam 1e-3, batch 64, dropout 0.3, early stopping on validation loss · "
        "best model chosen on validation macro-F1", ha="center", fontsize=8.8)
ax.text(14.35, 2.2, "P(neg)\nP(neu)\nP(pos)", ha="center", fontsize=8)
fig.savefig(OUT / "diag_text.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 5. News + chart fusion -------------------------------------------------------------------
fig, ax = canvas(11, 4.4, (0, 15), (0, 6))
box(ax, 0.2, 4.2, 2.3, 1.2, "headlines\ndated t", fs=8.5, bold=True)
box(ax, 3.0, 4.2, 2.5, 1.2, "best sentiment\nmodel (P(neg/neu/pos))", fs=8.5)
box(ax, 6.0, 4.2, 2.5, 1.2, "daily mean probs\n+ log count\n+ has_news", fs=8.5)
box(ax, 0.2, 0.6, 2.3, 1.2, "basket chart\n30 days ending t", fs=8.5, bold=True)
box(ax, 3.0, 0.6, 2.5, 1.2, "Part 1 CNN\n(reference 3.3 ms)", fs=8.5)
box(ax, 6.0, 0.6, 2.5, 1.2, "128-d embedding\n→ PCA 10\n(fit on 2010–17)", fs=8.5)
box(ax, 9.2, 2.4, 2.6, 1.5, "concatenate\nnews features +\nchart components", fs=8.5, bold=True)
box(ax, 12.4, 2.4, 1.4, 1.5, "logistic\nregression", fs=8.5)
box(ax, 14.1, 2.4, 0.8, 1.5, "P(up)\nnext\nday", fs=8.5, bold=True)
arrow(ax, 2.5, 4.8, 3.0, 4.8); arrow(ax, 5.5, 4.8, 6.0, 4.8); arrow(ax, 8.5, 4.6, 9.2, 3.6)
arrow(ax, 2.5, 1.2, 3.0, 1.2); arrow(ax, 5.5, 1.2, 6.0, 1.2); arrow(ax, 8.5, 1.5, 9.2, 2.7)
arrow(ax, 11.8, 3.15, 12.4, 3.15); arrow(ax, 13.8, 3.15, 14.1, 3.15)
box(ax, 9.2, 4.85, 2.6, 0.8, "price-only: last 5 returns\n(separate baseline)", fs=8, dashed=True)
ax.text(7.5, 0.1, "Main rule: headline dated t predicts close(t+1) > close(t); lagged variant repeats the news branch "
        "with headlines from t−1", ha="center", fontsize=8.5)
fig.savefig(OUT / "diag_fusion.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("diagrams written")
