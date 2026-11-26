# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Part 1 — Reading Candlestick Charts
#
# Pipeline: daily prices → 30-day windows → 640×640 chart images with automatic pattern boxes →
# **YOLOv8n** (8 pattern classes, trained from scratch, 3 augmentation runs) and a **ResNet18 trend CNN**
# (next-day direction) → 128-d chart embeddings of the market basket for Part 2.
#
# Run top to bottom. On Kaggle: attach the dataset that contains `sp500_stocks.csv` and turn on a GPU.
# Set the environment variable `SMOKE=1` for a tiny CPU test run.

# %% [markdown]
# ## 0. Setup and configuration

# %%
import os, sys, io, json, time, math, random, shutil, subprocess, warnings
from pathlib import Path

def _ensure(pkg, pip_name=None):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name or pkg], check=True)

if Path("/kaggle/working").exists():
    _ensure("ultralytics", "ultralytics==8.3.40")

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.stats import kurtosis
from joblib import Parallel, delayed
from PIL import Image, ImageDraw
warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)

def find_data_dir():
    root = Path("/kaggle/input")
    if root.exists():
        for p in root.rglob("sp500_stocks.csv"):
            return p.parent
    return Path("Data") if Path("Data").exists() else Path("../Data")   # repo root or notebooks/

DATA_DIR = find_data_dir()
ON_KAGGLE = Path("/kaggle/working").exists()
OUT = Path("/kaggle/working") if ON_KAGGLE else Path("out")
SMOKE = os.environ.get("SMOKE", "0") == "1"
if SMOKE:
    OUT = Path("out_smoke")
FIG = OUT / "figures"
YOLO_DIR = OUT / "yolo"
for d in (OUT, FIG, YOLO_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED); np.random.seed(SEED)
N_JOBS = os.cpu_count() or 2
RETRAIN = False          # True = retrain even if weights already exist

print("DATA_DIR:", DATA_DIR, "| OUT:", OUT, "| SMOKE:", SMOKE, "| CPUs:", N_JOBS)

def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")

# %% [markdown]
# ## 1. Data
#
# **Tickers.** 20 tickers from 4 GICS sectors. All were checked to have a price on every one of the
# 3,774 trading days from 2010-01-04 to 2024-12-31, no zero-volume day and no day with high = low
# (verified in the cell below).
#
# | Sector | Set A (train the Part 1 models) | Set B (market basket, Part 2) |
# |---|---|---|
# | Information Technology | AAPL, MSFT, NVDA, ORCL | ADBE, INTC |
# | Financials | JPM, BAC, GS | WFC, MS |
# | Health Care | JNJ, PFE, UNH | MRK, ABT |
# | Energy | XOM, CVX | COP, SLB |

# %%
SET_A = ["AAPL", "MSFT", "NVDA", "ORCL", "JPM", "BAC", "GS", "JNJ", "PFE", "UNH", "XOM", "CVX"]
SET_B = ["ADBE", "INTC", "WFC", "MS", "MRK", "ABT", "COP", "SLB"]
TICKERS = SET_A + SET_B
START, END = "2010-01-01", "2024-12-31"

raw = pd.read_csv(DATA_DIR / "sp500_stocks.csv", parse_dates=["date"])
companies = pd.read_csv(DATA_DIR / "sp500_companies.csv")
raw = raw[(raw.date >= START) & (raw.date <= END)].sort_values(["symbol", "date"]).reset_index(drop=True)
print("rows 2010-2024:", len(raw), "| tickers:", raw.symbol.nunique(),
      "| NaN close rows:", int(raw.close.isna().sum()))

# Master calendar: dates on which at least half of all tickers in the file have a price
cnt = raw.dropna(subset=["close"]).groupby("date").symbol.nunique()
CAL = pd.DatetimeIndex(cnt[cnt >= 0.5 * cnt.max()].index)
print("master calendar trading days:", len(CAL), CAL.min().date(), "->", CAL.max().date())

def quality_table(df):
    rows = []
    for t, g in df.groupby("symbol"):
        g = g.dropna(subset=["close"])
        same = (g.close.diff() == 0) & (g.open.diff() == 0) & (g.high.diff() == 0)
        rows.append(dict(symbol=t, days=len(g), missing_vs_calendar=len(CAL.difference(g.date)),
                         zero_volume=int((g.volume == 0).sum()), high_eq_low=int((g.high == g.low).sum()),
                         constant_price_days=int(same.sum())))
    return pd.DataFrame(rows).set_index("symbol")

q_all = quality_table(raw)
print("\nWhole file (2010-2024): tickers with missing days:", int((q_all.missing_vs_calendar > 0).sum()),
      "| with zero-volume days:", int((q_all.zero_volume > 0).sum()),
      "| with high==low days:", int((q_all.high_eq_low > 0).sum()),
      "| with constant-price days:", int((q_all.constant_price_days > 0).sum()))
print("Examples of placeholder tickers:")
print(q_all.loc[[s for s in ["SW", "FERG", "AMCR"] if s in q_all.index]])

sector = companies.set_index("symbol").sector
q_sel = quality_table(raw[raw.symbol.isin(TICKERS)]).loc[TICKERS]
q_sel.insert(0, "set", ["A"] * len(SET_A) + ["B"] * len(SET_B))
q_sel.insert(1, "sector", sector.loc[TICKERS])
q_sel

# %%
assert (q_sel.days == len(CAL)).all() and (q_sel.missing_vs_calendar == 0).all()
assert (q_sel.zero_volume == 0).all() and (q_sel.high_eq_low == 0).all()

px = {t: g.set_index("date")[["open", "high", "low", "close", "volume"]].astype(float)
      for t, g in raw[raw.symbol.isin(TICKERS)].groupby("symbol")}
DATES = px[SET_A[0]].index
assert all(px[t].index.equals(DATES) for t in TICKERS)
print("All 20 tickers share the same", len(DATES), "trading days.")

# %% [markdown]
# ### 1.1 Sudden price jumps
# Days with |daily return| > 12 %. `vol_ratio` = volume divided by the median volume of the previous
# 20 days. A real event usually comes with a volume spike or happens on a market-wide event day.

# %%
MARKET_EVENTS = {
    "2011-08-08": "US credit downgrade sell-off", "2011-08-09": "rebound after US downgrade",
    "2020-11-09": "Pfizer vaccine announcement", "2024-11-06": "US election result",
}
def event_note(date, vr):
    ds = date.strftime("%Y-%m-%d")
    if ds in MARKET_EVENTS: return MARKET_EVENTS[ds]
    if date.year == 2020 and date.month in (3, 4): return "COVID-19 crash / oil price war"
    if vr >= 3: return "company event (earnings/news), volume spike"
    return "check manually"

jumps = []
for t in TICKERS:
    d = px[t]
    r = d.close.pct_change()
    vr = d.volume / d.volume.shift(1).rolling(20).median()
    for date in r.index[r.abs() > 0.12]:
        jumps.append(dict(symbol=t, date=date.date(), ret=round(r[date], 3), vol_ratio=round(vr[date], 1),
                          note=event_note(date, vr[date])))
jumps = pd.DataFrame(jumps)
print(jumps.note.value_counts().to_string())
jumps.sort_values("date")

# %% [markdown]
# Every jump falls either on a known market-wide event day (Aug 2011 US downgrade, March 2020 COVID crash,
# Nov 2020 vaccine news, Nov 2024 election) or on a day with a large volume spike (earnings, e.g.
# NVDA 2016-11-11 +30 %, INTC 2024-08-02 −26 %). Prices are split-adjusted, so no split artefacts are visible.
# **No row was removed or changed.**

# %% [markdown]
# ### 1.2 Daily-return histograms and kurtosis

# %%
rets = pd.DataFrame({t: px[t].close.pct_change() for t in TICKERS}).dropna()
kurt = rets.apply(lambda s: kurtosis(s, fisher=True)).rename("excess_kurtosis")
fig, axes = plt.subplots(4, 5, figsize=(18, 12))
for ax, t in zip(axes.flat, TICKERS):
    ax.hist(rets[t].clip(-0.15, 0.15), bins=120, density=True, color="#4c72b0", alpha=0.8)
    s = rets[t].std(); xs = np.linspace(-0.15, 0.15, 300)
    ax.plot(xs, np.exp(-xs**2 / (2 * s**2)) / (s * np.sqrt(2 * np.pi)), "r--", lw=1)
    ax.set_title(f"{t} ({'A' if t in SET_A else 'B'})  kurt={kurt[t]:.1f}", fontsize=10)
    ax.set_yscale("log"); ax.set_ylim(1e-2, None)
fig.suptitle("Daily returns 2010–2024 (log density, clipped at ±15%); red = normal with same std")
fig.tight_layout(); savefig(fig, "eda_return_hist"); plt.show()
kurt.round(2).to_frame().T

# %% [markdown]
# All tickers have a clearly positive **excess kurtosis** (a normal distribution has 0). Extreme days such as
# ±10 % happen far more often than a normal distribution with the same volatility would predict (fat tails),
# so the standard deviation alone understates the risk of large moves.

# %% [markdown]
# ### 1.3 Market basket (Set B)
# Each Set B ticker's OHLC is divided by its own close on 2010-01-04 and multiplied by 100. For each day
# the basket OHLC is the mean of the 8 rebased series and the basket volume is the sum of the 8 volumes.

# %%
def make_basket(tickers):
    reb = [px[t][["open", "high", "low", "close"]] / px[t].close.iloc[0] * 100 for t in tickers]
    b = sum(reb) / len(reb)
    b["volume"] = sum(px[t].volume for t in tickers)
    return b

basket = make_basket(SET_B)
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(basket.close, lw=1, label="basket close (2010-01-04 = 100)")
for name, (s, e, c) in {"train": ("2010", "2017", "#4c72b0"), "val": ("2018", "2018", "#dd8452"),
                         "test": ("2019", "2020", "#55a868"), "recent": ("2023", "2024", "#c44e52")}.items():
    ax.axvspan(pd.Timestamp(f"{s}-01-01"), pd.Timestamp(f"{e}-12-31"), color=c, alpha=0.15, label=name)
ax.set_title("Market basket of the 8 Set B tickers and the time split"); ax.legend(ncol=5, fontsize=8)
savefig(fig, "basket_and_split"); plt.show()
basket.to_csv(OUT / "market_basket.csv")
basket.head()

# %% [markdown]
# ## 2. Time split
# train 2010–2017 · validation 2018 · test 2019–2020 · recent 2023–2024 (2021–2022 unused).
# A window of 30 trading days **and** the day after it must lie inside one period.
#
# **Why not a random split?** Windows overlap (a window ending on day t shares 29 days with the window ending
# on t+1) and all 12 tickers move with the same market on the same day. A random split would put almost
# identical charts and the same market days into both train and test, so the test score would measure
# memorisation of those days rather than prediction of a future the model has never seen.

# %%
WIN = 30
PERIODS = {"train": ("2010-01-01", "2017-12-31"), "val": ("2018-01-01", "2018-12-31"),
           "test": ("2019-01-01", "2020-12-31"), "recent": ("2023-01-01", "2024-12-31")}

def valid_ends(period):
    s, e = PERIODS[period]
    idx = np.where((DATES >= s) & (DATES <= e))[0]
    first, last = idx[0], idx[-1]
    return np.arange(first + WIN - 1, last)          # window [end-29, end] and end+1 inside period

for p in PERIODS:
    v = valid_ends(p)
    print(f"{p:6s}: {len(v)} possible window end dates ({DATES[v[0]].date()} -> {DATES[v[-1]].date()})")

# %% [markdown]
# ## 3. Pattern rules
#
# Per candle: body = |C−O|, range = H−L, upper wick = H−max(O,C), lower wick = min(O,C)−L.
# **Trend** before candle *i* (only from candles inside the same window): r = C[i−1]/C[i−6] − 1;
# down-trend if r < −1 %, up-trend if r > +1 % (needs i ≥ 6, otherwise no trend).
#
# **Days with almost no range:** if range < 0.1 % of the close the candle is treated as *flat* and is not
# part of any pattern (its shape ratios are meaningless). Our 20 tickers have no high = low day, so this
# rule almost never fires, but it protects against division by ~0.
#
# | Class | Candles | Rule |
# |---|---|---|
# | Doji | 1 | body ≤ 0.10·range |
# | Hammer | 1 | down-trend, body > 0.10·range, lower ≥ 2·body, upper ≤ 0.15·range |
# | Shooting Star | 1 | up-trend, body > 0.10·range, upper ≥ 2·body, lower ≤ 0.15·range |
# | Marubozu | 1 | body ≥ 0.90·range and range ≥ 0.5·median range of the window |
# | Bullish Engulfing | 2 | c1 bearish, c2 bullish, O2 ≤ C1, C2 ≥ O1, body2 > body1 |
# | Bearish Engulfing | 2 | c1 bullish, c2 bearish, O2 ≥ C1, C2 ≤ O1, body2 > body1 |
# | Morning Star | 3 | c1 bearish with body1 ≥ 0.6·range1; body2 ≤ 0.3·body1 and max(O2,C2) ≤ mid(c1 body); c3 bullish with C3 > mid(c1 body) |
# | Evening Star | 3 | c1 bullish with body1 ≥ 0.6·range1; body2 ≤ 0.3·body1 and min(O2,C2) ≥ mid(c1 body); c3 bearish with C3 < mid(c1 body) |
#
# Hammer and Shooting Star need the trend because the same shape without it is a different pattern
# (hanging man / inverted hammer). The 2- and 3-candle patterns already contain the reversal in their shape.
# A pattern gets a box only if all its candles are inside the window; boxes may overlap.
#
# **Box:** x from the left edge of the first candle to the right edge of the last (candle width 0.6),
# y from the lowest low to the highest high of the pattern's candles, plus 2 px padding, converted from data
# to pixel coordinates with `ax.transData`.

# %%
CLASSES = ["Doji", "Hammer", "Shooting Star", "Marubozu", "Bullish Engulfing",
           "Bearish Engulfing", "Morning Star", "Evening Star"]
RULE = dict(flat_tol=0.001, trend_lb=5, trend_th=0.01, doji_body=0.10, ham_wick=2.0, ham_other=0.15,
            maru_body=0.90, maru_med=0.5, star_long=0.6, star_small=0.3)

def detect_patterns(o, h, l, c, P=RULE):
    n = len(c)
    rng = h - l; body = np.abs(c - o)
    upper = h - np.maximum(o, c); lower = np.minimum(o, c) - l
    flat = rng < P["flat_tol"] * c
    bull, bear = c > o, c < o
    med = np.median(rng)
    out = []
    def trend(i):
        if i < P["trend_lb"] + 1: return 0
        r = c[i - 1] / c[i - 1 - P["trend_lb"]] - 1
        return -1 if r < -P["trend_th"] else (1 if r > P["trend_th"] else 0)
    for i in range(n):
        if flat[i]: continue
        tr = trend(i)
        if body[i] <= P["doji_body"] * rng[i]:
            out.append((0, i, i))
        if body[i] > P["doji_body"] * rng[i]:
            if tr == -1 and lower[i] >= P["ham_wick"] * body[i] and upper[i] <= P["ham_other"] * rng[i]:
                out.append((1, i, i))
            if tr == 1 and upper[i] >= P["ham_wick"] * body[i] and lower[i] <= P["ham_other"] * rng[i]:
                out.append((2, i, i))
        if body[i] >= P["maru_body"] * rng[i] and rng[i] >= P["maru_med"] * med:
            out.append((3, i, i))
        if i >= 1 and not flat[i - 1]:
            if bear[i-1] and bull[i] and o[i] <= c[i-1] and c[i] >= o[i-1] and body[i] > body[i-1]:
                out.append((4, i - 1, i))
            if bull[i-1] and bear[i] and o[i] >= c[i-1] and c[i] <= o[i-1] and body[i] > body[i-1]:
                out.append((5, i - 1, i))
        if i >= 2 and not flat[i - 2:i + 1].any():
            a, b = i - 2, i - 1
            mid = (o[a] + c[a]) / 2
            long_a = body[a] >= P["star_long"] * rng[a]
            small_b = body[b] <= P["star_small"] * body[a]
            if bear[a] and long_a and small_b and max(o[b], c[b]) <= mid and bull[i] and c[i] > mid:
                out.append((6, a, i))
            if bull[a] and long_a and small_b and min(o[b], c[b]) >= mid and bear[i] and c[i] < mid:
                out.append((7, a, i))
    return out

# quick unit checks on hand-made candles
_t = lambda *rows: [np.array(x, float) for x in zip(*rows)]
assert (0, 0, 0) in detect_patterns(*_t((10, 11, 9, 10.05)))
assert (4, 0, 1) in detect_patterns(*_t((11, 11.2, 9.8, 10), (9.9, 11.5, 9.7, 11.3)))
assert any(p[0] == 6 for p in detect_patterns(*_t((12, 12.1, 9.9, 10), (10.5, 10.7, 10.3, 10.6), (10.6, 11.8, 10.5, 11.6))))
print("pattern rule unit checks passed")

# %% [markdown]
# ## 4. Chart drawing
# 640×640 px (6.4 in × 100 dpi, saved without `bbox_inches` so the `ax.transData` pixel mapping is exact).
# Random style per image: theme ∈ {light, dark, blue-white}, grid on/off, volume panel on/off,
# 10-day moving average on/off (each 50 %). The MA is computed **inside the window only** (starts at day 10).
# A fourth theme, *sepia*, is never used in training; it is only used for the robustness check.

# %%
IMG = 640
THEMES = {
    "light":     dict(bg="#ffffff", fg="#333333", grid="#e3e3e3", up="#26a69a", down="#ef5350",
                      up_edge="#26a69a", down_edge="#ef5350", ma="#2962ff"),
    "dark":      dict(bg="#131722", fg="#d1d4dc", grid="#2a2e39", up="#26a69a", down="#ef5350",
                      up_edge="#26a69a", down_edge="#ef5350", ma="#f5c518"),
    "bluewhite": dict(bg="#e8f0fa", fg="#1a3d6d", grid="#c5d6ec", up="#ffffff", down="#1f4e9c",
                      up_edge="#1f4e9c", down_edge="#1f4e9c", ma="#e07b00"),
    "sepia":     dict(bg="#f3e9d2", fg="#5b4636", grid="#dccfb4", up="#6b8e23", down="#8b4513",
                      up_edge="#556b2f", down_edge="#5c2e0e", ma="#4b0082"),   # unseen theme
}
TRAIN_THEMES = ["light", "dark", "bluewhite"]
BOX_PAD = 2

def render(win, style, img_path=None, lbl_path=None, with_boxes=True):
    """win: array (30, 5) = open, high, low, close, volume. Returns (png_bytes or None, boxes in pixels)."""
    o, h, l, c, v = (win[:, k] for k in range(5))
    n = len(c); x = np.arange(n); th = THEMES[style["theme"]]
    fig = Figure(figsize=(IMG / 100, IMG / 100), dpi=100, facecolor=th["bg"]); FigureCanvasAgg(fig)
    if style["volume"]:
        ax = fig.add_axes([0.10, 0.30, 0.86, 0.65]); axv = fig.add_axes([0.10, 0.06, 0.86, 0.20], sharex=ax)
    else:
        ax = fig.add_axes([0.10, 0.06, 0.86, 0.89]); axv = None
    up = c >= o
    fill = np.where(up, th["up"], th["down"]); edge = np.where(up, th["up_edge"], th["down_edge"])
    ax.vlines(x, l, h, colors=edge, linewidth=1.0, zorder=2)
    ax.bar(x, np.maximum(np.abs(c - o), 1e-12), bottom=np.minimum(o, c), width=0.6,
           color=fill, edgecolor=edge, linewidth=0.8, zorder=3)
    lo, hi = l.min(), h.max()
    tiny = np.abs(c - o) < 0.004 * (hi - lo)                      # make doji bodies visible
    ax.hlines(c[tiny], x[tiny] - 0.3, x[tiny] + 0.3, colors=edge[tiny], linewidth=1.2, zorder=4)
    if style["ma"]:
        ma = pd.Series(c).rolling(10).mean().values
        ax.plot(x, ma, color=th["ma"], lw=1.3, zorder=5)
        lo, hi = min(lo, np.nanmin(ma)), max(hi, np.nanmax(ma))
    pad = 0.05 * (hi - lo)
    ax.set_xlim(-0.8, n - 0.2); ax.set_ylim(lo - pad, hi + pad)
    for a in [ax] + ([axv] if axv is not None else []):
        a.set_facecolor(th["bg"])
        a.tick_params(colors=th["fg"], labelsize=7)
        for s in a.spines.values(): s.set_color(th["grid"])
        if style["grid"]: a.grid(True, color=th["grid"], linewidth=0.6)
        else: a.grid(False)
        a.set_axisbelow(True)
    if axv is not None:
        axv.bar(x, v, width=0.6, color=np.where(up, th["up_edge"], th["down_edge"]), alpha=0.6)
        axv.set_ylim(0, v.max() * 1.1); axv.set_yticklabels([])
        ax.tick_params(labelbottom=False)
    boxes = []
    if with_boxes:
        for cls, a_, b_ in detect_patterns(o, h, l, c):
            (x0, y0), (x1, y1) = ax.transData.transform([(a_ - 0.3, l[a_:b_ + 1].min()),
                                                         (b_ + 0.3, h[a_:b_ + 1].max())])
            L, R = max(0, x0 - BOX_PAD), min(IMG, x1 + BOX_PAD)
            T, B = max(0, IMG - y1 - BOX_PAD), min(IMG, IMG - y0 + BOX_PAD)
            boxes.append((cls, L, T, R, B))
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100, facecolor=th["bg"]); png = buf.getvalue()
    if img_path is not None:
        Path(img_path).write_bytes(png)
    if lbl_path is not None:
        with open(lbl_path, "w") as f:
            for cls, L, T, R, B in boxes:
                f.write(f"{cls} {(L + R) / 2 / IMG:.6f} {(T + B) / 2 / IMG:.6f} {(R - L) / IMG:.6f} {(B - T) / IMG:.6f}\n")
        return None, boxes
    return png, boxes

def draw_boxes(img, boxes, color=(255, 0, 255), names=True, width=2):
    img = img.copy(); d = ImageDraw.Draw(img)
    for b in boxes:
        cls, L, T, R, B = b[:5]
        d.rectangle([L, T, R, B], outline=color, width=width)
        if names:
            txt = CLASSES[cls] + (f" {b[5]:.2f}" if len(b) > 5 else "")
            d.text((L + 2, max(0, T - 11)), txt, fill=color)
    return img

# Same window in all 24 style combinations (layout check: boxes must wrap the right candles)
_end = valid_ends("train")[400]; _w = px["AAPL"].iloc[_end - WIN + 1:_end + 1].values
fig, axes = plt.subplots(4, 6, figsize=(24, 16))
combos = [dict(theme=t, grid=g, volume=v, ma=m) for t in TRAIN_THEMES + ["sepia"] for g in (0, 1)
          for v in (0, 1) for m in (0, 1)][:24]
for ax, st in zip(axes.flat, combos):
    png, bx = render(_w, st)
    ax.imshow(draw_boxes(Image.open(io.BytesIO(png)).convert("RGB"), bx, names=False)); ax.axis("off")
    ax.set_title(f"{st['theme']} g{st['grid']} v{st['volume']} ma{st['ma']}", fontsize=9)
fig.suptitle("Style variants of one AAPL window with automatic pattern boxes")
fig.tight_layout(); savefig(fig, "style_variants"); plt.show()

# %% [markdown]
# ## 5. Build the image datasets
# * **train**: 300 random window end dates per Set A ticker → 3,600 images.
# * **val / test / recent**: one window ending every 4 trading days, same end dates for all 12 tickers.

# %%
N_TRAIN_PER_TICKER = 10 if SMOKE else 300
EVAL_STRIDE = 40 if SMOKE else 4
rng = np.random.default_rng(SEED)

def random_style(theme=None):
    return dict(theme=theme or str(rng.choice(TRAIN_THEMES)), grid=int(rng.random() < 0.5),
                volume=int(rng.random() < 0.5), ma=int(rng.random() < 0.5))

def window_rows(t, e):
    d = px[t]; c = d.close.values
    r = c[e - 4:e + 1] / c[e - 5:e] - 1                            # last 5 daily returns, oldest first
    return dict(ticker=t, end_pos=int(e), end_date=DATES[e].date().isoformat(),
                next_day_up=int(c[e + 1] > c[e]), **{f"ret{k + 1}": r[k] for k in range(5)})

jobs = []
for split in PERIODS:
    ends_all = valid_ends(split)
    for t in SET_A:
        ends = np.sort(rng.choice(ends_all, N_TRAIN_PER_TICKER, replace=False)) if split == "train" \
            else ends_all[::EVAL_STRIDE]
        for e in ends:
            row = window_rows(t, e); row.update(split=split, **random_style())
            row["file"] = f"{t}_{row['end_date']}.png"
            jobs.append(row)
meta = pd.DataFrame(jobs)

def _render_job(win, style, ip, lp):
    return render(win, style, ip, lp)[1]

def build_split(df, root, theme_override=None):
    (root / "images").mkdir(parents=True, exist_ok=True); (root / "labels").mkdir(parents=True, exist_ok=True)
    tasks = []
    for r in df.itertuples():
        st = dict(theme=theme_override or r.theme, grid=r.grid, volume=r.volume, ma=r.ma)
        win = px[r.ticker].iloc[r.end_pos - WIN + 1:r.end_pos + 1][["open", "high", "low", "close", "volume"]].values
        tasks.append(delayed(_render_job)(win, st, root / "images" / r.file, root / "labels" / r.file.replace(".png", ".txt")))
    return Parallel(n_jobs=N_JOBS, batch_size=32)(tasks)

t0 = time.time()
all_boxes = {}
for split in PERIODS:
    df = meta[meta.split == split]
    if (YOLO_DIR / split / "images").exists() and len(list((YOLO_DIR / split / "images").glob("*.png"))) == len(df):
        bx = [[tuple([int(l.split()[0])]) for l in open(YOLO_DIR / split / "labels" / f.replace(".png", ".txt"))]
              for f in df.file]
    else:
        bx = build_split(df, YOLO_DIR / split)
    all_boxes[split] = bx
    meta.loc[df.index, "n_boxes"] = [len(b) for b in bx]
meta["img_path"] = [str(YOLO_DIR / s / "images" / f) for s, f in zip(meta.split, meta.file)]
meta["n_boxes"] = meta.n_boxes.astype(int)
meta.to_csv(OUT / "chart_meta.csv", index=False)
print(f"rendered in {time.time() - t0:.0f}s")
summary = meta.groupby("split").agg(images=("file", "size"), dates=("end_date", "nunique"),
                                    boxes=("n_boxes", "sum"), up_share=("next_day_up", "mean"))
summary.loc[list(PERIODS)]

# %%
# Checks: period boundaries, shared eval dates, minimum sizes, Set B never used
for split, (s, e) in PERIODS.items():
    m = meta[meta.split == split]
    starts = DATES[m.end_pos - WIN + 1]; nexts = DATES[m.end_pos + 1]
    assert (starts >= s).all() and (nexts <= e).all(), split
    if split != "train":
        assert m.groupby("end_date").ticker.nunique().eq(len(SET_A)).all()
assert set(meta.ticker) <= set(SET_A)
if not SMOKE:
    assert (meta.split == "train").sum() >= 3000
    for s in ["val", "test", "recent"]:
        assert (meta.split == s).sum() >= 500 and meta[meta.split == s].end_date.nunique() >= 45
print("dataset checks passed")

# %% [markdown]
# ### 5.1 Pattern frequency in the training images

# %%
def label_counts(split):
    cnt = np.zeros(len(CLASSES), int)
    for f in (YOLO_DIR / split / "labels").glob("*.txt"):
        for line in open(f):
            cnt[int(line.split()[0])] += 1
    return pd.Series(cnt, index=CLASSES)

box_counts = pd.DataFrame({s: label_counts(s) for s in PERIODS})
fig, ax = plt.subplots(figsize=(10, 4))
box_counts["train"].plot.bar(ax=ax, color="#4c72b0")
for i, v in enumerate(box_counts["train"]): ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
ax.set_title("Pattern boxes in the training images"); ax.set_ylabel("boxes"); plt.xticks(rotation=30)
savefig(fig, "pattern_frequency"); plt.show()
box_counts

# %% [markdown]
# The classes are strongly imbalanced. Single-candle shapes with one loose condition (Doji, Marubozu) occur
# every few days, engulfing patterns need two candles with a specific relation, Hammer/Shooting Star also need
# a prior trend, and Morning/Evening Star need three candles in a strict order — so they are the rarest.
# This is the natural frequency of these shapes in daily stock data and is not corrected
# (detection metrics are reported per class instead).

# %% [markdown]
# ### 5.2 Sample charts with pattern boxes

# %%
def load_label_boxes(lbl_path):
    out = []
    for line in open(lbl_path):
        k, cx, cy, w, h = line.split(); cx, cy, w, h = (float(v) * IMG for v in (cx, cy, w, h))
        out.append((int(k), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out

def lbl_of(img_path):
    return str(img_path).replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"

tr = meta[meta.split == "train"].reset_index(drop=True)
picked = []
for k in range(len(CLASSES)):           # one image per class, rarest first
    for i in rng.permutation(len(tr)):
        if i not in picked and any(b[0] == k for b in load_label_boxes(lbl_of(tr.img_path[i]))):
            picked.append(i); break
picked += [i for i in rng.permutation(len(tr)) if i not in picked][:12 - len(picked)]
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
for ax, i in zip(axes.flat, picked):
    img = Image.open(tr.img_path[i]).convert("RGB")
    ax.imshow(draw_boxes(img, load_label_boxes(lbl_of(tr.img_path[i])))); ax.axis("off")
    ax.set_title(f"{tr.ticker[i]} → {tr.end_date[i]} ({tr.theme[i]})", fontsize=10)
fig.suptitle("Training charts with automatically computed pattern boxes")
fig.tight_layout(); savefig(fig, "eda_charts_with_boxes"); plt.show()

# %% [markdown]
# ### 5.3 Share of next_day_up = 1 by ticker and by year (all trading days, Set A)

# %%
updays = pd.DataFrame({t: (px[t].close.shift(-1) > px[t].close).astype(int) for t in SET_A}).iloc[:-1]
by_year = updays.groupby(updays.index.year).mean()
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
updays.mean().plot.bar(ax=axes[0], color="#4c72b0"); axes[0].axhline(0.5, color="k", ls="--", lw=1)
axes[0].set_ylim(0.4, 0.6); axes[0].set_title("Share of up days by ticker, 2010–2024")
im = axes[1].imshow(by_year.T.values, cmap="RdYlGn", vmin=0.4, vmax=0.6, aspect="auto")
axes[1].set_xticks(range(len(by_year))); axes[1].set_xticklabels(by_year.index, rotation=45)
axes[1].set_yticks(range(len(SET_A))); axes[1].set_yticklabels(SET_A); fig.colorbar(im, ax=axes[1])
axes[1].set_title("Share of up days by ticker and year")
fig.tight_layout(); savefig(fig, "eda_up_share"); plt.show()
print("Mean share of up days by year (Set A):"); print(by_year.mean(axis=1).round(3).to_string())

# %% [markdown]
# ### 5.4 Survivorship bias
# The price file contains only companies that are in the S&P 500 **today**. Companies that went bankrupt,
# were taken over or were dropped from the index after a bad run are missing, so every stock we can pick
# "survived" 2010–2024 — and stocks survive mostly because they did well. Any back-test on this universe
# therefore sees more winners than an investor in 2010 would have faced: average returns, the share of up days
# and trend-following signals all look better than they really were, and a model may learn "prices tend to go
# up" from a sample that was selected for exactly that.

# %% [markdown]
# ## 6. YOLOv8 pattern detection
# YOLOv8n built from `yolov8n.yaml` (random init — **no pretrained weights**), `amp=False` so the AMP check
# does not download a checkpoint. Ultralytics' built-in Albumentations transforms (Blur, MedianBlur, ToGray,
# CLAHE, p = 0.01 each) are **switched off for all three runs** by patching the class below.
#
# Training settings, identical for Runs A, B and C:
#
# | setting | value |
# |---|---|
# | model | yolov8n.yaml (3.0 M params), from scratch |
# | epochs | 60 (fixed, no early stopping), close_mosaic = 10 |
# | image size | 640 |
# | batch | 32 |
# | optimizer | SGD, lr0 = 0.01, lrf = 0.01, momentum = 0.937, weight decay = 5e-4, 3 warm-up epochs |
# | seed | 42, deterministic = True |
# | AMP | off |

# %%
import torch
import yaml
from ultralytics import settings as ul_settings
# Kaggle ships ray / wandb / mlflow etc.; their Ultralytics callbacks can crash or ask for a login -> disable them all
ul_settings.update({k: False for k in ["raytune", "wandb", "mlflow", "comet", "clearml", "dvc", "neptune", "hub", "tensorboard"]
                    if k in ul_settings})
for _m in [m for m in sys.modules if m.startswith("ultralytics.utils.callbacks.")]:
    del sys.modules[_m]                      # drop callback modules imported before the settings change
from ultralytics import YOLO
import ultralytics.data.augment as UA

if not getattr(UA.Albumentations, "_albu_disabled", False):     # idempotent: safe to re-run this cell
    def _albu_off(self, *a, _orig=UA.Albumentations.__init__, **k):
        _orig(self, *a, **k)
        self.transform = None                # -> Albumentations.__call__ returns labels unchanged
    UA.Albumentations.__init__ = _albu_off
    UA.Albumentations._albu_disabled = True

DEVICE = 0 if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print("device:", GPU_NAME)

NAMES = {i: n for i, n in enumerate(CLASSES)}
def write_data_yaml(name, train, val, test=None):
    d = dict(path=str(YOLO_DIR.resolve()), train=str(Path(train).resolve()), val=str(Path(val).resolve()), names=NAMES)
    if test: d["test"] = str(Path(test).resolve())
    p = YOLO_DIR / f"{name}.yaml"; p.write_text(yaml.safe_dump(d, sort_keys=False)); return p

DATA_STD = write_data_yaml("data", YOLO_DIR / "train/images", YOLO_DIR / "val/images", YOLO_DIR / "test/images")

EPOCHS = 1 if SMOKE else 60
COMMON = dict(epochs=EPOCHS, imgsz=IMG, batch=8 if SMOKE else 32, optimizer="SGD", lr0=0.01, lrf=0.01,
              momentum=0.937, weight_decay=5e-4, warmup_epochs=3, patience=EPOCHS, close_mosaic=10,
              seed=SEED, deterministic=True, amp=False, pretrained=False, cache="ram", workers=4, device=DEVICE,
              project=str((OUT / "yolo_runs").resolve()), exist_ok=True, plots=True, verbose=False)
NO_AUG = dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, degrees=0.0, translate=0.0, scale=0.0, shear=0.0,
              perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=0.0, mixup=0.0, copy_paste=0.0, erasing=0.0)
AUG = {
    "A": dict(NO_AUG),
    "B": {**NO_AUG, "fliplr": 0.5, "flipud": 0.2, "mosaic": 1.0, "degrees": 10.0, "shear": 5.0,
          "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4},
    "C": {**NO_AUG, "hsv_v": 0.3, "scale": 0.1, "translate": 0.05},   # + offline JPEG / noise copies below
}
pd.DataFrame(AUG).T

# %% [markdown]
# **Run C data.** Ultralytics has no JPEG or noise augmentation, so Run C trains on a copy of the training
# set in which each image is, with p = 0.5, re-compressed as JPEG (quality 30–90) and, with p = 0.5,
# given Gaussian pixel noise (σ = 3–10). The number of images and the labels are unchanged (both
# transforms keep the geometry). Run C also uses small brightness (hsv_v), scale (±10 %) and shift (±5 %).

# %%
import cv2
def build_train_c():
    src, dst = YOLO_DIR / "train", YOLO_DIR / "train_c"
    if (dst / "images").exists() and len(list((dst / "images").glob("*.png"))) == len(list((src / "images").glob("*.png"))):
        return dst
    (dst / "images").mkdir(parents=True, exist_ok=True); shutil.copytree(src / "labels", dst / "labels", dirs_exist_ok=True)
    r = np.random.default_rng(SEED + 1)
    for p in sorted((src / "images").glob("*.png")):
        im = cv2.imread(str(p))
        if r.random() < 0.5:
            ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(30, 91))])
            im = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if r.random() < 0.5:
            im = np.clip(im.astype(np.float32) + r.normal(0, r.uniform(3, 10), im.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(dst / "images" / p.name), im)
    return dst

DATA_C = write_data_yaml("data_c", build_train_c() / "images", YOLO_DIR / "val/images", YOLO_DIR / "test/images")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
_f = sorted((YOLO_DIR / "train/images").glob("*.png"))[3].name
for ax, (nm, p) in zip(axes, [("original", YOLO_DIR / "train/images" / _f), ("Run C copy", YOLO_DIR / "train_c/images" / _f)]):
    ax.imshow(Image.open(p).crop((150, 150, 450, 450))); ax.set_title(nm); ax.axis("off")
axes[2].axis("off"); savefig(fig, "run_c_example"); plt.show()

# %%
RUN_DIR = {k: OUT / "yolo_runs" / f"run_{k}" for k in AUG}
train_info = {}
for k in AUG:
    best = RUN_DIR[k] / "weights" / "best.pt"; info_f = RUN_DIR[k] / "train_info.json"
    if best.exists() and info_f.exists() and not RETRAIN:
        train_info[k] = json.loads(info_f.read_text()); print(f"Run {k}: found weights, skipping training"); continue
    model = YOLO("yolov8n.yaml")                                   # from scratch
    t0 = time.time()
    model.train(data=str(DATA_C if k == "C" else DATA_STD), name=f"run_{k}", **COMMON, **AUG[k])
    train_info[k] = dict(train_min=(time.time() - t0) / 60, gpu=GPU_NAME, epochs=EPOCHS)
    info_f.write_text(json.dumps(train_info[k]))
    print(f"Run {k}: {train_info[k]['train_min']:.1f} min on {GPU_NAME}")
pd.DataFrame(train_info).T

# %% [markdown]
# ### 6.1 Loss curves

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 8))
for k in AUG:
    rc = pd.read_csv(RUN_DIR[k] / "results.csv"); rc.columns = rc.columns.str.strip()
    for j, part in enumerate(["box_loss", "cls_loss", "dfl_loss"]):
        axes[0, j].plot(rc.epoch, rc[f"train/{part}"], label=f"Run {k}")
        axes[1, j].plot(rc.epoch, rc[f"val/{part}"], label=f"Run {k}")
        axes[0, j].set_title(f"train {part}"); axes[1, j].set_title(f"val {part}")
for a in axes.flat: a.legend(); a.set_xlabel("epoch")
fig.tight_layout(); savefig(fig, "yolo_loss_curves"); plt.show()

# %% [markdown]
# ### 6.2 Comparison table (test split) and choice of the best run (validation mAP@50-95)

# %%
def yolo_eval(weights, data_yaml, split, name):
    m = YOLO(str(weights))
    r = m.val(data=str(data_yaml), split=split, imgsz=IMG, batch=16, device=DEVICE, plots=True,
              project=str((OUT / "yolo_eval").resolve()), name=name, exist_ok=True, verbose=False)
    return r

rows, val_map = [], {}
for k in AUG:
    w = RUN_DIR[k] / "weights" / "best.pt"
    rv = yolo_eval(w, DATA_STD, "val", f"run_{k}_val"); val_map[k] = rv.box.map
    rt = yolo_eval(w, DATA_STD, "test", f"run_{k}_test")
    rows.append(dict(run=k, eval_set="test", cls="all", P=rt.box.mp, R=rt.box.mr, mAP50=rt.box.map50,
                     mAP50_95=rt.box.map, val_mAP50_95=rv.box.map, inf_ms=rt.speed["inference"],
                     train_min=train_info[k]["train_min"], gpu=train_info[k]["gpu"]))
det_table = pd.DataFrame(rows).set_index("run")
BEST = max(val_map, key=val_map.get)
BEST_W = RUN_DIR[BEST] / "weights" / "best.pt"
shutil.copy(BEST_W, OUT / "best_yolo.pt")
print("best run by validation mAP@50-95:", BEST)
det_table.round(4)

# %% [markdown]
# ### 6.3 Best run: per-class metrics, confusion matrix, detections

# %%
best_test = yolo_eval(BEST_W, DATA_STD, "test", f"best_{BEST}_test")
test_counts = label_counts("test")
pc = pd.DataFrame({"test_boxes": test_counts})
pc[["P", "R", "mAP50", "mAP50_95"]] = np.nan
for i, ci in enumerate(best_test.box.ap_class_index):
    pc.loc[CLASSES[ci], ["P", "R", "mAP50", "mAP50_95"]] = [best_test.box.p[i], best_test.box.r[i],
                                                           best_test.box.ap50[i], best_test.box.ap[i]]
for c_, r_ in pc.iterrows():
    rows.append(dict(run=BEST, eval_set="test", cls=c_, P=r_.get("P"), R=r_.get("R"), mAP50=r_.get("mAP50"),
                     mAP50_95=r_.get("mAP50_95"), n_boxes=r_.test_boxes))
pc.round(3)

# %%
cm_png = Path(best_test.save_dir) / "confusion_matrix.png"
fig, ax = plt.subplots(figsize=(10, 9)); ax.imshow(Image.open(cm_png)); ax.axis("off")
ax.set_title(f"Confusion matrix, Run {BEST}, test"); savefig(fig, "yolo_confusion_matrix"); plt.show()

# %%
best_model = YOLO(str(BEST_W))
te = meta[meta.split == "test"].reset_index(drop=True)
sample_idx = rng.choice(len(te), 10, replace=False)
preds = best_model.predict([te.img_path[i] for i in sample_idx], imgsz=IMG, conf=0.25, device=DEVICE, verbose=False)
fig, axes = plt.subplots(2, 5, figsize=(30, 12))
for ax, i, p in zip(axes.flat, sample_idx, preds):
    ax.imshow(p.plot(line_width=1, font_size=8)[:, :, ::-1]); ax.axis("off")
    ax.set_title(f"{te.ticker[i]} {te.end_date[i]} ({te.theme[i]})")
fig.suptitle(f"Run {BEST} detections on test charts (conf ≥ 0.25)"); fig.tight_layout()
savefig(fig, "yolo_test_detections"); plt.show()

# %% [markdown]
# ### 6.4 mAP@50 per theme, on the recent set, robustness check

# %%
LIST_DIR = YOLO_DIR / "lists"; LIST_DIR.mkdir(exist_ok=True)
def list_yaml(name, paths):
    f = LIST_DIR / f"{name}.txt"; f.write_text("\n".join(str(Path(p).resolve()) for p in paths))
    return write_data_yaml(name, YOLO_DIR / "train/images", f)

sub = {}
for th in TRAIN_THEMES:
    sub[f"test_{th}"] = list_yaml(f"test_{th}", te.img_path[te.theme == th])
sub["recent"] = write_data_yaml("recent", YOLO_DIR / "train/images", YOLO_DIR / "recent/images")

# Robustness (a): resize to 480x480 and save as JPEG quality 25 (labels are normalized, so unchanged)
def build_jpeg480():
    dst = YOLO_DIR / "test_jpeg480"; (dst / "images").mkdir(parents=True, exist_ok=True)
    shutil.copytree(YOLO_DIR / "test/labels", dst / "labels", dirs_exist_ok=True)
    for p in te.img_path:
        im = cv2.resize(cv2.imread(p), (480, 480), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst / "images" / (Path(p).stem + ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 25])
    return dst
sub["test_jpeg480_q25"] = write_data_yaml("test_jpeg480", YOLO_DIR / "train/images", build_jpeg480() / "images")
# Robustness (b): same test windows redrawn in the unseen sepia theme
build_split(te, YOLO_DIR / "test_sepia", theme_override="sepia")
sub["test_sepia_theme"] = write_data_yaml("test_sepia", YOLO_DIR / "train/images", YOLO_DIR / "test_sepia/images")

sub_rows = {"test (all)": best_test.box.map50}
for name, y in sub.items():
    r = yolo_eval(BEST_W, y, "val", f"best_{name}")
    sub_rows[name] = r.box.map50
    rows.append(dict(run=BEST, eval_set=name, cls="all", P=r.box.mp, R=r.box.mr, mAP50=r.box.map50,
                     mAP50_95=r.box.map, inf_ms=r.speed["inference"]))
sub_df = pd.Series(sub_rows, name="mAP50").to_frame()
sub_df["drop_vs_test"] = sub_df.mAP50 - best_test.box.map50
print("inference time per image (ms):", {k: round(v, 2) for k, v in best_test.speed.items()})
sub_df.round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
_s = te.img_path[sample_idx[0]]
for ax, (nm, p) in zip(axes, [("original", _s), ("480px JPEG q25", str(YOLO_DIR / "test_jpeg480/images" / (Path(_s).stem + ".jpg"))),
                              ("unseen sepia theme", str(YOLO_DIR / "test_sepia/images" / Path(_s).name))]):
    ax.imshow(Image.open(p)); ax.set_title(nm); ax.axis("off")
savefig(fig, "robustness_examples"); plt.show()

det_results = pd.concat([det_table.reset_index(), pd.DataFrame(rows[len(AUG):])], ignore_index=True)
det_results.to_csv(OUT / "detection_results.csv", index=False)
print("saved detection_results.csv")

# %% [markdown]
# ### 6.5 Failure cases
# Predictions (conf ≥ 0.25) are matched to ground-truth boxes of the same class at IoU ≥ 0.5.
# The test images with the most errors are shown: **green = ground truth, red = prediction**.

# %%
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)

def match_errors(gt, pr, thr=0.5):
    used, fp = set(), []
    for p in sorted(pr, key=lambda z: -z[5]):
        best_j, best_i = None, thr
        for j, g in enumerate(gt):
            if j not in used and g[0] == p[0] and iou(g[1:5], p[1:5]) >= best_i:
                best_j, best_i = j, iou(g[1:5], p[1:5])
        if best_j is None: fp.append(p)
        else: used.add(best_j)
    fn = [g for j, g in enumerate(gt) if j not in used]
    return fp, fn

err = []
for chunk in range(0, len(te), 64):
    res = best_model.predict(list(te.img_path[chunk:chunk + 64]), imgsz=IMG, conf=0.25, device=DEVICE, verbose=False)
    for i, r in zip(range(chunk, chunk + 64), res):
        pr = [(int(c), *xy, float(s)) for c, xy, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        gt = load_label_boxes(lbl_of(te.img_path[i]))
        fp, fn = match_errors(gt, pr)
        err.append(dict(i=i, n_fp=len(fp), n_fn=len(fn), fp=fp, fn=fn, pr=pr, gt=gt))
err = pd.DataFrame(err); err["n_err"] = err.n_fp + err.n_fn
fail = err.sort_values("n_err", ascending=False).head(6)
fig, axes = plt.subplots(2, 3, figsize=(24, 16))
for ax, r in zip(axes.flat, fail.itertuples()):
    img = Image.open(te.img_path[r.i]).convert("RGB")
    img = draw_boxes(img, r.gt, color=(0, 170, 0)); img = draw_boxes(img, r.pr, color=(230, 0, 0))
    ax.imshow(img); ax.axis("off")
    fpn = ", ".join(sorted({CLASSES[p[0]] for p in r.fp})) or "-"; fnn = ", ".join(sorted({CLASSES[g[0]] for g in r.fn})) or "-"
    ax.set_title(f"{te.ticker[r.i]} {te.end_date[r.i]} ({te.theme[r.i]})\nFP: {fpn}\nFN: {fnn}", fontsize=10)
fig.tight_layout(); savefig(fig, "yolo_failure_cases"); plt.show()
fn_by_class = pd.Series([CLASSES[g[0]] for f in err.fn for g in f]).value_counts().rename("false_negatives")
fp_by_class = pd.Series([CLASSES[p[0]] for f in err.fp for p in f]).value_counts().rename("false_positives")
pd.concat([fn_by_class, fp_by_class], axis=1).fillna(0).astype(int)

# %% [markdown]
# ## 7. Next-day trend CNN
# **Model:** ResNet18 with ImageNet weights; the final layer is replaced by
# `Linear(512→128) → ReLU → Dropout(0.3) → Linear(128→1)`. The **128-d ReLU output is the embedding**.
# Input: chart resized to 224×224, ImageNet normalisation. Loss: BCE with logits.
# AdamW (backbone lr 1e-4, head lr 1e-3, weight decay 1e-4), batch 64, at most 15 epochs,
# early stopping on validation loss (patience 3). Trained on Set A 2010–2017, validated on 2018 only.

# %%
import torch.nn as nn
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, log_loss

TDEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=TDEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=TDEV).view(1, 3, 1, 1)

def load_img224(src):
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src).convert("RGB")
    return np.asarray(im.resize((224, 224), Image.BILINEAR))

def load_tensor(paths):
    arr = Parallel(n_jobs=N_JOBS, batch_size=64)(delayed(load_img224)(p) for p in paths)
    return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous()     # uint8 N,3,224,224

class TrendNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.resnet18(weights=w); self.backbone.fc = nn.Identity()
        self.embed = nn.Sequential(nn.Linear(512, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))
    def forward(self, x):
        e = self.embed(self.backbone(x)); return self.head(e).squeeze(1), e

def prep(xb): return (xb.to(TDEV, non_blocking=True).float() / 255 - MEAN) / STD

@torch.no_grad()
def predict(model, X, bs=128):
    model.eval(); P, E = [], []
    for i in range(0, len(X), bs):
        logit, e = model(prep(X[i:i + bs])); P.append(torch.sigmoid(logit).cpu()); E.append(e.cpu())
    return torch.cat(P).numpy(), torch.cat(E).numpy()

splits = {s: meta[meta.split == s].reset_index(drop=True) for s in PERIODS}
X = {s: load_tensor(splits[s].img_path) for s in PERIODS}
Y = {s: torch.tensor(splits[s].next_day_up.values, dtype=torch.float32) for s in PERIODS}
print({s: tuple(X[s].shape) for s in X})

# %%
CNN_PATH = OUT / "trend_cnn.pt"
CNN_EPOCHS = 1 if SMOKE else 15
torch.manual_seed(SEED)
cnn = TrendNet().to(TDEV)
if CNN_PATH.exists() and (OUT / "cnn_history.csv").exists() and not RETRAIN:
    cnn.load_state_dict(torch.load(CNN_PATH, map_location=TDEV)); hist = pd.read_csv(OUT / "cnn_history.csv")
    cnn_train_min = float(json.loads((OUT / "cnn_info.json").read_text())["train_min"]); print("loaded CNN checkpoint")
else:
    opt = torch.optim.AdamW([{"params": cnn.backbone.parameters(), "lr": 1e-4},
                             {"params": list(cnn.embed.parameters()) + list(cnn.head.parameters()), "lr": 1e-3}],
                            weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(); best_loss, bad, hist, best_state = 1e9, 0, [], None
    t0 = time.time(); g = torch.Generator().manual_seed(SEED)
    for ep in range(CNN_EPOCHS):
        cnn.train(); perm = torch.randperm(len(X["train"]), generator=g); tl = 0
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]; logit, _ = cnn(prep(X["train"][idx]))
            loss = lossf(logit, Y["train"][idx].to(TDEV)); opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(idx)
        pv, _ = predict(cnn, X["val"]); vl = log_loss(Y["val"].numpy(), np.clip(pv, 1e-6, 1 - 1e-6))
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(perm), val_loss=vl,
                         val_acc=accuracy_score(Y["val"], pv > 0.5), val_auc=roc_auc_score(Y["val"], pv)))
        print(hist[-1])
        if vl < best_loss - 1e-4:
            best_loss, bad, best_state = vl, 0, {k: v.detach().cpu().clone() for k, v in cnn.state_dict().items()}
        else:
            bad += 1
            if bad >= 3: print("early stop"); break
    cnn_train_min = (time.time() - t0) / 60
    cnn.load_state_dict(best_state); torch.save(cnn.state_dict(), CNN_PATH)
    hist = pd.DataFrame(hist); hist.to_csv(OUT / "cnn_history.csv", index=False)
    (OUT / "cnn_info.json").write_text(json.dumps(dict(train_min=cnn_train_min, gpu=GPU_NAME)))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hist.epoch, hist.train_loss, label="train"); axes[0].plot(hist.epoch, hist.val_loss, label="val")
axes[0].set_title("CNN BCE loss"); axes[0].legend()
axes[1].plot(hist.epoch, hist.val_acc, label="val acc"); axes[1].plot(hist.epoch, hist.val_auc, label="val AUC")
axes[1].axhline(0.5, color="k", ls="--", lw=1); axes[1].legend(); axes[1].set_title("CNN validation")
savefig(fig, "cnn_curves"); plt.show()
print(f"CNN training time: {cnn_train_min:.1f} min | model file: {CNN_PATH.stat().st_size / 2**20:.1f} MB")

# %% [markdown]
# ### 7.1 Baselines
# * **Majority class:** the more common direction among all Set A trading days in 2010–2017.
# * **Logistic regression** on the last 5 daily returns of the same ticker (standardised); C chosen on 2018.

# %%
train_days = updays.loc["2010":"2017"]
MAJ = int(train_days.values.mean() > 0.5)
print(f"share of up days, Set A 2010-2017: {train_days.values.mean():.3f} -> majority class = {MAJ}")

RET = [f"ret{k}" for k in range(1, 6)]
best_c, best_ll = None, 1e9
for C in [0.001, 0.01, 0.1, 1, 10]:
    lr_ = make_pipeline(StandardScaler(), LogisticRegression(C=C)).fit(splits["train"][RET], splits["train"].next_day_up)
    ll = log_loss(splits["val"].next_day_up, lr_.predict_proba(splits["val"][RET])[:, 1])
    if ll < best_ll: best_c, best_ll = C, ll
logreg = make_pipeline(StandardScaler(), LogisticRegression(C=best_c)).fit(splits["train"][RET], splits["train"].next_day_up)
print("logreg C =", best_c)

for s in ["val", "test", "recent"]:
    df = splits[s]
    df["p_cnn"], _ = predict(cnn, X[s]); df["pred_cnn"] = (df.p_cnn > 0.5).astype(int)
    df["p_lr"] = logreg.predict_proba(df[RET])[:, 1]; df["pred_lr"] = (df.p_lr > 0.5).astype(int)
    df["pred_maj"] = MAJ

# %% [markdown]
# ### 7.2 Metrics, confusion matrices and date-grouped bootstrap
# Resampling unit = **trading date** (the end date of the window): all 12 images of a date are kept
# together, because the 12 tickers share the same market day. 2,000 resamples.

# %%
B = 2000
def boot(df, cols, B=B, seed=SEED):
    codes, uniq = pd.factorize(df.end_date)
    n = np.bincount(codes)
    corr = {c: np.bincount(codes, weights=(df[c] == df.next_day_up).values) for c in cols}
    idx = np.random.default_rng(seed).integers(0, len(uniq), (B, len(uniq)))
    den = n[idx].sum(1)
    return {c: corr[c][idx].sum(1) / den for c in cols}, len(uniq)

MODELS = {"Majority class": ("pred_maj", None), "LogReg (5 returns)": ("pred_lr", "p_lr"), "CNN (ResNet18)": ("pred_cnn", "p_cnn")}
trend_rows = []
for s in ["test", "recent"]:
    df = splits[s]
    bs, n_days = boot(df, [v[0] for v in MODELS.values()])
    for name, (pc_, pp) in MODELS.items():
        a = bs[pc_]
        trend_rows.append(dict(split=s, model=name, accuracy=accuracy_score(df.next_day_up, df[pc_]),
                               acc_ci_low=np.percentile(a, 2.5), acc_ci_high=np.percentile(a, 97.5),
                               f1_up=f1_score(df.next_day_up, df[pc_], zero_division=0),
                               roc_auc=roc_auc_score(df.next_day_up, df[pp]) if pp else np.nan,
                               n_images=len(df), n_days=n_days, up_share=df.next_day_up.mean()))
    for other in ["pred_maj", "pred_lr"]:
        d = bs["pred_cnn"] - bs[other]
        trend_rows.append(dict(split=s, model=f"CNN minus {'Majority' if other == 'pred_maj' else 'LogReg'} (accuracy diff)",
                               accuracy=(df.pred_cnn == df.next_day_up).mean() - (df[other] == df.next_day_up).mean(),
                               acc_ci_low=np.percentile(d, 2.5), acc_ci_high=np.percentile(d, 97.5),
                               n_images=len(df), n_days=n_days))

# timing / size
x1 = X["test"][:1]
with torch.no_grad():
    for _ in range(10): cnn(prep(x1))
    if TDEV.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for i in range(200): cnn(prep(X["test"][i % len(X["test"]):i % len(X["test"]) + 1]))
    if TDEV.type == "cuda": torch.cuda.synchronize()
cnn_ms = (time.time() - t0) / 200 * 1000
cnn_mb = CNN_PATH.stat().st_size / 2**20
trend_results = pd.DataFrame(trend_rows)
for col, val in [("inf_ms", cnn_ms), ("model_mb", cnn_mb), ("train_min", cnn_train_min)]:
    trend_results.loc[trend_results.model == "CNN (ResNet18)", col] = val
trend_results.to_csv(OUT / "trend_results.csv", index=False)
print(f"CNN inference: {cnn_ms:.2f} ms/image (batch 1, {GPU_NAME}) | checkpoint {cnn_mb:.1f} MB")
for _, r in trend_results[trend_results.model == "CNN (ResNet18)"].iterrows():
    print(f"{r.split}: CNN accuracy {r.accuracy:.3f}, 95% CI [{r.acc_ci_low:.3f}, {r.acc_ci_high:.3f}] over {r.n_days} days ->",
          "differs from 50%" if (r.acc_ci_low > 0.5 or r.acc_ci_high < 0.5) else "NOT different from 50%")
trend_results.round(4)

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for row, s in enumerate(["test", "recent"]):
    for ax, (name, (pc_, _)) in zip(axes[row], MODELS.items()):
        ConfusionMatrixDisplay(confusion_matrix(splits[s].next_day_up, splits[s][pc_], labels=[0, 1]),
                               display_labels=["down", "up"]).plot(ax=ax, colorbar=False)
        ax.set_title(f"{name} – {s}")
fig.tight_layout(); savefig(fig, "trend_confusion_matrices"); plt.show()
print("CNN test accuracy by theme:")
print(splits["test"].assign(ok=lambda d: d.pred_cnn == d.next_day_up).groupby("theme").ok.mean().round(3).to_string())

# %% [markdown]
# ## 8. Market-basket chart embeddings for Part 2
# For every trading day from the first day with a full 30-day window in 2010 (the 30th trading day, 2010-02-16) up to 2024-12-31,
# the basket chart of the 30 days ending on that day is drawn in **one fixed style: light theme, no grid,
# volume panel on, no moving average**, and passed through the CNN. The 128-d ReLU layer before the output
# is saved. The basket was never used to train the CNN.

# %%
EMB_STYLE = dict(theme="light", grid=0, volume=1, ma=0)
bvals = basket[["open", "high", "low", "close", "volume"]].values
emb_ends = np.arange(WIN - 1, len(DATES))
if SMOKE: emb_ends = emb_ends[:200]
t0 = time.time()
pngs = Parallel(n_jobs=N_JOBS, batch_size=32)(delayed(lambda w: render(w, EMB_STYLE, with_boxes=False)[0])(bvals[e - WIN + 1:e + 1]) for e in emb_ends)
draw_ms = (time.time() - t0) / len(emb_ends) * 1000 * N_JOBS          # per image, single core
Xb = torch.from_numpy(np.stack([load_img224(p) for p in pngs])).permute(0, 3, 1, 2).contiguous()
pb, emb = predict(cnn, Xb)
np.save(OUT / "chart_embeddings.npy", emb.astype(np.float32))
emb_index = pd.DataFrame({"row": np.arange(len(emb_ends)), "date": [DATES[e].date().isoformat() for e in emb_ends],
                          "cnn_prob_up": pb})
emb_index.to_csv(OUT / "embedding_index.csv", index=False)
assert emb.shape == (len(emb_index), 128)
print(f"embeddings {emb.shape}, {emb_index.date.iloc[0]} -> {emb_index.date.iloc[-1]} | "
      f"draw ≈ {draw_ms:.0f} ms/chart (1 core), CNN {cnn_ms:.1f} ms")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].imshow(Image.open(io.BytesIO(pngs[len(pngs) // 2]))); axes[0].axis("off"); axes[0].set_title(f"basket chart ending {emb_index.date.iloc[len(pngs)//2]}")
axes[1].imshow(emb[::max(1, len(emb) // 400)].T, aspect="auto", cmap="viridis"); axes[1].set_title("embeddings over time (128 dims)")
savefig(fig, "basket_embeddings"); plt.show()

# %% [markdown]
# ## 9. Summary of all numbers (for the report and the discussion)

# %%
print("=== YOLO runs (test) ==="); print(det_table[["P", "R", "mAP50", "mAP50_95", "val_mAP50_95", "train_min"]].round(4).to_string())
print(f"\nbest run: {BEST} | per-theme / recent / robustness mAP50:"); print(sub_df.round(4).to_string())
print("\n=== Trend models ==="); print(trend_results[["split", "model", "accuracy", "acc_ci_low", "acc_ci_high", "f1_up", "roc_auc", "n_days"]].round(4).to_string())
for f in ["best_yolo.pt", "trend_cnn.pt", "detection_results.csv", "trend_results.csv", "chart_embeddings.npy", "embedding_index.csv"]:
    print(f"{f:25s}", "OK" if (OUT / f).exists() else "MISSING")

# %% [markdown]
# ## 10. Discussion (Task 4)
# *Numbers in brackets refer to the tables above; update the wording after the final run if a result differs.*
#
# **1. Which standard augmentations damaged the meaning of charts?**
# A chart's x-axis is time and its y-axis is price, so the geometry carries the label.
# * *Horizontal flip* reverses time: a Bullish Engulfing read right-to-left is a bearish pattern with a big candle
#   first, a Morning Star becomes "an inside day after a long bullish candle", and the trend before a Hammer
#   now lies after it. The box stays where it was, but the **class name is wrong** for every multi-candle and
#   trend-dependent pattern.
# * *Vertical flip* swaps up and down: Hammer ↔ inverted hammer / Shooting Star, Bullish ↔ Bearish Engulfing,
#   Morning ↔ Evening Star — and the candle colours no longer match the direction. Labels become wrong.
# * *Rotation and shear* tilt vertical wicks and horizontal bodies, which changes body/wick ratios (the Doji and
#   Marubozu rules) and makes the axis-aligned box loose.
# * *Mosaic* is geometry-safe but glues four partial charts together, so patterns at the tile edges are cut and
#   unrelated price scales sit next to each other.
# * *Colour jitter (hue/saturation)* can turn green into red, i.e. change the direction cue; brightness alone is safe.
# * Run C only uses transforms that keep time and direction (brightness, ±10 % scale, ±5 % shift, JPEG, noise).
#   Compare Run B vs Run A/C in the table in 6.2: if B is lower, especially for the direction-dependent classes
#   (engulfing, stars, Hammer/Shooting Star) in the per-class view, that is the flip damage; Doji and Marubozu are
#   symmetric under flips and should suffer least. With one run per setting, differences of ~0.01 mAP are noise.
#
# **2. Is the CNN better than chance and than the majority baseline?** See 7.2: the accuracy CI is computed over
# the distinct test days (~118), not the ~1,400 images, because the 12 tickers on one date share the same market
# move and neighbouring windows overlap by 26 of 30 days. If the CI contains 0.5, the CNN is not distinguishable
# from chance; if the CNN−Majority difference CI contains 0, it is not better than always predicting "up".
# An accuracy of 52–57 % is the expected range for next-day direction.
#
# **3. Themes and test vs recent.** Section 6.4 gives YOLO mAP@50 per theme; the 7.2 output gives CNN accuracy per
# theme. Because themes were sampled evenly in training, a large gap points to contrast problems (e.g. thin wicks
# on the dark theme, white bullish bodies on the light-blue theme). Test (2019–2020, COVID volatility) and recent
# (2023–2024) differ in volatility and in the share of up days, which changes the class balance and the size of
# candles; the pattern rules are scale-free, so YOLO should be stable, while the CNN's direction skill may not be.
#
# **4. YOLO failure cases (6.5).** Typical causes: (i) borderline candles — a body at 10–11 % of the range is
#   labelled Doji or not by a hard threshold the model cannot see exactly at 640 px; (ii) very small candles in
#   low-volatility windows where the box is only a few pixels high; (iii) overlapping boxes (a Doji inside a
#   Morning Star, a Marubozu inside an engulfing) that NMS suppresses; (iv) trend-dependent classes where the
#   trend is decided by a 1 % threshold over 5 days; (v) rare classes (Morning/Evening Star) with few training
#   boxes; (vi) the MA line crossing a wick, which hides the wick tip.
#
# **5. Running on a phone.** YOLOv8n has 3.0 M parameters (~6 MB as FP32 `.pt`, ~3 MB in FP16, ~1.5 MB INT8)
# and needs ~8 GFLOPs at 640 px; exported to TFLite / Core ML / NCNN it runs at roughly 20–60 ms per image on a
# modern phone NPU/GPU, fast enough for screenshots. ResNet18 is 11 M parameters (~45 MB FP32, ~11 MB INT8) and
# ~1.8 GFLOPs at 224 px, also feasible. Real screenshots differ from our renders (other colours, logos, indicators,
# cropping, dates), so the app would need a crop to the price panel, resizing to 640, and fine-tuning on
# real screenshots; the measured GPU inference times above are lower bounds for a phone.
