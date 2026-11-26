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
# # Part 2 — Financial News Sentiment and Next-Day Direction
#
# Pipeline: clean sentiment texts → simple RNN, BiLSTM and Transformer sentiment models → daily news
# features → price-only, news-only, chart-only and fusion models for the next-day direction of the
# market basket → date-grouped bootstrap confidence intervals and a headline-shuffle sanity check.
#
# Run top to bottom. On Kaggle attach the course data and the `part1/outputs` folder to the notebook.

# %% [markdown]
# ## 0. Setup and configuration

# %%
import os, re, json, time, html, random, warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)
import joblib

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 100, "font.size": 9})

SEED = 42
RETRAIN = os.environ.get("RETRAIN", "0") == "1"
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

set_seed()
torch.set_num_threads(os.cpu_count() or 4)

# Paths work locally (repo root or part2/) and on Kaggle (/kaggle/input, /kaggle/working).
ROOT = Path.cwd()
if not (ROOT / "Data").exists() and (ROOT.parent / "Data").exists():
    ROOT = ROOT.parent
if (ROOT / "Data/dataset.csv").exists():
    DATA = ROOT / "Data"
else:
    DATA = next(Path("/kaggle/input").rglob("dataset.csv")).parent
# Submission ZIP layout: notebooks/, results/ (CSVs, embeddings), checkpoints/ (weights) side by side.
SUBMISSION = (ROOT / "results/chart_embeddings.npy").exists() and not (ROOT / "part1").exists()
if (ROOT / "part1/outputs/chart_embeddings.npy").exists():
    P1 = ROOT / "part1/outputs"
elif SUBMISSION:
    P1 = ROOT / "results"
else:
    P1 = next(Path("/kaggle/input").rglob("chart_embeddings.npy")).parent
if Path("/kaggle/working").exists():
    OUT = Path("/kaggle/working")
elif SUBMISSION:
    OUT = ROOT / "results"
else:
    OUT = ROOT / "part2/outputs"
CKPT = ROOT / "checkpoints" if SUBMISSION else OUT   # model weights
FIG = OUT / "figures" / "part2" if SUBMISSION else OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("data:", DATA.resolve(), "| part 1:", P1.resolve(), "| out:", OUT.resolve(), "| device:", DEVICE)

MAX_LEN = 48          # covers 99 % of the cleaned texts (95th percentile is 40 tokens)
MIN_COUNT = 2         # vocabulary minimum frequency
EMB_DIM = 100
BATCH = 64
EPOCHS = 15
PATIENCE = 3
LABELS = ["negative", "neutral", "positive"]
LAB = {c: i for i, c in enumerate(LABELS)}
PERIODS = {"train": ("2010-01-01", "2017-12-31"), "val": ("2018-01-01", "2018-12-31"),
           "test": ("2019-01-01", "2020-12-31"), "recent": ("2023-01-01", "2024-03-04")}

def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")

# %% [markdown]
# ## 1. Data and EDA (Task 1)
# ### 1.1 Sentiment data

# %%
sent = pd.read_csv(DATA / "dataset.csv").dropna(subset=["text"]).reset_index(drop=True)
print("rows:", len(sent), "| columns:", list(sent.columns))
print(sent.sentiment.value_counts().to_string())
print("missing texts:", sent.text.isna().sum(), "| empty strings:",
      (sent.text.fillna("").str.strip() == "").sum())

import unicodedata
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
NON_LATIN = ("CJK", "CYRILLIC", "ARABIC", "HANGUL", "HIRAGANA", "KATAKANA",
             "THAI", "DEVANAGARI", "HEBREW", "GREEK")

def non_latin(t):
    for c in str(t):
        try:
            name = unicodedata.name(c)
        except ValueError:
            continue
        if name.startswith(NON_LATIN):
            return True
    return False

raw = sent.text.dropna().astype(str)
print("HTML entities (&amp; etc.):", raw.str.contains(r"&[a-zA-Z]+;").sum())
print("<br> / other HTML tags:", raw.str.contains(r"<[a-zA-Z/][^>]*>").sum())
print("texts with emoji:", raw.str.contains(EMOJI).sum())
print("texts with non-Latin letters:", raw.map(non_latin).sum())
print("texts with mojibake (â€):", raw.str.contains("â€").sum())

# %% [markdown]
# **Cleaning decisions.** We decode HTML entities (`html.unescape`), remove HTML tags, lowercase, keep letters,
# digits and basic punctuation, and collapse spaces. Emojis and other non-ASCII symbols are removed (the text is
# kept). No external translation service or language model is used: a text is treated as non-English when fewer
# than 80 % of its letters are ASCII (this catches the Cyrillic, CJK, Arabic and heavily accented Vietnamese
# texts); 86 texts are dropped, 37 of which contain non-Latin scripts. Duplicates are removed **before**
# splitting; if copies of one text carry different labels, all copies are dropped.

# %%
ALLOWED = re.compile(r"[^a-z0-9 .,!?'\-]")
def clean_text(t):
    t = html.unescape(str(t)).lower()
    t = re.sub(r"<[^>]+>", " ", t)
    t = ALLOWED.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()

def english_enough(t):
    letters = [c for c in str(t) if c.isalpha()]
    return len(letters) == 0 or np.mean([c.isascii() for c in letters]) >= 0.80

sent["english"] = sent.text.fillna("").map(english_enough)
n_nonenglish = (~sent.english).sum()
sent = sent[sent.english].copy()
sent["clean"] = sent.text.map(clean_text)
n_empty = (sent.clean == "").sum()
sent = sent[sent.clean != ""].copy()

conflict = sent.groupby("clean").sentiment.transform("nunique") > 1
n_conflict_rows, n_conflict_texts = int(conflict.sum()), sent.loc[conflict, "clean"].nunique()
sent = sent[~conflict]
n_duplicates = int(sent.clean.duplicated().sum())
sent = sent.drop_duplicates("clean").reset_index(drop=True)

print(f"removed non-English texts: {n_nonenglish}")
print(f"removed empty texts: {n_empty}")
print(f"removed copies with conflicting labels: {n_conflict_rows} rows / {n_conflict_texts} texts")
print(f"removed duplicate texts: {n_duplicates}")
print("remaining:", len(sent), "| class counts:")
print(sent.sentiment.value_counts().to_string())

# %% [markdown]
# ### 1.2 Split, tokenizer and vocabulary
# Stratified 80/10/10 split. The vocabulary and `<UNK>` are built from the training split only.

# %%
train_df, tmp = train_test_split(sent, test_size=0.20, stratify=sent.sentiment, random_state=SEED)
val_df, test_df = train_test_split(tmp, test_size=0.50, stratify=tmp.sentiment, random_state=SEED)
train_df, val_df, test_df = (d.reset_index(drop=True) for d in (train_df, val_df, test_df))
print("train / val / test:", len(train_df), len(val_df), len(test_df))
for nm, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
    print(nm, d.sentiment.value_counts().to_dict())

TOKEN_RE = re.compile(r"[a-z0-9]+|[.,!?;:]")
def tokenize(t):
    return TOKEN_RE.findall(t)

counter = Counter(w for t in train_df.clean for w in tokenize(t))
words = [w for w, c in counter.most_common() if c >= MIN_COUNT]
vocab = {"<PAD>": 0, "<UNK>": 1}
vocab.update({w: i + 2 for i, w in enumerate(words)})
print("vocabulary size:", len(vocab), "| tokens in train:", sum(counter.values()))

def encode(t):
    ids = [vocab.get(w, 1) for w in tokenize(t)][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))

X = {nm: np.array([encode(t) for t in d.clean], dtype=np.int64)
     for nm, d in [("train", train_df), ("val", val_df), ("test", test_df)]}
y = {nm: d.sentiment.map(LAB).values.astype(np.int64)
     for nm, d in [("train", train_df), ("val", val_df), ("test", test_df)]}
print({nm: X[nm].shape for nm in X})

# %%
fig, ax = plt.subplots(figsize=(7, 3))
counts = pd.DataFrame({nm: pd.Series(y[nm]).map(dict(enumerate(LABELS))).value_counts()
                       for nm in ["train", "val", "test"]}).loc[LABELS]
counts.plot.bar(ax=ax); ax.set_title("Class distribution after cleaning and split")
ax.set_ylabel("texts"); ax.set_xlabel(""); plt.xticks(rotation=0)
savefig(fig, "sentiment_classes"); plt.show()

fig, ax = plt.subplots(figsize=(7, 3))
lengths = sent.clean.map(lambda t: len(tokenize(t)))
ax.hist(lengths, bins=50, color="#4c72b0")
ax.axvline(MAX_LEN, color="red", ls="--", label=f"max length = {MAX_LEN}")
ax.set_title("Sentence length in tokens"); ax.set_xlabel("tokens"); ax.set_ylabel("texts"); ax.legend()
savefig(fig, "sentiment_lengths"); plt.show()
print("length percentiles 50/90/95/99/max:", np.percentile(lengths, [50, 90, 95, 99, 100]).round(0))

# %% [markdown]
# ### 1.3 Most frequent words per class
# Function words are removed for readability; no stop-word removal is used as model input.

# %%
STOP = set("""a an the and or but if of to in on at for from by with as is are was were be been being
this that these those it its he she they we you i his her their our your not no do does did have has had
will would can could should may might must than then there here what which who whom when where why how all
any both each few more most other some such only own same so too very s t just""".split())
def top_words(texts, n=10):
    c = Counter(w for t in texts for w in tokenize(t) if w.isalpha() and w not in STOP)
    return c.most_common(n)

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, lab in zip(axes, LABELS):
    tw = top_words(sent[sent.sentiment == lab].clean)
    ax.barh([w for w, _ in tw][::-1], [c for _, c in tw][::-1], color="#4c72b0")
    ax.set_title(f"top words — {lab}")
fig.tight_layout(); savefig(fig, "sentiment_top_words"); plt.show()

# %% [markdown]
# ### 1.4 Headline data

# %%
news = pd.read_csv(DATA / "sp500_headlines_2008_2024.csv", parse_dates=["Date"])
print("headlines:", len(news), "| dates:", news.Date.nunique(),
      "| range:", news.Date.min().date(), "->", news.Date.max().date())
print("headlines per day:", news.groupby("Date").size().describe().round(2).to_dict())
news["clean"] = news.Title.astype(str).map(clean_text)
news = news[news.clean != ""].copy()
n_news_dup = int(news.duplicated(["Date", "clean"]).sum())
news = news.drop_duplicates(["Date", "clean"]).sort_values("Date").reset_index(drop=True)
print("repeated headline rows removed:", n_news_dup, f"({n_news_dup / len(news):.1%} of the file)")
print("headlines after dedupe:", len(news))

basket = pd.read_csv(P1 / "market_basket.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
news_end = news.Date.max()
bdays = basket[(basket.date >= news.Date.min()) & (basket.date <= news_end)].date
share_none = 1 - bdays.isin(set(news.Date)).mean()
print(f"basket trading days {bdays.min().date()} -> {bdays.max().date()}: {len(bdays)}")
print(f"share of these trading days with no headline: {share_none:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
news.groupby(news.Date.dt.year).size().plot.bar(ax=axes[0], color="#4c72b0")
axes[0].set_title("Headlines per year"); axes[0].set_ylabel("headlines")
axes[1].hist(news.groupby("Date").size(), bins=range(1, 30), color="#4c72b0")
axes[1].set_title("Headlines per day"); axes[1].set_xlabel("headlines"); axes[1].set_ylabel("days")
fig.tight_layout(); savefig(fig, "headline_counts"); plt.show()

# %% [markdown]
# **News timing rule (Task 1.3).** A headline dated day `t` is used to predict the direction from the close of
# day `t` to the close of day `t+1`. We assume the headline appeared **before the close of day `t`**; the file
# has no time of day, so this is an assumption. As the safer comparison required by Task 5.1, we also fit the
# news-only model with features from day `t−1` or earlier.
#
# ## 2–3. Sentiment models (Tasks 2 and 3)

# %%
train_loader = DataLoader(TensorDataset(torch.tensor(X["train"]), torch.tensor(y["train"])),
                          batch_size=BATCH, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.tensor(X["val"]), torch.tensor(y["val"])), batch_size=128)
test_loader = DataLoader(TensorDataset(torch.tensor(X["test"]), torch.tensor(y["test"])), batch_size=128)

class SimpleRNN(nn.Module):
    def __init__(self, vocab_size, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM, padding_idx=0)
        self.rnn = nn.RNN(EMB_DIM, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, len(LABELS))
    def forward(self, x):
        h, _ = self.rnn(self.emb(x))
        mask = (x != 0).float().unsqueeze(-1)
        h = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(h))

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMB_DIM, hidden, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, len(LABELS))
    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        mask = (x != 0).float().unsqueeze(-1)
        h = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(h))

class Transformer(nn.Module):
    def __init__(self, vocab_size, hidden=128, dropout=0.3, heads=4, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM, padding_idx=0)
        self.proj = nn.Linear(EMB_DIM, hidden)
        self.pos = nn.Embedding(MAX_LEN, hidden)          # learned position information
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads, dim_feedforward=2 * hidden,
                                           dropout=dropout, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, len(LABELS))
    def forward(self, x):
        pad = (x == 0)
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.proj(self.emb(x)) + self.pos(pos)
        h = self.enc(h, src_key_padding_mask=pad)
        mask = (~pad).float().unsqueeze(-1)
        h = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(h))

MODELS = {"Simple RNN": SimpleRNN, "BiLSTM": BiLSTM, "Transformer": Transformer}
LOSS = nn.CrossEntropyLoss()

def build_model(name, hidden=128, dropout=0.3):
    return MODELS[name](len(vocab), hidden=hidden, dropout=dropout).to(DEVICE)

def run_epoch(model, loader, opt=None):
    training = opt is not None
    model.train(training)
    total, preds, ys = 0.0, [], []
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if training:
            opt.zero_grad()
        with torch.set_grad_enabled(training):
            logits = model(xb)
            loss = LOSS(logits, yb)
        if training:
            loss.backward(); opt.step()
        total += loss.item() * len(yb)
        preds.append(logits.argmax(1).cpu()); ys.append(yb.cpu())
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return total / len(ys), accuracy_score(ys, preds), f1_score(ys, preds, average="macro")

def train_model(model, train_loader, val_loader, lr=1e-3, epochs=EPOCHS, patience=PATIENCE):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, bad, hist = 1e9, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        tl, ta, tf = run_epoch(model, train_loader, opt)
        vl, va, vf = run_epoch(model, val_loader)
        hist.append(dict(epoch=ep + 1, train_loss=tl, val_loss=vl, val_acc=va, val_f1=vf))
        print(f"  epoch {ep + 1}: train loss {tl:.3f} | val loss {vl:.3f} acc {va:.3f} macro-F1 {vf:.3f}")
        if vl < best_loss - 1e-4:
            best_loss, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print("  early stopping"); break
    model.load_state_dict(best_state)
    return pd.DataFrame(hist), (time.time() - t0) / 60

@torch.no_grad()
def predict_probs(model, loader):
    model.eval(); probs, ys = [], []
    for batch in loader:
        probs.append(torch.softmax(model(batch[0].to(DEVICE)), 1).cpu())
        if len(batch) > 1:
            ys.append(batch[1])
    P = torch.cat(probs).numpy()
    return P, (torch.cat(ys).numpy() if ys else None)

def n_params(model):
    return sum(p.numel() for p in model.parameters())

# %% [markdown]
# Training settings (same for all three models and all hyperparameter runs): Adam, learning rate 1e-3,
# batch 64, dropout 0.3, embedding size 100, learned embeddings, at most 15 epochs, early stopping on the
# validation loss (patience 3). The best checkpoint is chosen on validation macro-F1, never on test.

# %%
set_seed()
trained, sent_rows, histories = {}, [], {}
BUNDLE = CKPT / "sentiment_bundle.pt"
if BUNDLE.exists() and not RETRAIN:
    b = torch.load(BUNDLE, map_location=DEVICE, weights_only=False)
    sent_results, histories = b["sent_results"], b["histories"]
    for name in MODELS:
        trained[name] = build_model(name)
        trained[name].load_state_dict(b["states"][name])
    print("loaded trained sentiment models from", BUNDLE.name)
else:
    for name in MODELS:
        print(f"\n=== {name} ===")
        set_seed()
        model = build_model(name)
        hist, train_min = train_model(model, train_loader, val_loader)
        p_val, y_val = predict_probs(model, val_loader)
        p_test, y_test = predict_probs(model, test_loader)
        val_f1 = f1_score(y_val, p_val.argmax(1), average="macro")
        val_acc = accuracy_score(y_val, p_val.argmax(1))
        test_acc = accuracy_score(y_test, p_test.argmax(1))
        test_f1 = f1_score(y_test, p_test.argmax(1), average="macro")
        trained[name], histories[name] = model, hist
        sent_rows.append(dict(model=name, val_accuracy=val_acc, val_macro_f1=val_f1,
                              test_accuracy=test_acc, test_macro_f1=test_f1,
                              parameters=n_params(model), train_min=train_min))
        print(f"test: accuracy {test_acc:.3f} | macro-F1 {test_f1:.3f}")
    sent_results = pd.DataFrame(sent_rows)
    torch.save(dict(states={n: m.state_dict() for n, m in trained.items()},
                    histories=histories, sent_results=sent_results, vocab=vocab), BUNDLE)
    print("saved", BUNDLE.name)

sent_results.round(4)

# %% [markdown]
# ### Baseline and training curves

# %%
majority_label = int(np.bincount(y["train"]).argmax())
majority_acc = accuracy_score(y["test"], np.full(len(y["test"]), majority_label))
majority_f1 = f1_score(y["test"], np.full(len(y["test"]), majority_label), average="macro")
baseline = pd.DataFrame([dict(model="Majority class", val_accuracy=np.nan, val_macro_f1=np.nan,
                              test_accuracy=majority_acc, test_macro_f1=majority_f1,
                              parameters=0, train_min=0.0)])
sent_table = pd.concat([baseline, sent_results], ignore_index=True)
print("majority class in train:", LABELS[majority_label])
sent_table.round(4)

# %%
fig, axes = plt.subplots(2, 3, figsize=(14, 6))
for ax, (name, h) in zip(axes[0], histories.items()):
    ax.plot(h.epoch, h.train_loss, label="train"); ax.plot(h.epoch, h.val_loss, label="val")
    ax.set_title(f"{name}: loss"); ax.set_xlabel("epoch"); ax.legend()
for ax, (name, h) in zip(axes[1], histories.items()):
    ax.plot(h.epoch, h.val_acc, label="accuracy"); ax.plot(h.epoch, h.val_f1, label="macro-F1")
    ax.set_title(f"{name}: validation"); ax.set_xlabel("epoch"); ax.legend()
fig.tight_layout(); savefig(fig, "sentiment_curves"); plt.show()

best_name = sent_results.sort_values("val_macro_f1", ascending=False).iloc[0]["model"]
best_model = trained[best_name]
print("best model on validation:", best_name)

fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
axes[0].bar(sent_table.model, sent_table.test_accuracy, color="#4c72b0")
axes[0].set_title("Test accuracy"); axes[0].tick_params(axis="x", rotation=15)
axes[1].bar(sent_table.model, sent_table.test_macro_f1, color="#55a868")
axes[1].set_title("Test macro-F1"); axes[1].tick_params(axis="x", rotation=15)
p_test, y_test = predict_probs(best_model, test_loader)
cm = confusion_matrix(y_test, p_test.argmax(1))
ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=axes[2], colorbar=False)
axes[2].set_title(f"Confusion matrix — {best_name} (test)")
fig.tight_layout(); savefig(fig, "sentiment_comparison"); plt.show()

# %% [markdown]
# **Failure inspection.** The examples below feed the discussion: negations, numbers, the word ``cut'' and
# labels that look wrong in the training data.

# %%
test_df = test_df.copy()
test_df["pred"] = p_test.argmax(1)
test_df["pred_label"] = [LABELS[i] for i in test_df.pred]
wrong = test_df[test_df.pred_label != test_df.sentiment]
print(f"misclassified test texts: {len(wrong)} / {len(test_df)}")
for keyword in ["cut", "not ", "no ", "%"]:
    ex = wrong[wrong.clean.str.contains(keyword, regex=False)].head(2)
    if len(ex):
        print(f"\n-- with '{keyword}' --")
        for r in ex.itertuples():
            print(f"  true {r.sentiment:8s} pred {r.pred_label:8s} | {r.clean[:140]}")
print("\n-- random misclassified --")
for r in wrong.sample(5, random_state=SEED).itertuples():
    print(f"  true {r.sentiment:8s} pred {r.pred_label:8s} | {r.clean[:140]}")
print("\n-- training texts for label-noise inspection --")
for lab in LABELS:
    for r in train_df[train_df.sentiment == lab].sample(2, random_state=SEED).itertuples():
        print(f"  {lab:8s} | {r.clean[:140]}")

# %% [markdown]
# ### 3.4 Hyperparameter experiments
# One setting changes at a time; all values are compared on the **validation** split.

# %%
base_cfg = dict(hidden=128, dropout=0.3, lr=1e-3)
baseline_f1 = float(sent_results.loc[sent_results.model == best_name, "val_macro_f1"].iloc[0])
experiments = [("hidden size", "hidden", 64), ("dropout", "dropout", 0.1), ("learning rate", "lr", 1e-4)]
HYP_PATH = OUT / "hyperparameter_log.csv"
if HYP_PATH.exists() and not RETRAIN:
    hyp_table = pd.read_csv(HYP_PATH)
    print("loaded", HYP_PATH.name)
else:
    hyp_rows = []
    for setting, key, value in experiments:
        cfg = base_cfg.copy(); cfg[key] = value
        print(f"\n=== {best_name}: {setting} {base_cfg[key]} -> {value} ===")
        set_seed()
        m = build_model(best_name, hidden=cfg["hidden"], dropout=cfg["dropout"])
        h, mins = train_model(m, train_loader, val_loader, lr=cfg["lr"])
        pv, yv = predict_probs(m, val_loader)
        vf = f1_score(yv, pv.argmax(1), average="macro")
        hyp_rows.append(dict(model=best_name, setting=setting, baseline_value=base_cfg[key], new_value=value,
                             baseline_val_macro_f1=baseline_f1, new_val_macro_f1=vf,
                             train_min=mins, conclusion="better" if vf > baseline_f1 else "not better"))
        pd.DataFrame(hyp_rows).to_csv(HYP_PATH, index=False)
    hyp_table = pd.DataFrame(hyp_rows)
hyp_table.round(4)

# %% [markdown]
# ## 4. News and chart fusion for next-day prediction (Task 4)
# ### 4.1 Daily news features
# The best sentiment model scores every headline. A day is represented by the mean class probabilities, the
# headline count and a `has_news` flag. For a day with no headline the averages are 0 and `has_news = 0`; the
# day is kept. The main rule uses headlines dated `t`; the lagged rule uses the previous trading day's features.

# %%
news_tensor = torch.tensor(np.array([encode(t) for t in news.clean], dtype=np.int64))
t0 = time.time()
news_probs, _ = predict_probs(best_model, DataLoader(TensorDataset(news_tensor), batch_size=256))
sent_ms_per_headline = (time.time() - t0) / len(news) * 1000
for i, lab in enumerate(LABELS):
    news[f"p_{lab}"] = news_probs[:, i]
daily = news.groupby("Date")[["p_negative", "p_neutral", "p_positive"]].mean()
daily["n_news"] = news.groupby("Date").size()
daily = daily.reset_index().rename(columns={"Date": "date"})
print("scored headlines:", len(news), f"| {sent_ms_per_headline:.2f} ms/headline on {DEVICE}")
print(daily.head())

# %%
mkt = basket.copy()
mkt["target"] = (mkt.close.shift(-1) > mkt.close).astype(int)
mkt["ret"] = mkt.close.pct_change()
for k in range(1, 6):
    mkt[f"ret{k}"] = mkt["ret"].shift(k - 1)       # ret1 = today, ret5 = four days ago
mkt = mkt.merge(daily, on="date", how="left")
NEWS = ["p_negative", "p_neutral", "p_positive", "n_news", "has_news"]
mkt["has_news"] = mkt["p_negative"].notna().astype(int)
mkt["n_news"] = mkt["n_news"].fillna(0)
for c in ["p_negative", "p_neutral", "p_positive"]:
    mkt[c] = mkt[c].fillna(0.0)
mkt["log_n_news"] = np.log1p(mkt["n_news"])
NEWS = ["p_negative", "p_neutral", "p_positive", "log_n_news", "has_news"]
for c in NEWS:                                  # safer rule: previous trading day's news, or no news
    mkt[f"lag_{c}"] = mkt[c].shift(1)
LAG = [f"lag_{c}" for c in NEWS]

# %% [markdown]
# ### 4.2 Chart embeddings, periods and model inputs

# %%
emb = np.load(P1 / "chart_embeddings.npy").astype(np.float32)
emb_index = pd.read_csv(P1 / "embedding_index.csv", parse_dates=["date"])
emb_df = pd.DataFrame(emb, columns=[f"e{i}" for i in range(emb.shape[1])])
emb_df["date"] = emb_index.date.values
mkt = mkt.merge(emb_df, on="date", how="left")
EMB_ALL = [c for c in emb_df.columns if c != "date"]
n_before = len(mkt)
mkt = mkt.dropna(subset=EMB_ALL + ["target"] + [f"ret{k}" for k in range(1, 6)]).reset_index(drop=True)
print("rows dropped because the embedding starts later (2010-02-16):", n_before - len(mkt))

def period_of(d):
    for p, (s, e) in PERIODS.items():
        if pd.Timestamp(s) <= d <= pd.Timestamp(e):
            return p
    return None
mkt["period"] = mkt.date.map(period_of)
mkt["next_period"] = mkt.period.shift(-1)
mkt = mkt[(mkt.period.notna()) & (mkt.period == mkt.next_period)].reset_index(drop=True)
splits = {p: mkt[mkt.period == p].reset_index(drop=True) for p in PERIODS}
print("samples / trading days / up share:")
print(pd.DataFrame({p: dict(samples=len(d), days=d.date.nunique(), up_share=d.target.mean())
                    for p, d in splits.items()}).T.round(3))

train_mask = mkt.period == "train"
EMB = [c for c in EMB_ALL if mkt.loc[train_mask, c].std() > 1e-8]
print("varying embedding columns kept:", len(EMB), "of", len(EMB_ALL))

scaler = StandardScaler().fit(mkt.loc[train_mask, EMB])
pca = PCA(n_components=10, random_state=SEED).fit(scaler.transform(mkt.loc[train_mask, EMB]))
print("PCA explained variance:", pca.explained_variance_ratio_.sum().round(3))
Z = {p: pca.transform(scaler.transform(splits[p][EMB])) for p in splits}

for p, d in splits.items():
    print(p, "headline share:", f"{d.has_news.mean():.1%}", "| mean headlines/day:", round(d.n_news.mean(), 2))

# %% [markdown]
# ### 4.3 Single-source models, fusion, baselines
# Logistic regression with standardisation; `C` is chosen on 2018 only. The chart model uses the first 10 PCA
# components of the embedding, fitted on the training years only. Fusion concatenates the daily news features
# and the chart components before one classifier.

# %%
Xp = {p: splits[p][[f"ret{k}" for k in range(1, 6)]].values for p in splits}
Xn = {p: splits[p][NEWS].values for p in splits}
Xl = {p: splits[p][LAG].values for p in splits}
Xc = Z
Xf = {p: np.hstack([Xn[p], Xc[p]]) for p in splits}
Y = {p: splits[p].target.values for p in splits}
D = {p: splits[p].date.values for p in splits}

def fit_logreg(Xtr, ytr, Xva, yva):
    best = None
    for C in [0.01, 0.1, 1.0, 10.0]:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        t0 = time.time(); pipe.fit(Xtr, ytr); minutes = (time.time() - t0) / 60
        p = pipe.predict_proba(Xva)[:, 1]
        auc = roc_auc_score(yva, p) if len(np.unique(yva)) == 2 else 0.0
        if best is None or auc > best[0]:
            best = (auc, C, pipe, minutes)
    return best

fitted, fit_minutes = {}, {}
for name, XX in [("Price-only", Xp), ("News-only", Xn), ("News-only (lagged)", Xl),
                 ("Chart-only", Xc), ("Fusion", Xf)]:
    val_auc, C, pipe, mins = fit_logreg(XX["train"], Y["train"], XX["val"], Y["val"])
    fitted[name], fit_minutes[name] = pipe, mins
    print(f"{name:22s} C={C:<5} val AUC={val_auc:.3f} train {mins:.2f} min")

major = int(Y["train"].mean() >= 0.5)
XX_OF = {"Price-only": Xp, "News-only": Xn, "News-only (lagged)": Xl, "Chart-only": Xc, "Fusion": Xf}
probas = {"Majority class": {}, **{name: {} for name in fitted}}
for p in splits:
    probas["Majority class"][p] = np.full(len(Y[p]), float(major))
    for name, pipe in fitted.items():
        probas[name][p] = pipe.predict_proba(XX_OF[name][p])[:, 1]
print("majority direction in training years:", "up" if major else "down",
      f"({Y['train'].mean():.1%} up)")

# %% [markdown]
# ### 4.4 Date-grouped bootstrap and evaluation (Task 5)
# All resampling keeps the images/days of one trading date together.

# %%
def bootstrap_metrics(y, p, dates, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    days = np.array(sorted(pd.unique(dates)))
    groups = {d: np.where(dates == d)[0] for d in days}
    acc, f1, auc = [], [], []
    for _ in range(n_boot):
        pick = rng.choice(days, size=len(days), replace=True)
        idx = np.concatenate([groups[d] for d in pick])
        yy, pp = y[idx], p[idx]
        acc.append(accuracy_score(yy, pp > 0.5))
        f1.append(f1_score(yy, pp > 0.5, pos_label=1, zero_division=0))
        if len(np.unique(yy)) == 2 and len(np.unique(pp)) > 1:
            auc.append(roc_auc_score(yy, pp))
    ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
    return dict(acc_ci=ci(acc), f1_ci=ci(f1), auc_ci=ci(auc) if auc else (np.nan, np.nan))

def metric_row(split, name, y, p, dates):
    b = bootstrap_metrics(y, p, dates)
    pred = (p > 0.5).astype(int)
    auc = roc_auc_score(y, p) if len(np.unique(p)) > 1 else np.nan
    return dict(split=split, model=name, n_samples=len(y), n_days=len(np.unique(dates)),
                accuracy=accuracy_score(y, pred), acc_lo=b["acc_ci"][0], acc_hi=b["acc_ci"][1],
                f1_up=f1_score(y, pred, pos_label=1, zero_division=0),
                f1_lo=b["f1_ci"][0], f1_hi=b["f1_ci"][1],
                roc_auc=auc, auc_lo=b["auc_ci"][0], auc_hi=b["auc_ci"][1])

rows = []
for split in ["test", "recent"]:
    for name in ["Majority class", "Price-only", "News-only", "News-only (lagged)", "Chart-only", "Fusion"]:
        rows.append(metric_row(split, name, Y[split], probas[name][split], D[split]))
market_results = pd.DataFrame(rows)
market_results.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, split in zip(axes, ["test", "recent"]):
    d = market_results[market_results.split == split]
    ax.barh(d.model, d.accuracy, xerr=[d.accuracy - d.acc_lo, d.acc_hi - d.accuracy],
            color="#4c72b0", capsize=3)
    ax.axvline(0.5, color="black", ls="--", lw=1)
    ax.set_xlim(0.4, 0.65); ax.set_title(f"{split}: accuracy with 95 % CI")
fig.tight_layout(); savefig(fig, "market_accuracy"); plt.show()

# %% [markdown]
# ### 4.5 Paired comparisons on the same test days

# %%
def paired_diff(y, p1, p2, dates, metric="accuracy", n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    days = np.array(sorted(pd.unique(dates)))
    groups = {d: np.where(dates == d)[0] for d in days}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(days, size=len(days), replace=True)
        idx = np.concatenate([groups[d] for d in pick])
        yy = y[idx]
        if metric == "accuracy":
            out.append(accuracy_score(yy, p1[idx] > 0.5) - accuracy_score(yy, p2[idx] > 0.5))
        else:
            if len(np.unique(yy)) == 2 and len(np.unique(p1[idx])) > 1 and len(np.unique(p2[idx])) > 1:
                out.append(roc_auc_score(yy, p1[idx]) - roc_auc_score(yy, p2[idx]))
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return np.nanmean(out), lo, hi

comp = []
for split in ["test", "recent"]:
    for name in ["Price-only", "News-only", "News-only (lagged)", "Chart-only", "Fusion"]:
        for ref in ["Price-only", "Majority class"]:
            if name == ref:
                continue
            mean, lo, hi = paired_diff(Y[split], probas[name][split], probas[ref][split], D[split])
            comp.append(dict(split=split, model=name, reference=ref, metric="accuracy",
                             diff=mean, lo=lo, hi=hi, clear="yes" if lo > 0 or hi < 0 else "no"))
        if probas[name][split].std() > 0:
            mean, lo, hi = paired_diff(Y[split], probas[name][split], probas["Price-only"][split],
                                       D[split], metric="roc_auc")
            comp.append(dict(split=split, model=name, reference="Price-only", metric="roc_auc",
                             diff=mean, lo=lo, hi=hi, clear="yes" if lo > 0 or hi < 0 else "no"))
comparisons = pd.DataFrame(comp)
comparisons.round(3)

# %% [markdown]
# ### 4.6 Sanity check: shuffle the test headlines across days

# %%
rng = np.random.default_rng(SEED)
shuffle_acc, shuffle_auc = [], []
for _ in range(10):
    perm = rng.permutation(len(Xn["test"]))
    p = fitted["News-only"].predict_proba(Xn["test"][perm])[:, 1]
    shuffle_acc.append(accuracy_score(Y["test"], p > 0.5))
    shuffle_auc.append(roc_auc_score(Y["test"], p))
print(f"news-only, true test accuracy {market_results.query('split==\"test\" and model==\"News-only\"').accuracy.iloc[0]:.3f} "
      f"AUC {market_results.query('split==\"test\" and model==\"News-only\"').roc_auc.iloc[0]:.3f}")
print(f"shuffled headlines (10 runs): accuracy {np.mean(shuffle_acc):.3f} ± {np.std(shuffle_acc):.3f}, "
      f"AUC {np.mean(shuffle_auc):.3f} ± {np.std(shuffle_auc):.3f}")

# %% [markdown]
# ### 4.7 Efficiency (Task 5.2)

# %%
def model_params(pipe):
    lr = pipe.named_steps["logisticregression"]
    return int(lr.coef_.size + lr.intercept_.size)

t0 = time.time(); fitted["Price-only"].predict(Xp["test"]); price_pred_ms = (time.time() - t0) / len(Xp["test"]) * 1000
t0 = time.time(); fitted["News-only"].predict(Xn["test"]); news_pred_ms = (time.time() - t0) / len(Xn["test"]) * 1000
t0 = time.time(); fitted["Chart-only"].predict(Xc["test"]); chart_pred_ms = (time.time() - t0) / len(Xc["test"]) * 1000
t0 = time.time(); fitted["Fusion"].predict(Xf["test"]); fusion_pred_ms = (time.time() - t0) / len(Xf["test"]) * 1000
sent_ms = {}
for name in MODELS:
    t0 = time.time(); predict_probs(trained[name], test_loader); sent_ms[name] = (time.time() - t0) / len(y["test"]) * 1000
avg_news = splits["test"].n_news.mean()
news_total_ms = sent_ms[best_name] * avg_news + news_pred_ms
chart_total_ms = 232 + 3.3 + chart_pred_ms               # values from Part 1
eff = pd.DataFrame([
    dict(model="Simple RNN", kind="sentiment", params=n_params(trained["Simple RNN"]),
         train_min=sent_results.set_index("model").loc["Simple RNN", "train_min"], ms_per_item=sent_ms["Simple RNN"]),
    dict(model="BiLSTM", kind="sentiment", params=n_params(trained["BiLSTM"]),
         train_min=sent_results.set_index("model").loc["BiLSTM", "train_min"], ms_per_item=sent_ms["BiLSTM"]),
    dict(model="Transformer", kind="sentiment", params=n_params(trained["Transformer"]),
         train_min=sent_results.set_index("model").loc["Transformer", "train_min"], ms_per_item=sent_ms["Transformer"]),
    dict(model="Price-only", kind="market", params=model_params(fitted["Price-only"]),
         train_min=fit_minutes["Price-only"], ms_per_item=price_pred_ms),
    dict(model="News-only", kind="market", params=model_params(fitted["News-only"]),
         train_min=fit_minutes["News-only"], ms_per_item=news_total_ms),
    dict(model="Chart-only", kind="market", params=model_params(fitted["Chart-only"]),
         train_min=fit_minutes["Chart-only"], ms_per_item=chart_total_ms),
    dict(model="Fusion", kind="market", params=model_params(fitted["Fusion"]),
         train_min=fit_minutes["Fusion"], ms_per_item=news_total_ms + chart_total_ms + fusion_pred_ms),
])
print("sentiment inference:", round(sent_ms_per_headline, 2), "ms/headline |",
      round(avg_news, 2), "headlines/day on test")
print("market timing: price", round(price_pred_ms, 4), "| news classifier", round(news_pred_ms, 4),
      "| chart classifier", round(chart_pred_ms, 4), "| fusion classifier", round(fusion_pred_ms, 4), "ms/day")
print(eff.round(3).to_string(index=False))

# %% [markdown]
# ## 5. Results summary

# %%
print("Sentiment models")
print(sent_table[["model", "test_accuracy", "test_macro_f1", "parameters", "train_min"]].round(4).to_string(index=False))
print("\nHyperparameter experiments")
print(hyp_table.round(4).to_string(index=False))
print("\nMarket models")
print(market_results[["split", "model", "accuracy", "acc_lo", "acc_hi", "roc_auc", "n_days"]].round(3).to_string(index=False))
print("\nPaired accuracy differences (95 % CI)")
print(comparisons.query("metric=='accuracy'")[["split", "model", "reference", "diff", "lo", "hi", "clear"]].round(3).to_string(index=False))

# %% [markdown]
# ## 6. Discussion (Task 6)
#
# 1. **Best sentiment model.** The BiLSTM has the best test macro-F1 (0.648), but only 0.006 above the
#    Transformer and 0.0004 ahead on validation, so the ranking is weak. Sentiment turns on local words and
#    their order: a two-layer BiLSTM reads the text in both directions, while the simple RNN must compress it
#    into one state (macro-F1 0.625). The Transformer must learn attention and positions from 25,802 texts and
#    was still improving when early stopping restored an earlier checkpoint (0.642).
# 2. **Does news help?** No. On test news-only is 5.7 points below price-only (difference CI excludes zero),
#    and shuffling news across days does not lower its accuracy (0.506 true versus 0.543 shuffled). Lagged
#    news only ties the majority baseline.
# 3. **Does the chart help?** No on test (chart-only AUC 0.463, fusion 0.445). The Part 1 CNN was trained on
#    Set A in 2010--2017, not on the Set B basket, but it saw the same market days, so embeddings can look
#    better in the years used to fit the scaler, PCA and models than in 2019--2020.
# 4. **Recent data.** Price-only falls from 0.563 to 0.455, while news, lagged news and fusion return the
#    0.524 base rate; the recent period also has 18.99 headlines/day against 4.84 on test, a large feature
#    shift. These are base-rate recoveries, not skill.
# 5. **Failures.** Negation and mixed cues fail (``very little not to like'' predicted neutral; ``eps misses
#    by 0.38, beats on revenue'' negative; a Morgan Stanley upgrade negative). The corpus mixes tweets with
#    headlines, and label noise is visible (two gunmen at large and a Windows XP memory dump labelled
#    positive). Averaging 5--19 headline probabilities dilutes any single strong headline.

# %%
# save all deliverables
sent_table.to_csv(OUT / "sentiment_results.csv", index=False)
hyp_table.to_csv(OUT / "hyperparameter_log.csv", index=False)
market_results.to_csv(OUT / "market_results.csv", index=False)
comparisons.to_csv(OUT / "market_comparisons.csv", index=False)
torch.save(dict(state_dict=best_model.state_dict(),
                model=best_name, vocab=vocab, max_len=MAX_LEN, labels=LABELS,
                config=dict(hidden=128, dropout=0.3)), CKPT / "best_sentiment.pt")
joblib.dump(fitted["Fusion"], CKPT / "best_fusion.joblib")
for f in ["sentiment_results.csv", "hyperparameter_log.csv", "market_results.csv",
          "best_sentiment.pt", "best_fusion.joblib"]:
    print(f"{f:28s}", "OK" if (OUT / f).exists() or (CKPT / f).exists() else "MISSING")
