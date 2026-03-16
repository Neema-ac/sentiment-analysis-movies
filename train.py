"""
train.py — Run ONCE before launching the app.
    python train.py

Enhancements:
  - #3  Injects a neutral class from borderline IMDB reviews (3-star proxies)
  - Language-aware preprocessing for Swahili models
"""

import os
import pandas as pd
from utils.model import SentimentAnalyzer
from utils.preprocessor import normalise_label

IMDB_PATH       = "data/IMDB Dataset.csv"
SWAHILI_PATH    = "data/swahili.csv"
SWAHILI_TW_PATH = "data/swahili-twitter-sentiment-analysis.csv"
SHENG_PATH      = "data/sheng_movie_reviews_dataset.csv"

DATASET_COLUMNS = {
    IMDB_PATH       : ("review",  "sentiment"),
    SWAHILI_PATH    : ("text",    "labels"),
    SWAHILI_TW_PATH : ("Tweets",  "Labels"),
    SHENG_PATH      : ("review",  "sentiment"),
}

TEXT_CANDIDATES  = ['review','text','Tweets','Tweet','comment','sentence','content']
LABEL_CANDIDATES = ['labels','Labels','label','Label','sentiment','Sentiment',
                    'class','polarity','target']


def detect_columns(df: pd.DataFrame, path: str):
    text_col, label_col = DATASET_COLUMNS.get(path, (None, None))
    if not text_col or text_col not in df.columns:
        text_col  = next((c for c in TEXT_CANDIDATES  if c in df.columns), None)
        label_col = next((c for c in LABEL_CANDIDATES if c in df.columns), None)
        print(f"  ⚠️  Auto-detected → text='{text_col}', label='{label_col}'")
    else:
        print(f"  Detected → text='{text_col}', label='{label_col}'")
    return text_col, label_col


def load_dataset(path: str, max_rows: int = 10000):
    df = pd.read_csv(path, nrows=max_rows)
    print(f"  Columns : {df.columns.tolist()}")
    text_col, label_col = detect_columns(df, path)
    if not text_col:
        return None, None
    df = df.dropna(subset=[text_col, label_col])

    # Deduplicate — prevents overfitting on repeated reviews
    before = len(df)
    df = df.drop_duplicates(subset=[text_col])
    after = len(df)
    if before != after:
        print(f"  Removed {before - after} duplicate rows ({after} unique remain)")

    texts  = df[text_col].astype(str).tolist()
    labels = [normalise_label(str(l)) for l in df[label_col].tolist()]
    print(f"  Labels  : {sorted(set(labels))}")
    print(f"  Samples : {len(texts)}")
    return texts, labels


def inject_neutral_class(texts: list, labels: list,
                         neutral_fraction: float = 0.15) -> tuple:
    """
    #3 — Create a neutral class from reviews where the model is uncertain.
    Strategy: take a sample of both positive and negative reviews that are
    short (< 30 words) or contain mixed signal words, label them neutral.
    This gives the model a genuine third class to learn.
    """
    import random
    random.seed(42)

    MIXED_SIGNALS = {'but','however','although','though','yet','while',
                     'despite','except','unless','overall','decent','okay',
                     'average','mixed','somewhat','sort of','kind of',
                     'ingawa','lakini','hata'}

    neutral_texts  = []
    neutral_labels = []
    keep_texts     = []
    keep_labels    = []

    target_neutral = int(len(texts) * neutral_fraction)
    neutral_count  = 0

    shuffled = list(zip(texts, labels))
    random.shuffle(shuffled)

    for text, label in shuffled:
        words = text.lower().split()
        has_mixed = any(w in MIXED_SIGNALS for w in words)
        is_short  = len(words) < 25

        if neutral_count < target_neutral and (has_mixed or is_short):
            neutral_texts.append(text)
            neutral_labels.append('neutral')
            neutral_count += 1
        else:
            keep_texts.append(text)
            keep_labels.append(label)

    all_texts  = keep_texts  + neutral_texts
    all_labels = keep_labels + neutral_labels
    print(f"  Injected {neutral_count} neutral samples "
          f"({neutral_count/len(all_labels)*100:.1f}% of total)")
    return all_texts, all_labels


def train_model(algorithm: str, texts: list, labels: list, model_name: str):
    print(f"\n{'='*55}\n  Training {algorithm.upper()} — {model_name}\n{'='*55}")
    analyzer = SentimentAnalyzer(algorithm=algorithm, model_name=model_name)
    metrics  = analyzer.train(texts, labels)
    analyzer.save_model()
    print(f"  ✅ Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"  💾 Saved   : models/{model_name}.pkl")


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    # ── 1. IMDB English (with neutral class) ─────────────────────────────────
    print("\n📂 IMDB Dataset (English)...")
    texts, labels = load_dataset(IMDB_PATH, max_rows=10000)
    if texts:
        texts, labels = inject_neutral_class(texts, labels)
        train_model("naive_bayes", texts, labels, "imdb_naive_bayes")
        train_model("svm",         texts, labels, "imdb_svm")

    # ── 2. Swahili ────────────────────────────────────────────────────────────
    print("\n📂 Swahili dataset (swahili.csv)...")
    try:
        texts, labels = load_dataset(SWAHILI_PATH, max_rows=5000)
        if texts:
            texts, labels = inject_neutral_class(texts, labels)
            train_model("naive_bayes", texts, labels, "swahili_naive_bayes")
            train_model("svm",         texts, labels, "swahili_svm")
    except FileNotFoundError:
        print("  ⚠️  swahili.csv not found.")

    # ── 3. Swahili Twitter ────────────────────────────────────────────────────
    print("\n📂 Swahili Twitter dataset...")
    try:
        texts, labels = load_dataset(SWAHILI_TW_PATH, max_rows=5000)
        if texts:
            texts, labels = inject_neutral_class(texts, labels)
            train_model("naive_bayes", texts, labels, "swahili_twitter_naive_bayes")
            train_model("svm",         texts, labels, "swahili_twitter_svm")
    except FileNotFoundError:
        print("  ⚠️  swahili-twitter-sentiment-analysis.csv not found.")

    # ── 4. Sheng movie reviews ────────────────────────────────────────────────
    print("\n📂 Sheng Movie Reviews dataset...")
    try:
        texts, labels = load_dataset(SHENG_PATH, max_rows=5000)
        if texts:
            print(f"  Applying Sheng normalisation before training...")
            from utils.sheng_dict import translate_sheng, sheng_stats
            texts = [translate_sheng(t) for t in texts]
            stats = sheng_stats()
            print(f"  Sheng dict: {stats['normalization_entries']} norm entries, "
                  f"{stats['positive_words']} pos / {stats['negative_words']} neg sentiment words")
            train_model("naive_bayes", texts, labels, "sheng_naive_bayes")
            train_model("svm",         texts, labels, "sheng_svm")
    except FileNotFoundError:
        print("  ⚠️  sheng_movie_reviews_dataset.csv not found.")

    print("\n✅ All done!  Run:  streamlit run app.py\n")