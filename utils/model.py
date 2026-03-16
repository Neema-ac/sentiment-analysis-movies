import os
import pickle
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from utils.preprocessor import preprocess_review, normalise_label
from utils.decorators import log_execution, validate_input


def _lang_from_name(model_name: str) -> str:
    return 'swahili' if 'swahili' in model_name.lower() else 'english'


class Review:
    """A single movie review with its sentiment classification."""

    def __init__(self, raw_text: str, source: str = 'manual'):
        self.raw_text          = raw_text
        self.preprocessed_text = None
        self.sentiment_label   = None
        self.confidence        = 0.0
        self.source            = source
        self.top_words         = []
        self.explanation       = {}   # Sheng confidence explanation (#6)

    def is_classified(self) -> bool:
        return self.sentiment_label is not None

    def to_dict(self) -> dict:
        return {
            'text':       self.raw_text,
            'label':      self.sentiment_label,
            'confidence': round(self.confidence * 100, 2),
        }


class SentimentAnalyzer:
    """Wraps an ML model — training, persistence, inference, top-word extraction."""

    MODEL_DIR = "models"

    def __init__(self, algorithm: str = "naive_bayes", model_name: str = None):
        self.algorithm  = algorithm
        self.model_name = model_name or algorithm
        self.language   = _lang_from_name(self.model_name)
        self.model      = None
        self.vectorizer = TfidfVectorizer(max_features=10000)
        self.is_trained = False
        self.label_set  = []
        os.makedirs(self.MODEL_DIR, exist_ok=True)

    # ── Training ──────────────────────────────────────────────────────────────
    def train(self, texts: list, labels: list) -> dict:
        labels = [normalise_label(l) for l in labels]
        self.label_set = sorted(set(labels))

        preprocessed = [
            preprocess_review(t, language=self.language) for t in texts
        ]
        X_train, X_test, y_train, y_test = train_test_split(
            preprocessed, labels, test_size=0.2, random_state=42
        )
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec  = self.vectorizer.transform(X_test)

        self.model = LinearSVC(max_iter=2000) if self.algorithm == "svm" else MultinomialNB()
        self.model.fit(X_train_vec, y_train)
        self.is_trained = True

        y_pred   = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        report   = classification_report(y_test, y_pred, output_dict=True)
        return {"accuracy": accuracy, "report": report, "labels": self.label_set}

    # ── Persistence ───────────────────────────────────────────────────────────
    def save_model(self):
        path = os.path.join(self.MODEL_DIR, f"{self.model_name}.pkl")
        with open(path, 'wb') as f:
            pickle.dump((self.model, self.vectorizer, self.label_set, self.language), f)

    def load_model(self) -> bool:
        path = os.path.join(self.MODEL_DIR, f"{self.model_name}.pkl")
        if os.path.exists(path):
            with open(path, 'rb') as f:
                loaded = pickle.load(f)
            if len(loaded) == 4:
                self.model, self.vectorizer, self.label_set, self.language = loaded
            elif len(loaded) == 3:
                self.model, self.vectorizer, self.label_set = loaded
                self.language = _lang_from_name(self.model_name)
            else:
                self.model, self.vectorizer = loaded
                self.label_set = []
                self.language  = _lang_from_name(self.model_name)
            self.is_trained = True
            return True
        return False

    # ── Top influential words (#2) ─────────────────────────────────────────────
    def get_top_words(self, text: str, n: int = 10) -> list:
        """
        Return the top-n words most influential for this prediction.
        Works for both Naive Bayes (log-probs) and SVM (coef weights).
        Returns list of (word, score) tuples.
        """
        if not self.is_trained:
            return []
        preprocessed = preprocess_review(text, language=self.language)
        X = self.vectorizer.transform([preprocessed])
        feature_names = self.vectorizer.get_feature_names_out()

        try:
            if hasattr(self.model, 'coef_'):
                # SVM / LinearSVC
                predicted_class = self.model.predict(X)[0]
                classes = list(self.model.classes_)
                if predicted_class in classes:
                    class_idx = classes.index(predicted_class)
                    coefs = self.model.coef_
                    if coefs.shape[0] == 1:
                        weights = coefs[0]
                    else:
                        weights = coefs[class_idx]
                    # Only consider features present in this document
                    cx       = X.tocsr()
                    nonzero  = cx.indices
                    scores   = [(feature_names[i], float(weights[i])) for i in nonzero]
                    scores.sort(key=lambda x: abs(x[1]), reverse=True)
                    return scores[:n]
            elif hasattr(self.model, 'feature_log_prob_'):
                # Naive Bayes
                predicted_class = self.model.predict(X)[0]
                classes = list(self.model.classes_)
                if predicted_class in classes:
                    class_idx = classes.index(predicted_class)
                    log_probs = self.model.feature_log_prob_[class_idx]
                    cx       = X.tocsr()
                    nonzero  = cx.indices
                    scores   = [(feature_names[i], float(log_probs[i])) for i in nonzero]
                    scores.sort(key=lambda x: x[1], reverse=True)
                    return scores[:n]
        except Exception:
            pass
        return []

    # ── Inference ─────────────────────────────────────────────────────────────
    @log_execution
    @validate_input
    def predict(self, text: str) -> Review:
        if not self.is_trained:
            raise RuntimeError("Model not trained. Run train.py first.")

        review = Review(raw_text=text)

        # For Sheng models — dictionary + negation + emoji first
        if 'sheng' in self.model_name.lower():
            try:
                from utils.sheng_dict import classify_sheng, is_sheng
                if is_sheng(text, threshold=1):
                    dict_label, dict_conf, explanation = classify_sheng(text)
                    if dict_label and dict_conf >= 0.50:
                        review.preprocessed_text = preprocess_review(text, language='swahili')
                        review.sentiment_label   = dict_label
                        review.confidence        = dict_conf
                        review.top_words         = []
                        review.explanation       = explanation   # #6 confidence explanation
                        return review
            except Exception:
                pass

        # Standard ML classification
        review.preprocessed_text = preprocess_review(text, language=self.language)
        X     = self.vectorizer.transform([review.preprocessed_text])
        label = self.model.predict(X)[0]
        review.sentiment_label = normalise_label(label)

        if hasattr(self.model, 'predict_proba'):
            review.confidence = float(max(self.model.predict_proba(X)[0]))
        else:
            review.confidence = 0.85

        review.top_words   = self.get_top_words(text, n=8)
        review.explanation = {}
        return review

    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts if t.strip()]

    # ── Confidence check (#3) ──────────────────────────────────────────────────
    def is_low_confidence(self, review: Review, threshold: float = 0.60) -> bool:
        """Return True if the model is less than threshold confident."""
        return review.confidence < threshold


# ── Dataset helpers ───────────────────────────────────────────────────────────

class DatasetManager:
    def __init__(self, data_path: str):
        self.data_path = data_path

    def load_all(self, max_rows=10000, text_col='review', label_col='sentiment'):
        import pandas as pd
        df = pd.read_csv(self.data_path, nrows=max_rows)
        df = df.dropna(subset=[text_col, label_col])
        return df[text_col].tolist(), df[label_col].tolist()


# ── Aggregation (recursive) ───────────────────────────────────────────────────

def aggregate_sentiment(review_list: list) -> dict:
    """Recursively compute sentiment distribution.
    Handles both Review objects and (label, confidence) tuples from BERT."""
    if not review_list:
        return {'positive': 0, 'negative': 0, 'neutral': 0}
    head        = review_list[0]
    tail_result = aggregate_sentiment(review_list[1:])
    # Support both Review objects and (label, confidence) tuples
    if isinstance(head, tuple):
        label = head[0] or 'neutral'
    else:
        label = head.sentiment_label or 'neutral'
    tail_result[label] = tail_result.get(label, 0) + 1
    return tail_result


def generate_summary(results: dict, total: int) -> str:
    if total == 0:
        return "No reviews analysed."
    lines = [f"Total Reviews Analysed : {total}"]
    for label in ('positive', 'negative', 'neutral'):
        count = results.get(label, 0)
        lines.append(f"{label.capitalize():<10}: {count:>5}  ({count/total*100:.1f}%)")
    return '\n'.join(lines)


def list_available_models() -> list:
    model_dir = "models"
    if not os.path.exists(model_dir):
        return []
    return [f.replace(".pkl", "") for f in os.listdir(model_dir) if f.endswith(".pkl")]


def load_any_analyzer(model_name: str):
    """
    Load either a BERT or classic (NB/SVM) analyzer by model name.
    Peeks inside the .pkl to decide which type to instantiate.
    Returns the analyzer object, or None if not found.
    """
    pkl_path = os.path.join("models", f"{model_name}.pkl")
    if not os.path.exists(pkl_path):
        return None

    with open(pkl_path, 'rb') as f:
        meta = pickle.load(f)

    # BERT model — metadata dict with type='bert'
    if isinstance(meta, dict) and meta.get("type") == "bert":
        try:
            from train_bert import BERTSentimentAnalyzer
            bert = BERTSentimentAnalyzer(
                base_model = meta["base_model"],
                model_name = model_name,
                language   = meta["language"],
                max_length = meta["max_length"],
            )
            bert.load()
            return bert
        except ImportError:
            return None

    # Classic sklearn model
    alg      = "svm" if "svm" in model_name else "naive_bayes"
    analyzer = SentimentAnalyzer(algorithm=alg, model_name=model_name)
    analyzer.load_model()
    return analyzer