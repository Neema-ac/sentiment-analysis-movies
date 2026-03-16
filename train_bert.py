"""
train_bert.py — Fine-tune BERT for sentiment analysis (#9)

Supports:
  - bert-base-uncased        (English — IMDB)
  - Davlan/afro-xlmr-mini    (Swahili — lightweight, runs on CPU too)
  - xlm-roberta-base         (Multilingual — English + Swahili together)

Install dependencies first:
    pip install transformers torch datasets scikit-learn

Run:
    python train_bert.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from utils.preprocessor import normalise_label

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_TO_TRAIN = [
    {
        "name"        : "bert_imdb",
        "base_model"  : "bert-base-uncased",
        "data_path"   : "data/IMDB Dataset.csv",
        "text_col"    : "review",
        "label_col"   : "sentiment",
        "max_rows"    : 1000,       # reduced for CPU speed
        "max_length"  : 64,         # shorter sequences = much faster
        "epochs"      : 1,
        "batch_size"  : 32,         # larger batch = fewer steps
        "language"    : "english",
    },
    {
        "name"        : "bert_swahili",
        "base_model"  : "Davlan/afro-xlmr-mini",   # lightweight African language model
        "data_path"   : "data/swahili.csv",
        "text_col"    : "text",
        "label_col"   : "labels",
        "max_rows"    : 1000,
        "max_length"  : 64,
        "epochs"      : 1,
        "batch_size"  : 32,
        "language"    : "swahili",
    },
    {
        "name"        : "bert_swahili_twitter",
        "base_model"  : "Davlan/afro-xlmr-mini",
        "data_path"   : "data/swahili-twitter-sentiment-analysis.csv",
        "text_col"    : "Tweets",
        "label_col"   : "Labels",
        "max_rows"    : 1000,
        "max_length"  : 64,
        "epochs"      : 1,
        "batch_size"  : 32,
        "language"    : "swahili",
    },
]

MODEL_DIR = "models"


# ── BERT Analyzer class ───────────────────────────────────────────────────────

class BERTSentimentAnalyzer:
    """
    Fine-tunes a HuggingFace transformer model for sentiment classification.
    Saved as a .pkl wrapper alongside the model directory.
    """

    def __init__(self, base_model: str, model_name: str,
                 language: str = "english", max_length: int = 128):
        self.base_model  = base_model
        self.model_name  = model_name
        self.language    = language
        self.max_length  = max_length
        self.model       = None
        self.tokenizer   = None
        self.label2id    = {}
        self.id2label    = {}
        self.is_trained  = False
        os.makedirs(MODEL_DIR, exist_ok=True)

    def _encode(self, texts: list, labels_encoded: list, batch_size: int = 32):
        """Tokenise texts and return a PyTorch Dataset."""
        import torch
        from torch.utils.data import Dataset

        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        class SentimentDataset(Dataset):
            def __init__(self, enc, lbs):
                self.encodings = enc
                self.labels    = lbs
            def __len__(self):
                return len(self.labels)
            def __getitem__(self, idx):
                item = {k: v[idx] for k, v in self.encodings.items()}
                item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
                return item

        return SentimentDataset(encodings, labels_encoded)

    def train(self, texts: list, labels_raw: list,
              epochs: int = 2, batch_size: int = 16) -> dict:
        """Fine-tune the transformer model."""
        import torch
        from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                                   TrainingArguments, Trainer)

        # Normalise and encode labels
        labels_norm = [normalise_label(l) for l in labels_raw]
        unique_labels = sorted(set(labels_norm))
        self.label2id = {l: i for i, l in enumerate(unique_labels)}
        self.id2label = {i: l for l, i in self.label2id.items()}
        labels_enc = [self.label2id[l] for l in labels_norm]

        print(f"  Labels  : {unique_labels}")
        print(f"  Loading tokenizer: {self.base_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)

        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels_enc, test_size=0.2, random_state=42
        )

        train_dataset = self._encode(X_train, y_train)
        test_dataset  = self._encode(X_test,  y_test)

        print(f"  Loading model: {self.base_model}")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model,
            num_labels=len(unique_labels),
            id2label=self.id2label,
            label2id=self.label2id,
        )

        # Use GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Device  : {device.upper()}")

        save_path = os.path.join(MODEL_DIR, f"{self.model_name}_hf")

        training_args = TrainingArguments(
            output_dir                  = save_path,
            num_train_epochs            = epochs,
            per_device_train_batch_size = batch_size,
            per_device_eval_batch_size  = batch_size,
            eval_strategy               = "epoch",
            save_strategy               = "epoch",
            load_best_model_at_end      = True,
            logging_steps               = 50,
            report_to                   = "none",
            fp16                        = False,        # safe default for CPU
        )

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return {"accuracy": accuracy_score(labels, preds)}

        trainer = Trainer(
            model           = self.model,
            args            = training_args,
            train_dataset   = train_dataset,
            eval_dataset    = test_dataset,
            compute_metrics = compute_metrics,
        )

        print(f"  Training for {epochs} epoch(s)…")
        trainer.train()

        # Evaluate
        preds_out  = trainer.predict(test_dataset)
        y_pred     = np.argmax(preds_out.predictions, axis=-1)
        y_true     = preds_out.label_ids
        accuracy   = accuracy_score(y_true, y_pred)
        report     = classification_report(
            y_true, y_pred,
            target_names=[self.id2label[i] for i in sorted(self.id2label)],
            output_dict=True
        )

        self.is_trained = True
        return {"accuracy": accuracy, "report": report}

    def save(self):
        """Save the HuggingFace model + a metadata pickle."""
        hf_path  = os.path.join(MODEL_DIR, f"{self.model_name}_hf")
        pkl_path = os.path.join(MODEL_DIR, f"{self.model_name}.pkl")

        # Save HF model and tokenizer
        self.model.save_pretrained(hf_path)
        self.tokenizer.save_pretrained(hf_path)

        # Save metadata (label map, language, paths)
        meta = {
            "model_name" : self.model_name,
            "base_model" : self.base_model,
            "language"   : self.language,
            "max_length" : self.max_length,
            "label2id"   : self.label2id,
            "id2label"   : self.id2label,
            "hf_path"    : hf_path,
            "type"       : "bert",
        }
        with open(pkl_path, 'wb') as f:
            pickle.dump(meta, f)
        print(f"  💾 HF model saved to : {hf_path}/")
        print(f"  💾 Metadata saved to : {pkl_path}")

    def load(self) -> bool:
        """Load a saved BERT model from disk."""
        pkl_path = os.path.join(MODEL_DIR, f"{self.model_name}.pkl")
        if not os.path.exists(pkl_path):
            return False
        with open(pkl_path, 'rb') as f:
            meta = pickle.load(f)
        if meta.get("type") != "bert":
            return False

        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.tokenizer  = AutoTokenizer.from_pretrained(meta["hf_path"])
        self.model      = AutoModelForSequenceClassification.from_pretrained(meta["hf_path"])
        self.label2id   = meta["label2id"]
        self.id2label   = meta["id2label"]
        self.language   = meta["language"]
        self.max_length = meta["max_length"]
        self.is_trained = True
        return True

    def predict(self, text: str):
        """
        Predict sentiment for a single text.
        Returns a Review object (same interface as SentimentAnalyzer).
        """
        import torch
        from utils.model import Review
        self.model.eval()
        inputs = self.tokenizer(
            text, truncation=True, padding=True,
            max_length=self.max_length, return_tensors="pt"
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs      = torch.softmax(logits, dim=-1)[0]
        class_idx  = torch.argmax(probs).item()
        label      = self.id2label[class_idx]

        review = Review(raw_text=text, source='bert')
        review.sentiment_label   = normalise_label(label)
        review.confidence        = float(probs[class_idx])
        review.preprocessed_text = text
        review.top_words         = []
        return review

    def predict_batch(self, texts: list) -> list:
        """Predict for a list of texts. Returns list of Review objects."""
        return [self.predict(t) for t in texts if t.strip()]

    def is_low_confidence(self, review, threshold: float = 0.60) -> bool:
        return review.confidence < threshold


# ── Training runner ───────────────────────────────────────────────────────────

def run_training(config: dict):
    print(f"\n{'='*60}")
    print(f"  BERT Training — {config['name']}")
    print(f"  Base model : {config['base_model']}")
    print(f"{'='*60}")

    # Load data
    try:
        df = pd.read_csv(config['data_path'], nrows=config['max_rows'])
    except FileNotFoundError:
        print(f"  ❌ File not found: {config['data_path']} — skipping.")
        return

    df = df.dropna(subset=[config['text_col'], config['label_col']])
    texts  = df[config['text_col']].astype(str).tolist()
    labels = df[config['label_col']].astype(str).tolist()
    print(f"  Samples  : {len(texts)}")

    # Train
    analyzer = BERTSentimentAnalyzer(
        base_model = config['base_model'],
        model_name = config['name'],
        language   = config['language'],
        max_length = config['max_length'],
    )
    metrics = analyzer.train(
        texts, labels,
        epochs     = config['epochs'],
        batch_size = config['batch_size'],
    )
    analyzer.save()
    print(f"  ✅ Accuracy : {metrics['accuracy']*100:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Check dependencies
    try:
        import torch
        import transformers
        print(f"✅ PyTorch     {torch.__version__}")
        print(f"✅ Transformers {transformers.__version__}")
        import torch
        print(f"✅ GPU available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Run:  pip install transformers torch datasets")
        exit(1)

    os.makedirs(MODEL_DIR, exist_ok=True)

    for cfg in MODELS_TO_TRAIN:
        run_training(cfg)

    print("\n✅ BERT training complete!")
    print("   BERT models now appear in the CineScope sidebar alongside")
    print("   the Naive Bayes and SVM models.")
    print("\nRun:  streamlit run app.py\n")