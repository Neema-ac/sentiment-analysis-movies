import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

_ENGLISH_STOPWORDS = set(stopwords.words('english'))

# Swahili stopwords – common high-frequency function words
_SWAHILI_STOPWORDS = {
    'na', 'ya', 'wa', 'ni', 'kwa', 'la', 'za', 'katika', 'hii', 'hiyo',
    'hilo', 'hizo', 'hivyo', 'pia', 'au', 'lakini', 'kama', 'sana', 'tu',
    'yake', 'wake', 'zake', 'lake', 'nao', 'naye', 'nalo', 'nayo',
    'ambayo', 'ambao', 'ambaye', 'ambalo', 'ambavyo', 'kuwa', 'kwamba',
    'ili', 'ingawa', 'hata', 'bali', 'ama', 'pamoja', 'kabla', 'baada',
    'juu', 'chini', 'ndani', 'nje', 'karibu', 'mbali', 'sasa', 'bado',
    'tayari', 'tena', 'zaidi', 'kidogo', 'kabisa', 'kila', 'wote',
    'yote', 'zote', 'lote', 'mote', 'watu', 'mtu', 'jambo', 'mambo',
    'alikuwa', 'ilikuwa', 'walikuwa', 'nilikuwa', 'ulikuwa',
}

stemmer = PorterStemmer()

# ── Label normalisation map ────────────────────────────────────────────────────
# Maps every known raw label variant → one of: 'positive' | 'negative' | 'neutral'
LABEL_MAP = {
    # English
    'positive': 'positive', 'pos': 'positive', '1': 'positive',
    'negative': 'negative', 'neg': 'negative', '0': 'negative',
    'neutral':  'neutral',  'neu': 'neutral',   '2': 'neutral',
    # Swahili
    'chanya':   'positive',   # positive in Swahili
    'hasi':     'negative',   # negative in Swahili
    'wastani':  'neutral',    # neutral in Swahili
    # Numeric strings with spaces
    ' 1': 'positive', ' 0': 'negative', ' 2': 'neutral',
}

def normalise_label(raw: str) -> str:
    """Convert any raw label string to positive / negative / neutral."""
    key = str(raw).strip().lower()
    return LABEL_MAP.get(key, key)   # fall back to the raw value if unknown


# ── Text preprocessing ─────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[^a-zA-ZÀ-ÿ\s]', '', text)
    return text.strip()


def normalize_text(text: str) -> str:
    return ' '.join(text.lower().split())


def remove_stopwords(tokens: list, language: str = 'english') -> list:
    stop = _SWAHILI_STOPWORDS if language == 'swahili' else _ENGLISH_STOPWORDS
    return [t for t in tokens if t not in stop]


def stem_tokens(tokens: list) -> list:
    return [stemmer.stem(t) for t in tokens]


def preprocess_review(text: str,
                      use_stemming: bool = False,
                      language: str = 'english') -> str:
    """Clean → translate Sheng → normalise → tokenise → remove stopwords → (optional stem)."""
    # Translate Sheng words before any other processing
    if language == 'swahili':
        try:
            from utils.sheng_dict import translate_sheng
            text = translate_sheng(text)
        except Exception:
            pass

    text   = clean_text(text)
    text   = normalize_text(text)
    tokens = text.split()
    tokens = remove_stopwords(tokens, language=language)
    if use_stemming and language == 'english':
        tokens = stem_tokens(tokens)
    return ' '.join(tokens)


def load_reviews_from_file(filepath: str, batch_size: int = 64,
                           text_col: str = 'review',
                           label_col: str = 'sentiment'):
    """Generator – yields (text, label) tuples one batch at a time."""
    import csv
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        batch  = []
        for row in reader:
            text  = row.get(text_col,  '').strip()
            label = row.get(label_col, '').strip()
            if text and label:
                batch.append((text, normalise_label(label)))
            if len(batch) == batch_size:
                yield from batch
                batch = []
        if batch:
            yield from batch