"""
utils/aspects.py — Aspect-level sentiment analysis (#5)

Detects sentiment towards specific film aspects:
acting, plot, direction, visuals, soundtrack, pacing, screenplay, ending
"""

import re
from utils.preprocessor import clean_text, normalize_text

# ── Aspect keyword map ────────────────────────────────────────────────────────
ASPECT_KEYWORDS = {
    'acting': [
        'act', 'acting', 'actor', 'actress', 'performance', 'cast', 'casting',
        'character', 'role', 'portray', 'convincing', 'believable', 'chemistry',
        'uigizaji', 'mwigizaji'                         # Swahili
    ],
    'plot': [
        'plot', 'story', 'storyline', 'narrative', 'tale', 'script', 'twist',
        'ending', 'beginning', 'middle', 'predictable', 'surprise', 'hadithi'
    ],
    'direction': [
        'direct', 'director', 'directed', 'filmmaking', 'vision', 'helm',
        'mkurugenzi'
    ],
    'visuals': [
        'visual', 'cinematograph', 'camera', 'shot', 'scene', 'look', 'beautiful',
        'stunning', 'gorgeous', 'ugly', 'cgi', 'effect', 'special effect',
        'picha', 'kuonekana'
    ],
    'soundtrack': [
        'music', 'soundtrack', 'score', 'song', 'audio', 'sound', 'noise',
        'melody', 'tune', 'composer', 'muziki', 'sauti'
    ],
    'pacing': [
        'pac', 'slow', 'fast', 'drag', 'rush', 'boring', 'engag', 'flow',
        'rhythm', 'length', 'long', 'short', 'overly'
    ],
    'screenplay': [
        'screenplay', 'dialogue', 'dialog', 'writing', 'written', 'writer',
        'line', 'word', 'speech', 'monologue', 'conversation', 'maandishi'
    ],
}

# ── Sentiment lexicon ─────────────────────────────────────────────────────────
POSITIVE_WORDS = {
    'good','great','excellent','outstanding','superb','brilliant','amazing',
    'wonderful','fantastic','terrific','perfect','beautiful','stunning','loved',
    'enjoyable','entertaining','gripping','compelling','powerful','touching',
    'moving','impressive','memorable','breathtaking','masterpiece','incredible',
    'nzuri','bora','vizuri','kupendeza','ajabu',                 # Swahili positives
}

NEGATIVE_WORDS = {
    'bad','terrible','awful','horrible','boring','dull','slow','weak','poor',
    'disappointing','disappoints','waste','predictable','shallow','flat','bland',
    'mediocre','forgettable','ridiculous','stupid','nonsense','confusing',
    'unbearable','wooden','forced','rushed','mess','failure','worst',
    'mbaya','vibaya','takataka','bure','kuchosha',               # Swahili negatives
}

NEGATION_WORDS = {'not','no','never','neither','nor','hardly','barely','without',
                  'isn\'t','wasn\'t','weren\'t','doesn\'t','didn\'t','don\'t',
                  'couldn\'t','wouldn\'t','shouldn\'t','can\'t','cannot','sio','si'}


def _window_sentiment(tokens: list, center: int, window: int = 5) -> str:
    """
    Score sentiment in a ±window around a token index.
    Returns 'positive', 'negative', or 'neutral'.
    """
    start = max(0, center - window)
    end   = min(len(tokens), center + window + 1)
    window_tokens = tokens[start:end]

    pos_score = neg_score = 0
    negated   = False

    for i, tok in enumerate(window_tokens):
        if tok in NEGATION_WORDS:
            negated = True
            continue
        if tok in POSITIVE_WORDS:
            if negated:
                neg_score += 1
            else:
                pos_score += 1
            negated = False
        elif tok in NEGATIVE_WORDS:
            if negated:
                pos_score += 1
            else:
                neg_score += 1
            negated = False

    if pos_score > neg_score:
        return 'positive'
    if neg_score > pos_score:
        return 'negative'
    return 'neutral'


def analyse_aspects(text: str) -> dict:
    """
    Detect sentiment for each film aspect found in the text.

    Returns dict: {aspect_name: {'sentiment': str, 'mentions': int}}
    Only returns aspects that are actually mentioned in the text.
    """
    cleaned = normalize_text(clean_text(text))
    tokens  = cleaned.split()
    results = {}

    for aspect, keywords in ASPECT_KEYWORDS.items():
        mention_indices = []
        for i, tok in enumerate(tokens):
            for kw in keywords:
                if tok.startswith(kw):
                    mention_indices.append(i)
                    break

        # Merge Sheng aspect keywords
        try:
            from utils.sheng_dict import SHENG_ASPECT_KEYWORDS
            for aspect, kws in SHENG_ASPECT_KEYWORDS.items():
                if aspect in ASPECT_KEYWORDS:
                    ASPECT_KEYWORDS[aspect] = list(set(ASPECT_KEYWORDS[aspect] + kws))
        except Exception:
            pass


            continue

        # Aggregate sentiment across all mentions of this aspect
        sentiments = [_window_sentiment(tokens, idx) for idx in mention_indices]
        pos = sentiments.count('positive')
        neg = sentiments.count('negative')

        if pos > neg:
            final = 'positive'
        elif neg > pos:
            final = 'negative'
        else:
            final = 'neutral'

        results[aspect] = {
            'sentiment': final,
            'mentions':  len(mention_indices),
        }

    return results


def format_aspects(aspects: dict) -> str:
    """Format aspect results as a readable string."""
    if not aspects:
        return "No specific aspects detected in this review."
    lines = []
    for aspect, data in aspects.items():
        emoji = '✅' if data['sentiment'] == 'positive' else ('❌' if data['sentiment'] == 'negative' else '➖')
        lines.append(f"{emoji} {aspect.capitalize():<14} {data['sentiment'].upper()}")
    return '\n'.join(lines)