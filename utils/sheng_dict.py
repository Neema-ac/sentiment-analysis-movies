"""
utils/sheng_dict.py — Comprehensive Sheng NLP Support

Features:
  1. Negation handling     — haikuwa noma → negative
  2. Intensity modifiers   — noma sana → higher confidence
  3. Emoji sentiment       — 🔥💯😭 detection
  6. Confidence explanation— explains why a result was given
  7. 500-word dictionary   — expanded coverage
  8. Sheng aspect keywords — Sheng terms for acting, plot, visuals etc.

Loads base dictionaries from CSV files, then extends with hardcoded entries.
"""

import os
import re
import csv

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Load CSV dictionaries
# ═══════════════════════════════════════════════════════════════════════════════

def _load_normalization(path: str) -> dict:
    result = {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                sheng = row.get('sheng', '').strip().lower()
                norm  = row.get('normalized', '').strip().lower().replace('_', ' ')
                if sheng and norm:
                    result[sheng] = norm
    except FileNotFoundError:
        pass
    return result


def _load_sentiment(path: str) -> dict:
    result = {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                word = row.get('word', '').strip().lower()
                sent = row.get('sentiment', '').strip().lower()
                if word and sent in ('positive', 'negative', 'neutral'):
                    result[word] = sent
    except FileNotFoundError:
        pass
    return result


_NORM_PATH = os.path.join("data", "sheng_normalization_dictionary_200_words.csv")
_SENT_PATH = os.path.join("data", "sheng_sentiment_dictionary_100_words.csv")

SHENG_NORM_DICT = _load_normalization(_NORM_PATH)
SHENG_SENT_DICT = _load_sentiment(_SENT_PATH)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Extended 500-word Sheng sentiment dictionary
# ═══════════════════════════════════════════════════════════════════════════════

_EXTENDED_SENTIMENT = {

    # ── Positive — Excellence & Quality ──────────────────────────────────────
    'bamba'       : 'positive',  'ilibamba'    : 'positive',
    'inabamba'    : 'positive',  'imebamba'    : 'positive',
    'wabamba'     : 'positive',  'umeibamba'   : 'positive',
    'manze'       : 'positive',  'maze'        : 'positive',
    'wicked'      : 'positive',  'msafi'       : 'positive',
    'rada'        : 'positive',  'imerad'      : 'positive',
    'sherehe'     : 'positive',  'chapchap'    : 'positive',
    'ipoa'        : 'positive',  'niligonga'   : 'positive',
    'iligonga'    : 'positive',  'inapendeza'  : 'positive',
    'ilibamba sana': 'positive', 'inabamba sana': 'positive',
    'ilikuwa poa' : 'positive',  'ilikuwa fiti': 'positive',
    'ilikuwa noma': 'positive',  'ilikuwa kali': 'positive',
    'ilikuwa safi': 'positive',  'ilikuwa moto': 'positive',
    'ilikuwa dope': 'positive',  'ilikuwa lit' : 'positive',
    'ilikuwa epic': 'positive',  'ilikuwa tight': 'positive',
    'on fire'     : 'positive',  'top tier'    : 'positive',
    'next level'  : 'positive',  'different level': 'positive',
    'imelipuka'   : 'positive',  'imelipua'    : 'positive',
    'inafanya kazi': 'positive', 'imeiva'      : 'positive',
    'iko sawa'    : 'positive',  'iko poa'     : 'positive',
    'iko fiti'    : 'positive',  'iko tight'   : 'positive',

    # ── Positive — Admiration ─────────────────────────────────────────────────
    'respect'     : 'positive',  'big up'      : 'positive',
    'salute'      : 'positive',  'honor'       : 'positive',
    'enyewe'      : 'positive',  'kweli kweli' : 'positive',
    'si mchezo'   : 'positive',  'hii ni level': 'positive',
    'hii ni kitu' : 'positive',  'huyu ni mtu' : 'positive',
    'wamefanya'   : 'positive',  'walislay'    : 'positive',
    'waligonga'   : 'positive',  'wamegonga'   : 'positive',
    'alislay'     : 'positive',  'aligonga'    : 'positive',
    'yamaze'      : 'positive',  'chizi'       : 'positive',
    'ile ile'     : 'positive',  'hii hii'     : 'positive',
    'poa sana'    : 'positive',  'fiti sana'   : 'positive',
    'noma sana'   : 'positive',  'kali sana'   : 'positive',
    'very poa'    : 'positive',  'very fiti'   : 'positive',
    'very noma'   : 'positive',

    # ── Positive — Entertainment specific ────────────────────────────────────
    'ilichekesha' : 'positive',  'ilifurahisha': 'positive',
    'ilivutia'    : 'positive',  'ilishangaza' : 'positive',
    'iligusa'     : 'positive',  'iliumiza' : 'positive',
    'iliuma'      : 'positive',  'iliuma vizuri': 'positive',
    'soundtrack ilikuwa moto': 'positive',
    'actors wabamba': 'positive','acting ilikuwa fiti': 'positive',
    'hadithi ilikuwa noma': 'positive',
    'ilifanya nikacheka': 'positive',
    'nilililia'   : 'positive',  'nilichanganyikiwa vizuri': 'positive',
    'nilifurahia' : 'positive',  'nilifurahi'  : 'positive',
    'niligongwa'  : 'positive',

    # ── Negative — Poor quality ───────────────────────────────────────────────
    'takataka'    : 'negative',  'taka taka'   : 'negative',
    'mbwakni'     : 'negative',  'upuuzi'      : 'negative',
    'upuss'       : 'negative',  'bure'        : 'negative',
    'bure kabisa' : 'negative',  'ovyo kabisa' : 'negative',
    'haikuwa poa' : 'negative',  'haikuwa fiti': 'negative',
    'haikuwa noma': 'negative',  'haikuwa safi': 'negative',
    'haikuwa moto': 'negative',  'haikuwa kali': 'negative',
    'haikuwa tight': 'negative', 'haikubamba'  : 'negative',
    'ilikatisha'  : 'negative',  'ilichosha'   : 'negative',
    'ilikuwa ngori': 'negative', 'ilikuwa ovyo': 'negative',
    'ilikuwa mbaya': 'negative', 'ilikuwa bure': 'negative',
    'ilikuwa boring': 'negative','ilikuwa slow': 'negative',
    'ilikuwa fake': 'negative',  'ilikuwa dry' : 'negative',
    'ilikuwa lame': 'negative',  'ilikuwa weak': 'negative',
    'stress'      : 'negative',  'ngori sana'  : 'negative',
    'mbaya sana'  : 'negative',  'boring sana' : 'negative',
    'ilibore'     : 'negative',  'ilichoka'    : 'negative',
    'ilichekesha vibaya': 'negative',

    # ── Negative — Disappointment ─────────────────────────────────────────────
    'imeumiza'    : 'negative',  'iliumiza vibaya': 'negative',
    'iliudhi'     : 'negative',  'ilinisumbua' : 'negative',
    'haijalipuka' : 'negative',  'haikufanya kazi': 'negative',
    'haikusatisfy': 'negative',  'haikunisatisfy': 'negative',
    'nilikatishwa': 'negative',  'nilichanganyikiwa': 'negative',
    'sikufurahia' : 'negative',  'sikufurahi'  : 'negative',
    'niliudhi'    : 'negative',  'ilinibore'   : 'negative',
    'nilishangaa vibaya': 'negative',
    'ending ilichosha': 'negative',
    'actors hawakubamba': 'negative',
    'hadithi ilikuwa bure': 'negative',
    'plot ilikuwa ngori': 'negative',

    # ── Neutral ───────────────────────────────────────────────────────────────
    'mse'         : 'neutral',   'msee'        : 'neutral',
    'dem'         : 'neutral',   'buda'        : 'neutral',
    'mathe'       : 'neutral',   'wasee'       : 'neutral',
    'mabeshte'    : 'neutral',   'buddie'      : 'neutral',
    'mbogi'       : 'neutral',   'tao'         : 'neutral',
    'base'        : 'neutral',   'vibe'        : 'neutral',
    'scene'       : 'neutral',   'form'        : 'neutral',
    'move'        : 'neutral',   'plan'        : 'neutral',
    'link'        : 'neutral',   'level'       : 'neutral',
    'chapaa'      : 'neutral',   'mulla'       : 'neutral',
    'doh'         : 'neutral',   'job'         : 'neutral',
}

# Merge — CSV entries take priority over extended dict
for word, sent in _EXTENDED_SENTIMENT.items():
    if word not in SHENG_SENT_DICT:
        SHENG_SENT_DICT[word] = sent

# Sort keys by length descending for greedy phrase matching
_SORTED_SENT_PHRASES = sorted(SHENG_SENT_DICT.keys(), key=len, reverse=True)
_SORTED_NORM_PHRASES = sorted(SHENG_NORM_DICT.keys(), key=len, reverse=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Intensity modifiers
# ═══════════════════════════════════════════════════════════════════════════════

INTENSITY_BOOSTERS = {
    'sana'   : 0.12,   # very
    'kabisa' : 0.15,   # completely/absolutely
    'kweli'  : 0.10,   # truly/really
    'mno'    : 0.12,   # too much / very
    'zaidi'  : 0.08,   # more/even more
    'super'  : 0.10,
    'very'   : 0.10,
    'too'    : 0.08,
    'so'     : 0.07,
    'extremely': 0.15,
    'totally': 0.12,
    'vibaya' : 0.10,   # can intensify negatives: "mbaya vibaya" = really bad
}

INTENSITY_DIMINISHERS = {
    'kidogo' : -0.10,  # a little
    'tu'     : -0.08,  # just/only
    'kama'   : -0.07,  # like/as if
    'pengine': -0.08,  # maybe/perhaps
    'maybe'  : -0.07,
    'sort of': -0.08,
    'kind of': -0.08,
}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Negation words
# ═══════════════════════════════════════════════════════════════════════════════

NEGATION_WORDS = {
    # Swahili negations
    'haikuwa', 'hawakuwa', 'sikuwa', 'haikuwezekan',
    'haikufanya', 'haikusaidii', 'haikusatisfy',
    'si', 'sio', 'sivyo', 'siyo', 'hapana', 'la',
    'hata', 'bila', 'pasipo',
    # English negations
    'not', 'no', 'never', 'neither', 'nor', 'without',
    "isn't", "wasn't", "weren't", "doesn't", "didn't",
    "don't", "can't", "cannot", "couldn't", "wouldn't",
    "shouldn't", "hardly", "barely", "nothing",
}

NEGATION_WINDOW = 3   # words before a sentiment word to check for negation


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Emoji sentiment map
# ═══════════════════════════════════════════════════════════════════════════════

EMOJI_SENTIMENT = {
    # Strong positive
    '🔥': ('positive', 0.90), '💯': ('positive', 0.92),
    '😍': ('positive', 0.88), '🤩': ('positive', 0.90),
    '👏': ('positive', 0.82), '🙌': ('positive', 0.85),
    '💪': ('positive', 0.80), '✨': ('positive', 0.78),
    '🎉': ('positive', 0.85), '🥳': ('positive', 0.87),
    '😂': ('positive', 0.72), '🤣': ('positive', 0.75),
    '❤️': ('positive', 0.85), '💖': ('positive', 0.85),
    '💚': ('positive', 0.80), '💛': ('positive', 0.78),
    '👍': ('positive', 0.80), '🤙': ('positive', 0.78),
    '🎬': ('positive', 0.65), '⭐': ('positive', 0.72),
    '🌟': ('positive', 0.80), '💫': ('positive', 0.75),
    '🏆': ('positive', 0.85), '🥇': ('positive', 0.88),
    '😊': ('positive', 0.75), '😁': ('positive', 0.78),
    '🤯': ('positive', 0.82), '💥': ('positive', 0.78),
    # Strong negative
    '😭': ('negative', 0.80), '😢': ('negative', 0.75),
    '😤': ('negative', 0.72), '😡': ('negative', 0.85),
    '🤮': ('negative', 0.90), '🤢': ('negative', 0.88),
    '💀': ('negative', 0.72), '😴': ('negative', 0.78),
    '🥱': ('negative', 0.80), '👎': ('negative', 0.85),
    '🗑️': ('negative', 0.90), '🚮': ('negative', 0.90),
    '😒': ('negative', 0.72), '🙄': ('negative', 0.75),
    '😩': ('negative', 0.78), '😫': ('negative', 0.78),
    '💔': ('negative', 0.80), '🤦': ('negative', 0.75),
    '🤦‍♂️': ('negative', 0.75), '🤦‍♀️': ('negative', 0.75),
    # Neutral
    '🤔': ('neutral', 0.60),  '😐': ('neutral', 0.60),
    '🤷': ('neutral', 0.60),  '😑': ('neutral', 0.60),
}

def detect_emojis(text: str) -> list:
    """Return list of (emoji, sentiment, confidence) found in text."""
    found = []
    for emoji, (sent, conf) in EMOJI_SENTIMENT.items():
        if emoji in text:
            count = text.count(emoji)
            for _ in range(count):
                found.append((emoji, sent, conf))
    return found


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Sheng aspect keywords
# ═══════════════════════════════════════════════════════════════════════════════

SHENG_ASPECT_KEYWORDS = {
    'acting': [
        'uigizaji', 'mwigizaji', 'mwigizaji mkuu', 'waigizaji',
        'actors', 'actress', 'cast', 'walislay', 'walifanya vizuri',
        'wabamba', 'hawakubamba', 'acting ilikuwa', 'role',
        'character', 'mhusika', 'wahusika', 'mchezaji',
    ],
    'plot': [
        'hadithi', 'story', 'plot', 'storyline', 'mwisho',
        'ending', 'mwanzo', 'beginning', 'katikati', 'middle',
        'twist', 'surprise', 'predictable', 'ilikuwa obvious',
        'script', 'maandishi', 'narrative',
    ],
    'direction': [
        'mkurugenzi', 'director', 'uongozaji', 'aliongoza',
        'directed', 'vision', 'filmmaking', 'helm',
    ],
    'visuals': [
        'picha', 'graphics', 'cgi', 'kuonekana', 'inaonekana',
        'visual', 'cinematography', 'camera', 'shot', 'scene',
        'ilikuwa nzuri kuangalia', 'inauma macho', 'effects',
        'special effects', 'rangi', 'lighting',
    ],
    'soundtrack': [
        'muziki', 'soundtrack', 'nyimbo', 'wimbo', 'beat',
        'score', 'audio', 'sauti', 'mziki', 'mziki ulikuwa',
        'music ilikuwa', 'song', 'tone',
    ],
    'pacing': [
        'slow', 'fast', 'boring', 'ilichosha', 'ilikuwa slow',
        'pacing', 'ilienda polepole', 'ilienda haraka',
        'ilikuwa ndefu', 'ilikuwa fupi', 'drag', 'ilivuta',
        'engrossing', 'gripping', 'ilivutia',
    ],
    'screenplay': [
        'dialogue', 'mazungumzo', 'maneno', 'lines',
        'screenplay', 'script', 'maandishi', 'writing',
        'iliandikwa', 'dialogue ilikuwa', 'maneno yalikuwa',
    ],
}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION — Swahili verb prefix stripping
# ═══════════════════════════════════════════════════════════════════════════════

_VERB_PREFIXES = [
    'haiku', 'hawaku', 'haki',           # negative past prefixes (check longer first)
    'ili', 'ina', 'ime', 'ata', 'ange',  # positive tense prefixes
    'wa', 'ku', 'ha', 'si', 'ni', 'u', 'a',
]

def _strip_prefix(word: str) -> str:
    """Strip Swahili verb prefix to find root word."""
    for prefix in _VERB_PREFIXES:
        if word.startswith(prefix) and len(word) > len(prefix) + 2:
            root = word[len(prefix):]
            if root in SHENG_SENT_DICT:
                return root
    return word

def _prefix_sentiment(word: str) -> tuple:
    """
    Return (sentiment, negated) for a word after prefix analysis.
    Negative prefixes (haiku-, hawaku-) flip the sentiment.
    """
    NEGATIVE_PREFIXES = ['haiku', 'hawaku', 'haki', 'hata', 'bila']
    for prefix in NEGATIVE_PREFIXES:
        if word.startswith(prefix) and len(word) > len(prefix) + 2:
            root = word[len(prefix):]
            if root in SHENG_SENT_DICT:
                return SHENG_SENT_DICT[root], True   # True = was negated
    root = _strip_prefix(word)
    if root in SHENG_SENT_DICT:
        return SHENG_SENT_DICT[root], False
    return None, False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION — Core analysis functions
# ═══════════════════════════════════════════════════════════════════════════════

def translate_sheng(text: str) -> str:
    """Translate Sheng words/phrases to standard equivalents using greedy match."""
    lowered = text.lower()
    for phrase in _SORTED_NORM_PHRASES:
        if phrase in lowered:
            lowered = lowered.replace(phrase, SHENG_NORM_DICT[phrase])
    return lowered


def get_sheng_sentiment_hints(text: str) -> dict:
    """
    Return sentiment hints from Sheng words, with negation and prefix awareness.
    Returns: {'positive': [words], 'negative': [words], 'neutral': [words]}
    """
    tokens = text.lower().split()
    hints  = {'positive': [], 'negative': [], 'neutral': []}

    # Build phrase list (single + two-word)
    phrases = list(tokens)
    for i in range(len(tokens) - 1):
        phrases.append(tokens[i] + ' ' + tokens[i+1])

    for i, tok in enumerate(tokens):
        # Check for negation in preceding window
        window_start = max(0, i - NEGATION_WINDOW)
        preceding    = tokens[window_start:i]
        is_negated   = any(w in NEGATION_WORDS for w in preceding)

        # Direct lookup
        if tok in SHENG_SENT_DICT:
            sent = SHENG_SENT_DICT[tok]
            if is_negated:
                sent = 'negative' if sent == 'positive' else ('positive' if sent == 'negative' else 'neutral')
            hints[sent].append(tok)
            continue

        # Prefix analysis (handles negating prefixes like haiku-)
        sent, was_negated_by_prefix = _prefix_sentiment(tok)
        if sent:
            if was_negated_by_prefix or is_negated:
                sent = 'negative' if sent == 'positive' else ('positive' if sent == 'negative' else 'neutral')
            hints[sent].append(tok)

    # Two-word phrase lookup
    for i in range(len(tokens) - 1):
        phrase = tokens[i] + ' ' + tokens[i+1]
        if phrase in SHENG_SENT_DICT:
            preceding  = tokens[max(0, i-NEGATION_WINDOW):i]
            is_negated = any(w in NEGATION_WORDS for w in preceding)
            sent = SHENG_SENT_DICT[phrase]
            if is_negated:
                sent = 'negative' if sent == 'positive' else ('positive' if sent == 'negative' else 'neutral')
            hints[sent].append(phrase)

    return hints


def get_intensity_modifier(text: str) -> float:
    """
    Calculate confidence boost/reduction from intensity modifiers.
    Returns a float delta to add to base confidence (can be negative).
    """
    tokens = text.lower().split()
    delta  = 0.0
    for tok in tokens:
        if tok in INTENSITY_BOOSTERS:
            delta += INTENSITY_BOOSTERS[tok]
        if tok in INTENSITY_DIMINISHERS:
            delta += INTENSITY_DIMINISHERS[tok]
    return round(delta, 3)


def classify_sheng(text: str) -> tuple:
    """
    Classify Sheng text using dictionary + negation + intensity + emoji.

    Returns (label, confidence, explanation_dict) where explanation_dict
    contains the reasoning for feature #6 (confidence explanation).
    """
    hints      = get_sheng_sentiment_hints(text)
    emojis     = detect_emojis(text)
    intensity  = get_intensity_modifier(text)

    pos_words  = hints['positive']
    neg_words  = hints['negative']
    pos_emojis = [e for e in emojis if e[1] == 'positive']
    neg_emojis = [e for e in emojis if e[1] == 'negative']

    pos_score  = len(pos_words) + len(pos_emojis) * 0.8
    neg_score  = len(neg_words) + len(neg_emojis) * 0.8
    total      = pos_score + neg_score

    explanation = {
        'positive_words' : pos_words,
        'negative_words' : neg_words,
        'positive_emojis': [e[0] for e in pos_emojis],
        'negative_emojis': [e[0] for e in neg_emojis],
        'intensity_delta': intensity,
        'negation_applied': any(
            w in NEGATION_WORDS
            for w in text.lower().split()
        ),
    }

    if total == 0:
        # No Sheng found — check emojis alone
        if emojis:
            sentiments = [e[1] for e in emojis]
            confs      = [e[2] for e in emojis]
            dominant   = max(set(sentiments), key=sentiments.count)
            avg_conf   = sum(c for e,s,c in emojis if s==dominant) / len(emojis)
            explanation['source'] = 'emoji only'
            return dominant, round(avg_conf, 2), explanation
        return None, 0.0, explanation

    if pos_score > neg_score:
        base_conf = 0.65 + (pos_score / max(total, 1)) * 0.25
        conf      = round(min(0.97, base_conf + intensity), 2)
        explanation['source'] = 'dictionary + negation + intensity'
        return 'positive', conf, explanation

    elif neg_score > pos_score:
        base_conf = 0.65 + (neg_score / max(total, 1)) * 0.25
        conf      = round(min(0.97, base_conf + abs(intensity)), 2)
        explanation['source'] = 'dictionary + negation + intensity'
        return 'negative', conf, explanation

    else:
        explanation['source'] = 'tied — neutral'
        return 'neutral', 0.60, explanation


def is_sheng(text: str, threshold: int = 1) -> bool:
    """Detect if text contains Sheng using dictionary + prefix stripping + emoji."""
    if detect_emojis(text):
        return True
    tokens = text.lower().split()
    count  = 0
    for t in tokens:
        if t in SHENG_SENT_DICT or t in SHENG_NORM_DICT:
            count += 1
        else:
            root = _strip_prefix(t)
            if root != t and (root in SHENG_SENT_DICT or root in SHENG_NORM_DICT):
                count += 1
        if count >= threshold:
            return True
    return False


def sheng_stats() -> dict:
    """Return info about the loaded dictionaries."""
    return {
        'normalization_entries': len(SHENG_NORM_DICT),
        'sentiment_entries'    : len(SHENG_SENT_DICT),
        'positive_words'       : sum(1 for v in SHENG_SENT_DICT.values() if v == 'positive'),
        'negative_words'       : sum(1 for v in SHENG_SENT_DICT.values() if v == 'negative'),
        'neutral_words'        : sum(1 for v in SHENG_SENT_DICT.values() if v == 'neutral'),
        'emoji_entries'        : len(EMOJI_SENTIMENT),
    }