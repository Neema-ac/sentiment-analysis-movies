"""
app.py — CineScope Sentiment Analyzer
Improvements: #2 top words, #3 confidence warnings, #4 export,
              #5 aspect sentiment, #6 Sheng/mixed language,
              #7 web scraping, #9 BERT option, #10 trend charts
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import io

from utils.model import (
    SentimentAnalyzer, aggregate_sentiment,
    generate_summary, list_available_models, load_any_analyzer
)
from utils.aspects  import analyse_aspects
from utils.database import init_db, save_review, save_batch, get_trend_data, get_all_reviews, get_summary_stats

# ── Init DB ───────────────────────────────────────────────────────────────────
init_db()

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="CineScope", page_icon="🎬",
                   layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:#0d0f14;color:#e8e8e8}
h1,h2,h3{font-family:'DM Serif Display',serif}
[data-testid="stSidebar"]{background:#13151c!important;border-right:1px solid #2a2d3a}
[data-testid="stSidebar"] *{color:#c8c8d0!important}
.stApp{background:#0d0f14}
.main .block-container{padding-top:1.5rem;padding-bottom:2rem}
.hero{background:linear-gradient(135deg,#1a0a2e 0%,#0d1628 50%,#0a1a0f 100%);border:1px solid #2a2d3a;border-radius:16px;padding:1.8rem 2.5rem;margin-bottom:1.2rem;position:relative;overflow:hidden}
.hero::before{content:'';position:absolute;top:0;left:0;right:0;bottom:0;background:radial-gradient(ellipse at 70% 50%,rgba(212,175,55,.08) 0%,transparent 60%);pointer-events:none}
.hero-title{font-family:'DM Serif Display',serif;font-size:2.6rem;color:#f0e6c8;margin:0;line-height:1.1}
.hero-sub{color:#888;font-size:1rem;margin-top:.4rem;font-weight:300}
.gold{color:#d4af37}
.stTabs [data-baseweb="tab-list"]{background:#13151c;border-radius:10px;padding:4px;gap:4px;border:1px solid #2a2d3a}
.stTabs [data-baseweb="tab"]{border-radius:7px;color:#888!important;font-size:.88rem;padding:8px 20px;font-family:'DM Sans',sans-serif}
.stTabs [aria-selected="true"]{background:#d4af37!important;color:#0d0f14!important;font-weight:600!important}
.card{background:#13151c;border:1px solid #2a2d3a;border-radius:12px;padding:1.2rem 1.5rem;margin-bottom:.8rem}
.result-positive{background:linear-gradient(135deg,#0a2a14,#0d3318);border:1px solid #1a6b30;border-left:4px solid #2ecc71;border-radius:10px;padding:1rem 1.5rem;font-size:1.25rem;font-weight:600;color:#2ecc71;margin:.8rem 0}
.result-negative{background:linear-gradient(135deg,#2a0a0a,#331010);border:1px solid #6b1a1a;border-left:4px solid #e74c3c;border-radius:10px;padding:1rem 1.5rem;font-size:1.25rem;font-weight:600;color:#e74c3c;margin:.8rem 0}
.result-neutral{background:linear-gradient(135deg,#1a1a0a,#28280d);border:1px solid #6b6b1a;border-left:4px solid #f39c12;border-radius:10px;padding:1rem 1.5rem;font-size:1.25rem;font-weight:600;color:#f39c12;margin:.8rem 0}
.low-conf{background:#1a1500;border:1px solid #6b5a00;border-left:4px solid #f39c12;border-radius:8px;padding:.7rem 1rem;font-size:.88rem;color:#f39c12;margin:.5rem 0}
.word-chip{display:inline-block;background:#1a1d26;border:1px solid #2a2d3a;border-radius:20px;padding:3px 12px;margin:3px;font-size:.78rem;color:#d4af37}
.aspect-pos{color:#2ecc71;font-weight:600}
.aspect-neg{color:#e74c3c;font-weight:600}
.aspect-neu{color:#f39c12;font-weight:600}
.lang-badge{display:inline-block;padding:3px 12px;border-radius:20px;font-size:.72rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em}
.lang-en{background:#1a2840;color:#5b9bd5;border:1px solid #1e3a5f}
.lang-sw{background:#0d2a1a;color:#2ecc71;border:1px solid #1a5c30}
.stTextArea textarea,.stTextInput input{background:#1a1d26!important;border:1px solid #2a2d3a!important;border-radius:8px!important;color:#e8e8e8!important;font-family:'DM Sans',sans-serif!important}
.stTextArea textarea:focus,.stTextInput input:focus{border-color:#d4af37!important;box-shadow:0 0 0 2px rgba(212,175,55,.15)!important}
.stSelectbox>div>div{background:#1a1d26!important;border:1px solid #2a2d3a!important;color:#e8e8e8!important}
.stButton>button{background:#d4af37!important;color:#0d0f14!important;border:none!important;border-radius:8px!important;font-weight:600!important;font-family:'DM Sans',sans-serif!important;padding:.5rem 2rem!important}
.stButton>button:hover{opacity:.88!important}
.conf-bar-bg{background:#1a1d26;border-radius:6px;height:7px;margin-top:7px;overflow:hidden}
.conf-bar-fill{height:100%;border-radius:6px}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
TMDB_BASE     = "https://api.themoviedb.org/3"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w342"

MODEL_META = {
    "imdb_naive_bayes"            : ("IMDB — Naive Bayes",            "english"),
    "imdb_svm"                    : ("IMDB — SVM",                    "english"),
    "swahili_naive_bayes"         : ("Swahili — Naive Bayes",         "swahili"),
    "swahili_svm"                 : ("Swahili — SVM",                 "swahili"),
    "swahili_twitter_naive_bayes" : ("Swahili Twitter — Naive Bayes", "swahili"),
    "swahili_twitter_svm"         : ("Swahili Twitter — SVM",         "swahili"),
    # BERT models (appear after running train_bert.py)
    "bert_imdb"                   : ("BERT — IMDB English ✨",         "english"),
    "bert_swahili"                : ("BERT — Swahili ✨",              "swahili"),
    "bert_swahili_twitter"        : ("BERT — Swahili Twitter ✨",      "swahili"),
    # Sheng models (appear after running train.py with sheng dataset)
    "sheng_naive_bayes"           : ("Sheng — Naive Bayes 🤙",         "swahili"),
    "sheng_svm"                   : ("Sheng — SVM 🤙",                 "swahili"),
}

DATASET_PATHS = {
    "IMDB (English)"       : "data/IMDB Dataset.csv",
    "Swahili"              : "data/swahili.csv",
    "Swahili Twitter"      : "data/swahili-twitter-sentiment-analysis.csv",
    "Sheng Movie Reviews"  : "data/sheng_movie_reviews_dataset.csv",
}

CHART_COLORS = {'positive':'#2ecc71','negative':'#e74c3c','neutral':'#f39c12'}

SWAHILI_EX = [
    "Filamu hii ilikuwa nzuri sana! Uigizaji ulikuwa wa hali ya juu.",
    "Filamu mbaya kabisa. Haikuwa na maana na ilichukua muda mrefu.",
    "Muziki ulikuwa mzuri lakini hadithi ilikuwa ya kawaida tu.",
    "Sijafurahishwa na filamu hii. Ilikuwa ya kuchosha.",
    "Filamu ya ajabu! Nilifurahia kila sehemu yake.",
]
ENGLISH_EX = [
    "This film was absolutely breathtaking. The performances were outstanding.",
    "A complete waste of time. The plot made no sense and acting was wooden.",
    "The visuals were stunning but the screenplay felt rushed.",
    "Brilliant direction and superb storytelling — one of the best this year.",
    "Terrible pacing, poor dialogue, and a completely predictable ending.",
]

def label_css(l):
    l = str(l).lower()
    return 'result-positive' if l=='positive' else ('result-negative' if l=='negative' else 'result-neutral')
def label_emoji(l):
    l = str(l).lower()
    return '▲' if l=='positive' else ('▼' if l=='negative' else '●')
def label_color(l):
    return CHART_COLORS.get(str(l).lower(), '#888')

# ─────────────────────────────────────────────────────────────────────────────
# TMDB helpers
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def tmdb_search(query, api_key):
    if not api_key or not query.strip(): return []
    try:
        r = requests.get(f"{TMDB_BASE}/search/movie",
                         params={"api_key":api_key,"query":query,"language":"en-US","page":1},
                         timeout=5)
        return r.json().get("results",[])[:6] if r.status_code==200 else []
    except: return []

@st.cache_data(ttl=3600)
def tmdb_reviews(movie_id, api_key):
    if not api_key: return []
    try:
        r = requests.get(f"{TMDB_BASE}/movie/{movie_id}/reviews",
                         params={"api_key":api_key,"language":"en-US","page":1},timeout=5)
        return [rev.get("content","") for rev in r.json().get("results",[]) if rev.get("content")] if r.status_code==200 else []
    except: return []

@st.cache_data(ttl=3600)
def tmdb_popular(api_key):
    if not api_key: return []
    try:
        r = requests.get(f"{TMDB_BASE}/movie/popular",
                         params={"api_key":api_key,"language":"en-US","page":1},timeout=5)
        return r.json().get("results",[])[:8] if r.status_code==200 else []
    except: return []

def poster_url(path):
    return f"{TMDB_IMG_BASE}{path}" if path else "https://via.placeholder.com/342x513/13151c/666666?text=No+Poster"

# ─────────────────────────────────────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_analyzer(model_name):
    return load_any_analyzer(model_name)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎬 CineScope")
    st.markdown("---")

    st.markdown("### TMDB API Key")
    st.markdown("[Get a free key →](https://www.themoviedb.org/settings/api)")
    tmdb_key = st.text_input("API Key", type="password",
                              placeholder="Paste your TMDB key here")
    if tmdb_key:
        st.success("✓ TMDB connected")
    else:
        st.info("Enter key to enable movie posters")

    st.markdown("---")
    st.markdown("### Model")
    available = list_available_models()
    if not available:
        st.error("No models found.\nRun `python train.py` first.")
        st.stop()

    options = {MODEL_META.get(m,(m,"unknown"))[0]: m for m in available}
    for m in available:
        if m not in MODEL_META: options[m] = m

    selected_label = st.selectbox("Active model:", list(options.keys()))
    selected_model = options[selected_label]
    _, model_lang  = MODEL_META.get(selected_model,(selected_model,"english"))

    lang_html = ('<span class="lang-badge lang-sw">🇰🇪 Swahili</span>'
                 if model_lang=='swahili' else
                 '<span class="lang-badge lang-en">🇬🇧 English</span>')
    st.markdown(f"Language: {lang_html}", unsafe_allow_html=True)

    st.markdown("---")
    # ── #3 Confidence threshold slider ───────────────────────────────────────
    st.markdown("### Settings")
    conf_threshold = st.slider("Low-confidence warning below:", 0.40, 0.85, 0.60, 0.05,
                                help="Show a warning if model confidence is below this value")

    st.markdown("---")
    # Global stats from DB
    stats = get_summary_stats()
    st.markdown("### All-time Stats")
    st.metric("Total analysed", stats['total'])
    if stats['by_sentiment']:
        for lbl, cnt in stats['by_sentiment'].items():
            st.markdown(f"<span style='color:{label_color(lbl)}'>{lbl.capitalize()}</span>: **{cnt}**",
                        unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────
analyzer = load_analyzer(selected_model)
if analyzer is None:
    st.error(f"Model **{selected_model}.pkl** not found. Run `python train.py`.")
    st.stop()

examples = SWAHILI_EX if model_lang=='swahili' else ENGLISH_EX

# ─────────────────────────────────────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <div class="hero-title">🎬 Cine<span class="gold">Scope</span></div>
  <div class="hero-sub">Movie Review Sentiment Analyzer &nbsp;·&nbsp; {lang_html}</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs([
    "🔍 Analyse Review",
    "🎥 Movie Lookup",
    "📋 Batch Analysis",
    "🌐 Scrape Reviews",
    "📊 Dataset Explorer",
    "📈 Trends & History",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single review + aspect sentiment + top words
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_in, col_out = st.columns([1,1], gap="large")

    with col_in:
        st.markdown("#### Enter a review")
        ex_sel = st.selectbox("Load example:",
                               ["— type your own —"]+[f"Example {i+1}" for i in range(len(examples))])
        default = examples[int(ex_sel.split()[-1])-1] if ex_sel.startswith("Example") else ""
        review_text = st.text_area("Review:", value=default, height=180,
                                    label_visibility="collapsed",
                                    placeholder="Paste or type a movie review…")

        # #6 — Mixed/Sheng language detection using the Sheng dictionary
        if review_text.strip():
            try:
                from utils.sheng_dict import is_sheng, get_sheng_sentiment_hints, detect_emojis
                words      = review_text.lower().split()
                en_hints   = {'the','film','movie','was','acting','plot','story','director'}
                sw_hints   = {'filamu','nzuri','mbaya','uigizaji','hadithi','sana','kabisa','lakini'}
                sw_count   = sum(1 for w in words if w in sw_hints)
                en_count   = sum(1 for w in words if w in en_hints)
                sheng_detected = is_sheng(review_text)
                hints      = get_sheng_sentiment_hints(review_text)
                emojis     = detect_emojis(review_text)
                sheng_words = hints['positive'] + hints['negative']
                emoji_list  = [e[0] for e in emojis]

                if sheng_detected:
                    parts = []
                    if sheng_words:
                        parts.append(f"{len(sheng_words)} Sheng words: *{', '.join(sheng_words[:5])}*")
                    if emoji_list:
                        parts.append(f"emojis: {' '.join(emoji_list[:5])}")
                    tip = "🤙 Sheng detected"
                    if parts:
                        tip += f" ({', '.join(parts)})"
                    tip += ". Select a **Sheng model** in the sidebar for best results."
                    st.info(tip)
                elif sw_count > 0 and en_count > 0:
                    st.info("💡 Mixed language detected (Swahili + English). "
                            "For best results, select a Swahili model in the sidebar.")
            except Exception:
                pass

        run_aspect = st.checkbox("Also run aspect-level analysis (#5)", value=True)
        analyse_btn = st.button("Analyse Sentiment", use_container_width=True)

    with col_out:
        st.markdown("#### Result")
        if analyse_btn:
            if not review_text.strip():
                st.warning("Please enter some text first.")
            else:
                with st.spinner("Analysing…"):
                    try:
                        result = analyzer.predict(review_text)
                        lbl    = result.sentiment_label
                        conf   = result.confidence * 100
                        color  = label_color(lbl)

                        # Main result
                        st.markdown(
                            f'<div class="{label_css(lbl)}">'
                            f'{label_emoji(lbl)} &nbsp; {lbl.upper()}'
                            f'<div style="font-size:.85rem;font-weight:400;color:#aaa;margin-top:4px;">'
                            f'Confidence: {conf:.1f}%</div>'
                            f'<div class="conf-bar-bg"><div class="conf-bar-fill" '
                            f'style="width:{conf:.0f}%;background:{color}"></div></div>'
                            f'</div>', unsafe_allow_html=True
                        )

                        # #3 — Low confidence warning
                        if analyzer.is_low_confidence(result, conf_threshold):
                            st.markdown(
                                f'<div class="low-conf">⚠️ Low confidence ({conf:.1f}%) — '
                                f'result may not be reliable. Try a different model.</div>',
                                unsafe_allow_html=True
                            )

                        # #6 — Confidence explanation (Sheng models)
                        if hasattr(result, 'explanation') and result.explanation:
                            exp = result.explanation
                            pos_w = exp.get('positive_words', [])
                            neg_w = exp.get('negative_words', [])
                            pos_e = exp.get('positive_emojis', [])
                            neg_e = exp.get('negative_emojis', [])
                            delta = exp.get('intensity_delta', 0)
                            negated = exp.get('negation_applied', False)

                            explanation_parts = []
                            if pos_w:
                                explanation_parts.append(f"✅ Positive words: *{', '.join(pos_w[:5])}*")
                            if neg_w:
                                explanation_parts.append(f"❌ Negative words: *{', '.join(neg_w[:5])}*")
                            if pos_e:
                                explanation_parts.append(f"Positive emojis: {' '.join(pos_e)}")
                            if neg_e:
                                explanation_parts.append(f"Negative emojis: {' '.join(neg_e)}")
                            if negated:
                                explanation_parts.append("↩️ Negation detected — sentiment was flipped")
                            if delta > 0:
                                explanation_parts.append(f"⬆️ Intensity boosted confidence by +{delta:.0%}")
                            elif delta < 0:
                                explanation_parts.append(f"⬇️ Diminisher reduced confidence by {delta:.0%}")

                            if explanation_parts:
                                with st.expander("Why this result? (Sheng analysis)"):
                                    for part in explanation_parts:
                                        st.markdown(f"- {part}")

                        # #2 — Top influential words (non-Sheng models)
                        if result.top_words:
                            st.markdown("**Top influential words:**")
                            chips = " ".join(
                                f'<span class="word-chip">{w}</span>'
                                for w, _ in result.top_words
                            )
                            st.markdown(chips, unsafe_allow_html=True)

                        # Preprocessed tokens
                        with st.expander("Preprocessed tokens"):
                            st.code(result.preprocessed_text[:500], language=None)

                        # #5 — Aspect sentiment
                        if run_aspect:
                            aspects = analyse_aspects(review_text)
                            if aspects:
                                st.markdown("**Aspect-level breakdown:**")
                                a_col1, a_col2 = st.columns(2)
                                items = list(aspects.items())
                                half  = (len(items)+1)//2
                                for i, (asp, data) in enumerate(items):
                                    col = a_col1 if i < half else a_col2
                                    css_cls = f"aspect-{data['sentiment']}"
                                    emoji = ('✅' if data['sentiment']=='positive'
                                             else '❌' if data['sentiment']=='negative' else '➖')
                                    col.markdown(
                                        f"{emoji} **{asp.capitalize()}** — "
                                        f"<span class='{css_cls}'>{data['sentiment'].upper()}</span>",
                                        unsafe_allow_html=True
                                    )

                        # Save to DB
                        save_review(review_text, lbl, result.confidence,
                                    selected_model, model_lang, 'manual')

                    except ValueError as e:
                        st.error(f"Input error: {e}")
                    except Exception as e:
                        st.error(f"Error: {e}")
        else:
            st.markdown('<div style="color:#444;font-size:.9rem;margin-top:2rem;text-align:center;">'
                        'Enter a review on the left and click Analyse</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Movie Lookup (TMDB)
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if not tmdb_key:
        st.markdown("""<div class="card" style="text-align:center;padding:2rem;">
            <div style="font-size:3rem;margin-bottom:1rem;">🔑</div>
            <div style="font-size:1.1rem;color:#e8e8e8;margin-bottom:.5rem;font-weight:500;">TMDB API Key Required</div>
            <div style="color:#888;font-size:.9rem;">Get a <b>free</b> key at
            <a href="https://www.themoviedb.org/settings/api" style="color:#d4af37;">themoviedb.org</a>
            and paste it in the sidebar.</div></div>""", unsafe_allow_html=True)
    else:
        st.markdown("#### 🔥 Popular right now")
        popular = tmdb_popular(tmdb_key)
        if popular:
            cols = st.columns(4)
            for i, movie in enumerate(popular[:4]):
                with cols[i]:
                    st.image(poster_url(movie.get("poster_path")), use_container_width=True)
                    st.markdown(
                        f'<div style="font-size:.82rem;font-weight:600;color:#e8e8e8;margin-top:4px;">{movie["title"]}</div>'
                        f'<div style="font-size:.72rem;color:#d4af37;">★ {movie.get("vote_average",0):.1f}</div>',
                        unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 🔎 Search & analyse a movie")
        s_col, b_col = st.columns([4,1])
        with s_col:
            movie_query = st.text_input("Movie title:", placeholder="e.g. Inception…",
                                         label_visibility="collapsed")
        with b_col:
            search_btn = st.button("Search", use_container_width=True)

        if search_btn and movie_query:
            results = tmdb_search(movie_query, tmdb_key)
            if not results:
                st.warning("No movies found.")
            else:
                cols = st.columns(min(len(results),3))
                for i, movie in enumerate(results[:3]):
                    with cols[i]:
                        st.image(poster_url(movie.get("poster_path")), use_container_width=True)
                        st.markdown(
                            f'<div style="font-size:.85rem;font-weight:600;color:#e8e8e8;margin-top:6px;">{movie["title"]}</div>'
                            f'<div style="font-size:.75rem;color:#666;">{movie.get("release_date","")[:4]}</div>'
                            f'<div style="font-size:.78rem;color:#d4af37;">★ {movie.get("vote_average",0):.1f}/10</div>',
                            unsafe_allow_html=True)
                        if st.button(f"Analyse reviews", key=f"a_{movie['id']}"):
                            st.session_state['selected_movie'] = movie

                if 'selected_movie' in st.session_state:
                    m = st.session_state['selected_movie']
                    st.markdown(f"---\n#### Sentiment — *{m['title']}*")
                    revs = tmdb_reviews(m['id'], tmdb_key)
                    if not revs:
                        st.info("No TMDB reviews for this movie. Try the Scrape tab.")
                    else:
                        with st.spinner(f"Analysing {len(revs)} reviews…"):
                            classified = analyzer.predict_batch(revs)
                        agg   = aggregate_sentiment(classified)
                        total = len(classified)
                        mc = st.columns(4)
                        mc[0].metric("Reviews",      total)
                        mc[1].metric("✅ Positive",   agg.get('positive',0))
                        mc[2].metric("❌ Negative",   agg.get('negative',0))
                        mc[3].metric("➖ Neutral",    agg.get('neutral',0))

                        agg_nz = {k:v for k,v in agg.items() if v>0}
                        fig = px.pie(values=list(agg_nz.values()), names=list(agg_nz.keys()),
                                     color=list(agg_nz.keys()), color_discrete_map=CHART_COLORS, hole=.45)
                        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                                          font_color='#e8e8e8',legend=dict(font=dict(color='#e8e8e8')),
                                          margin=dict(t=20,b=20,l=20,r=20))
                        fig.update_traces(textinfo='percent+label',textfont_color='#0d0f14')
                        st.plotly_chart(fig, use_container_width=True)

                        # Save to DB with movie title
                        save_batch(classified, selected_model, model_lang,
                                   'tmdb', m['title'])

                        with st.expander("Individual review results"):
                            df_r = pd.DataFrame([r.to_dict() for r in classified])
                            df_r['text'] = df_r['text'].str[:120]+"…"
                            st.dataframe(df_r, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Batch Analysis + export (#4)
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("#### Batch Analysis")
    mode = st.radio("Input:", ["Upload CSV","Paste text"], horizontal=True)
    reviews_batch = []

    if mode=="Upload CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            df_up = pd.read_csv(uploaded)
            tcol  = next((c for c in ['review','text','comment','tweet','sentence','Tweets'] if c in df_up.columns), None)
            if not tcol:
                st.error(f"No text column found. Columns: {df_up.columns.tolist()}")
            else:
                reviews_batch = df_up[tcol].dropna().tolist()
                st.success(f"Loaded {len(reviews_batch)} rows from `{tcol}`.")
                st.dataframe(df_up.head(5), use_container_width=True)
    else:
        placeholder = ("Filamu hii ilikuwa nzuri sana!\nFilamu mbaya kabisa.\nFilamu ya wastani tu."
                       if model_lang=='swahili' else
                       "This movie was fantastic!\nAbsolutely terrible.\nDecent film, nothing special.")
        pasted = st.text_area("Paste reviews (one per line):", height=150, placeholder=placeholder)
        if pasted.strip():
            reviews_batch = [r.strip() for r in pasted.splitlines() if r.strip()]
            st.info(f"Detected {len(reviews_batch)} reviews.")

    if reviews_batch:
        if st.button("🚀 Run Batch Analysis"):
            with st.spinner(f"Analysing {len(reviews_batch)} reviews…"):
                results = analyzer.predict_batch(reviews_batch)
            agg   = aggregate_sentiment(results)
            total = len(results)
            save_batch(results, selected_model, model_lang, 'batch')

            bc = st.columns(4)
            bc[0].metric("Total",        total)
            bc[1].metric("✅ Positive",   agg.get('positive',0))
            bc[2].metric("❌ Negative",   agg.get('negative',0))
            bc[3].metric("➖ Neutral",    agg.get('neutral',0))

            c1, c2 = st.columns(2)
            with c1:
                agg_nz = {k:v for k,v in agg.items() if v>0}
                fig_p = px.pie(values=list(agg_nz.values()),names=list(agg_nz.keys()),
                               color=list(agg_nz.keys()),color_discrete_map=CHART_COLORS,
                               hole=.45,title="Sentiment distribution")
                fig_p.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                                    font_color='#e8e8e8',title_font_color='#e8e8e8',
                                    legend=dict(font=dict(color='#e8e8e8')),margin=dict(t=40,b=20,l=20,r=20))
                fig_p.update_traces(textinfo='percent+label',textfont_color='#0d0f14')
                st.plotly_chart(fig_p, use_container_width=True)
            with c2:
                conf_vals = [round(r.confidence*100,1) for r in results]
                fig_h = px.histogram(x=conf_vals,nbins=20,title="Confidence distribution",
                                     labels={'x':'Confidence %','y':'Count'},
                                     color_discrete_sequence=['#d4af37'])
                fig_h.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                                    font_color='#e8e8e8',title_font_color='#e8e8e8',
                                    xaxis=dict(gridcolor='#2a2d3a'),yaxis=dict(gridcolor='#2a2d3a'),
                                    margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig_h, use_container_width=True)

            # Results table
            df_res = pd.DataFrame([r.to_dict() for r in results])
            df_res['text'] = df_res['text'].str[:110]+"…"
            st.dataframe(df_res, use_container_width=True)

            # #4 — Export buttons
            # ── Word cloud ────────────────────────────────────────────────────
            st.markdown("#### Word cloud")
            wc_filter = st.radio("Show words from:", ["All", "Positive only", "Negative only", "Neutral only"], horizontal=True)

            filtered_reviews = results
            if wc_filter == "Positive only":
                filtered_reviews = [r for r in results if r.sentiment_label == 'positive']
            elif wc_filter == "Negative only":
                filtered_reviews = [r for r in results if r.sentiment_label == 'negative']
            elif wc_filter == "Neutral only":
                filtered_reviews = [r for r in results if r.sentiment_label == 'neutral']

            all_text = " ".join([r.preprocessed_text or r.raw_text for r in filtered_reviews if r.preprocessed_text or r.raw_text])

            if not all_text.strip():
                st.info("No text available for the selected filter.")
            else:
                try:
                    from wordcloud import WordCloud
                    import matplotlib.pyplot as plt

                    wc_color = {'Positive only': '#2ecc71', 'Negative only': '#e74c3c',
                                'Neutral only': '#f39c12'}.get(wc_filter, '#d4af37')

                    wc = WordCloud(
                        width=800, height=350,
                        background_color='#13151c',
                        colormap='YlOrBr' if wc_filter == 'All' else None,
                        color_func=(lambda *a, **k: wc_color) if wc_filter != 'All' else None,
                        max_words=80,
                        collocations=False,
                        prefer_horizontal=0.85,
                    ).generate(all_text)

                    fig_wc, ax = plt.subplots(figsize=(10, 4))
                    fig_wc.patch.set_facecolor('#13151c')
                    ax.set_facecolor('#13151c')
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig_wc)
                    plt.close(fig_wc)

                except ImportError:
                    st.warning("Install wordcloud to enable this feature:")
                    st.code("pip install wordcloud matplotlib", language="bash")

            st.markdown("#### Export results")
            ec1, ec2 = st.columns(2)
            with ec1:
                csv_buf = df_res.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download CSV", csv_buf,
                                   "cinescope_results.csv","text/csv",
                                   use_container_width=True)
            with ec2:
                summary_text = generate_summary(agg, total)
                st.download_button("⬇️ Download Summary (.txt)", summary_text,
                                   "cinescope_summary.txt","text/plain",
                                   use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Web scraping (#7)
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### Scrape & Analyse Reviews from a URL")
    st.markdown("Paste an IMDb, Letterboxd, or any movie review page URL.")

    # Try import and show exact error if it fails
    scraper_available = False
    scraper_error     = ""
    try:
        from utils.scraper import detect_and_scrape
        scraper_available = True
    except Exception as e:
        scraper_error = str(e)

    if not scraper_available:
        st.warning(f"Scraper import failed: `{scraper_error}`")
        st.info("Try running this in your terminal:")
        st.code("pip install beautifulsoup4 requests", language="bash")
    else:
        url_input   = st.text_input("URL:", placeholder="https://www.imdb.com/title/tt1375666/reviews")
        movie_title_scrape = st.text_input("Movie title (optional, for saving):",
                                            placeholder="e.g. Inception")
        scrape_btn  = st.button("🌐 Scrape & Analyse", use_container_width=False)

        st.markdown("**Supported sites:**")
        st.markdown("- `imdb.com/title/ttXXXXX/reviews` — IMDb user reviews")
        st.markdown("- `letterboxd.com/film/SLUG/reviews` — Letterboxd reviews")
        st.markdown("- Any other URL — generic paragraph extraction")

        if scrape_btn and url_input.strip():
            with st.spinner("Scraping page…"):
                site_name, scraped = detect_and_scrape(url_input.strip())

            if not scraped:
                st.error("Could not extract reviews. The site may block scrapers, or the URL format is incorrect.")
            else:
                st.success(f"Scraped **{len(scraped)}** reviews from **{site_name}**.")
                with st.spinner("Analysing…"):
                    classified = analyzer.predict_batch(scraped)
                agg   = aggregate_sentiment(classified)
                total = len(classified)

                save_batch(classified, selected_model, model_lang,
                           'scrape', movie_title_scrape or site_name)

                sc = st.columns(4)
                sc[0].metric("Reviews",      total)
                sc[1].metric("✅ Positive",   agg.get('positive',0))
                sc[2].metric("❌ Negative",   agg.get('negative',0))
                sc[3].metric("➖ Neutral",    agg.get('neutral',0))

                agg_nz = {k:v for k,v in agg.items() if v>0}
                fig_s = px.pie(values=list(agg_nz.values()),names=list(agg_nz.keys()),
                               color=list(agg_nz.keys()),color_discrete_map=CHART_COLORS,hole=.45)
                fig_s.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                                    font_color='#e8e8e8',legend=dict(font=dict(color='#e8e8e8')),
                                    margin=dict(t=20,b=20,l=20,r=20))
                fig_s.update_traces(textinfo='percent+label',textfont_color='#0d0f14')
                st.plotly_chart(fig_s, use_container_width=True)

                df_sc = pd.DataFrame([r.to_dict() for r in classified])
                df_sc['text'] = df_sc['text'].str[:120]+"…"
                st.dataframe(df_sc, use_container_width=True)

                # Export
                csv_sc = df_sc.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download CSV", csv_sc,
                                   "scraped_results.csv","text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Dataset Explorer
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("#### Dataset Explorer")
    ds_choice = st.selectbox("Select dataset:", list(DATASET_PATHS.keys()))
    ds_path   = DATASET_PATHS[ds_choice]
    try:
        df_ex = pd.read_csv(ds_path, nrows=5000)
        tcol  = next((c for c in ['review','text','Tweets','tweet','comment','sentence'] if c in df_ex.columns), None)
        lcol  = next((c for c in ['labels','Labels','label','sentiment','category','polarity','target'] if c in df_ex.columns), None)
        st.markdown(f"Detected — text: `{tcol}` · label: `{lcol}` · **{df_ex.shape[0]:,} rows**")
        i1,i2,i3 = st.columns(3)
        i1.metric("Rows",   df_ex.shape[0])
        i2.metric("Columns",df_ex.shape[1])
        if lcol: i3.metric("Unique labels", df_ex[lcol].nunique())
        d1,d2 = st.columns(2)
        if lcol:
            with d1:
                counts = df_ex[lcol].astype(str).value_counts()
                fig_b = px.bar(x=counts.index,y=counts.values,color=counts.index,
                               color_discrete_map={**CHART_COLORS,'0':'#e74c3c','1':'#2ecc71','2':'#f39c12'},
                               labels={'x':'Label','y':'Count'},title="Label distribution")
                fig_b.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                                    font_color='#e8e8e8',title_font_color='#e8e8e8',
                                    xaxis=dict(gridcolor='#2a2d3a'),yaxis=dict(gridcolor='#2a2d3a'),
                                    showlegend=False,margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig_b, use_container_width=True)
        if tcol:
            with d2:
                df_ex['_wc'] = df_ex[tcol].astype(str).str.split().str.len()
                fig_h = px.histogram(df_ex,x='_wc',color=lcol if lcol else None,
                                     color_discrete_map={**CHART_COLORS,'0':'#e74c3c','1':'#2ecc71'},
                                     nbins=40,title="Review length (words)",labels={'_wc':'Word count'})
                fig_h.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                                    font_color='#e8e8e8',title_font_color='#e8e8e8',
                                    xaxis=dict(gridcolor='#2a2d3a'),yaxis=dict(gridcolor='#2a2d3a'),
                                    margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig_h, use_container_width=True)
        show_cols = [c for c in [tcol,lcol] if c]
        st.dataframe(df_ex[show_cols].sample(min(10,len(df_ex))).reset_index(drop=True),
                     use_container_width=True)
    except FileNotFoundError:
        st.warning(f"`{ds_path}` not found.")
    except Exception as e:
        st.error(f"Error: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Trends & History (#10)
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("#### Sentiment Trends Over Time")

    t_col1, t_col2 = st.columns([2,1])
    with t_col1:
        trend_days = st.slider("Show last N days:", 7, 90, 30)
    with t_col2:
        trend_model = st.selectbox("Filter by model:", ["All models"] + list_available_models())

    model_filter = None if trend_model == "All models" else trend_model
    trend_data   = get_trend_data(model_name=model_filter, days=trend_days)

    if not trend_data:
        st.info("No data yet — analyse some reviews first and come back here!")
    else:
        df_trend = pd.DataFrame(trend_data)
        df_pivot = df_trend.pivot_table(index='day', columns='sentiment',
                                         values='count', fill_value=0).reset_index()

        FILL_COLORS = {
            'positive': 'rgba(46,204,113,0.1)',
            'negative': 'rgba(231,76,60,0.1)',
            'neutral':  'rgba(243,156,18,0.1)',
        }

        fig_trend = go.Figure()
        for sentiment, color in CHART_COLORS.items():
            if sentiment in df_pivot.columns:
                fig_trend.add_trace(go.Scatter(
                    x=df_pivot['day'], y=df_pivot[sentiment],
                    name=sentiment.capitalize(), mode='lines+markers',
                    line=dict(color=color, width=2),
                    marker=dict(size=6, color=color),
                    fill='tozeroy',
                    fillcolor=FILL_COLORS.get(sentiment, 'rgba(0,0,0,0.05)')
                ))

        fig_trend.update_layout(
            title=f"Daily sentiment counts — last {trend_days} days",
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e8e8e8', title_font_color='#e8e8e8',
            xaxis=dict(gridcolor='#2a2d3a', title='Date'),
            yaxis=dict(gridcolor='#2a2d3a', title='Review count'),
            legend=dict(font=dict(color='#e8e8e8')),
            margin=dict(t=50,b=40,l=40,r=20),
            hovermode='x unified'
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Review History")
    history = get_all_reviews(limit=200, model_name=model_filter)
    if history:
        df_hist = pd.DataFrame(history)
        df_hist['text'] = df_hist['text'].str[:100]+"…"
        df_hist = df_hist[['analysed_at','sentiment','confidence','model_name',
                            'language','source','movie_title','text']]
        st.dataframe(df_hist, use_container_width=True)

        # #4 — Export history
        csv_hist = df_hist.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Export Full History CSV", csv_hist,
                           "cinescope_history.csv","text/csv")
    else:
        st.info("No history yet.")