import streamlit as st
import pandas as pd
import numpy as np
import re
import random
import requests
from sklearn.metrics.pairwise import cosine_similarity

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Amazon Recommender — Groupe 10",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed"
)

PIXABAY_KEY = "54982133-46a02fde27053d848271bc9a8"

# ═══════════════════════════════════════════════════════════════
# CSS
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@700&display=swap');

* { box-sizing: border-box; }
.stApp { background: #f4f5f7; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #111827; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 3rem 2rem !important; max-width: 1400px !important; }

.hero {
    background: #ffffff; border-bottom: 2px solid #e5e7eb;
    padding: 1.4rem 2.5rem; margin: -1rem -2rem 2rem -2rem;
    display: flex; justify-content: space-between; align-items: center;
    box-shadow: 0 2px 10px rgba(0,0,0,0.07);
}
.hero-logo { font-family: 'Playfair Display', serif; font-size: 2rem; color: #111827; }
.hero-logo span { color: #ff9900; }
.hero-subtitle { font-size: 0.72rem; color: #6b7280; letter-spacing: 2px; text-transform: uppercase; margin-top: 0.2rem; }
.hero-session-label { font-size: 0.72rem; color: #6b7280; letter-spacing: 1.5px; text-transform: uppercase; text-align:right; }
.hero-session-name { font-size: 0.92rem; font-weight: 700; color: #111827; margin-top: 0.2rem; text-align:right; }

.section-title { font-family: 'Playfair Display', serif; font-size: 1.5rem; color: #111827; margin: 0 0 0.3rem 0; }
.section-sub { font-size: 0.82rem; color: #6b7280; margin-bottom: 1.5rem; }
.round-pill {
    display: inline-block; background: #fff3e0; color: #c2410c;
    font-size: 0.7rem; font-weight: 700; letter-spacing: 1px; text-transform: uppercase;
    padding: 0.25rem 0.75rem; border-radius: 20px; margin-left: 0.8rem; vertical-align: middle;
}

.product-card {
    background: #ffffff; border: 1.5px solid #e5e7eb;
    border-radius: 16px; padding: 1rem; transition: all 0.25s ease; height: 100%;
}
.product-card:hover {
    border-color: #ff9900; box-shadow: 0 8px 32px rgba(255,153,0,0.15); transform: translateY(-3px);
}
.card-tag {
    display: inline-block; font-size: 0.6rem; font-weight: 700;
    letter-spacing: 1.5px; text-transform: uppercase;
    padding: 0.22rem 0.65rem; border-radius: 8px; margin-bottom: 0.75rem;
}
.tag-top       { background: #fff3e0; color: #c2410c; border: 1px solid #fed7aa; }
.tag-foryou    { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
.tag-discovery { background: #f0fdf4; color: #166534; border: 1px solid #bbf7d0; }

.product-img-container {
    border-radius: 12px; height: 160px; width: 100%;
    display: flex; align-items: center; justify-content: center;
    margin-bottom: 0.85rem; overflow: hidden; border: 1px solid #e5e7eb;
    background: #f9fafb;
}
.product-img-container img {
    width: 100%; height: 100%; object-fit: cover; border-radius: 12px;
}
.product-img-container .emoji-fb {
    font-size: 4rem; line-height: 1;
}

.product-name {
    font-size: 0.83rem; font-weight: 600; color: #111827;
    line-height: 1.45; margin-bottom: 0.4rem; min-height: 2.5rem;
}
.product-score { font-size: 0.75rem; color: #6b7280; margin-bottom: 0.85rem; }
.score-val { color: #d97706; font-weight: 700; }

.stButton > button {
    width: 100% !important; background: #ff9900 !important; color: #ffffff !important;
    font-family: 'Inter', sans-serif !important; font-weight: 700 !important;
    font-size: 1rem !important; border: none !important; border-radius: 12px !important;
    padding: 0.85rem 1rem !important; transition: all 0.2s !important;
    letter-spacing: 0.3px !important;
}
.stButton > button:hover {
    background: #ea8600 !important; box-shadow: 0 4px 16px rgba(255,153,0,0.35) !important;
    transform: translateY(-1px) !important;
}
.back-btn > button {
    background: #f3f4f6 !important; color: #6b7280 !important;
    border: 1.5px solid #d1d5db !important; font-weight: 500 !important;
    font-size: 0.82rem !important; padding: 0.5rem 1rem !important;
}
.back-btn > button:hover {
    background: #fee2e2 !important; color: #b91c1c !important;
    border-color: #fca5a5 !important; box-shadow: none !important; transform: none !important;
}
.reset-btn > button {
    background: #f3f4f6 !important; color: #374151 !important;
    border: 1.5px solid #d1d5db !important; font-weight: 600 !important; font-size: 0.78rem !important;
}
.comment-card {
    background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 10px;
    padding: 0.9rem 1.1rem; margin-bottom: 0.6rem;
}
.comment-stars { color: #111827; font-size: 0.95rem; font-weight: 700; margin-bottom: 0.3rem; }
.comment-text { font-size: 0.82rem; color: #374151; line-height: 1.55; }

.side-card {
    background: #ffffff; border: 1.5px solid #e5e7eb;
    border-radius: 14px; padding: 1.2rem; margin-bottom: 1rem;
}
.side-title {
    font-size: 0.68rem; font-weight: 700; letter-spacing: 2px;
    text-transform: uppercase; color: #6b7280; margin-bottom: 1rem;
}
.stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; }
.stat-item { text-align: center; padding: 0.5rem; background: #f9fafb; border-radius: 10px; }
.stat-val { font-family: 'Playfair Display', serif; font-size: 2rem; color: #ff9900; line-height: 1; }
.stat-label { font-size: 0.63rem; color: #6b7280; letter-spacing: 1.5px; text-transform: uppercase; margin-top: 0.3rem; }

.history-item {
    background: #f9fafb; border-radius: 8px; padding: 0.55rem 0.8rem;
    margin-bottom: 0.4rem; font-size: 0.78rem;
    display: flex; justify-content: space-between; align-items: center;
    border: 1px solid #e5e7eb;
}
.history-name { color: #1f2937; font-weight: 500; }
.history-rating { color: #111827; font-weight: 700; font-size: 0.85rem; }

.selected-banner {
    background: #fffbeb; border: 1.5px solid #fcd34d;
    border-radius: 14px; padding: 1.3rem 1.6rem;
    margin: 1rem 0 1.8rem 0;
    display: flex; align-items: center; gap: 1.2rem;
}
.selected-name { font-weight: 700; color: #92400e; font-size: 1.05rem; }
.selected-sub  { font-size: 0.8rem; color: #78716c; margin-top: 0.3rem; }

.stRadio > div { flex-direction: row !important; gap: 0.5rem !important; flex-wrap: wrap !important; }
.stRadio label {
    background: #f9fafb !important; border: 1.5px solid #d1d5db !important;
    border-radius: 10px !important; padding: 0.45rem 1rem !important;
    font-size: 1.1rem !important; color: #111827 !important;
    cursor: pointer !important; transition: all 0.2s !important; font-weight: 600 !important;
}
.stRadio label:hover { border-color: #ff9900 !important; background: #fff3e0 !important; }
.stRadio label p { color: #111827 !important; }

.engine-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.3rem 0; border-bottom: 1px solid #f3f4f6; font-size: 0.78rem;
}
.engine-row:last-child { border-bottom: none; }
.engine-key { color: #6b7280; }
.engine-val { color: #111827; font-weight: 700; }

.rate-title { font-family: 'Playfair Display', serif; font-size: 1.4rem; color: #111827; margin-bottom: 0.5rem; }
.rate-hint { font-size: 0.85rem; color: #374151; font-weight: 500; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PIXABAY IMAGE FETCHING
# ═══════════════════════════════════════════════════════════════

CATEGORY_QUERIES = {
    'nail':        'nail polish manicure',
    'hair':        'hair care shampoo',
    'skin':        'skincare face cream',
    'face':        'face moisturizer cream',
    'lip':         'lipstick makeup',
    'eye':         'eye makeup eyeshadow',
    'cream':       'face cream jar',
    'serum':       'serum skincare bottle',
    'brush':       'makeup brushes',
    'palette':     'eyeshadow makeup palette',
    'mascara':     'mascara makeup',
    'foundation':  'foundation makeup bottle',
    'perfume':     'perfume fragrance bottle',
    'cologne':     'cologne fragrance bottle',
    'shampoo':     'shampoo bottle hair',
    'conditioner': 'hair conditioner bottle',
    'moisturizer': 'moisturizer cream skin',
    'oil':         'beauty oil bottle',
    'toothbrush':  'toothbrush dental',
    'whitening':   'teeth whitening strips',
    'razor':       'razor shaving',
    'lash':        'eyelashes false lashes',
    'blush':       'blush makeup cosmetics',
    'highlighter': 'highlighter makeup glow',
    'bronzer':     'bronzer makeup tan',
    'cleanser':    'face wash cleanser',
    'toner':       'toner skincare bottle',
    'mask':        'face mask beauty',
    'sunscreen':   'sunscreen spf lotion',
    'acne':        'acne skincare treatment',
    'wigs':        'hair wig fashion',
    'braiding':    'braiding hair extensions',
    'lotion':      'body lotion bottle',
    'vitamin':     'vitamins supplements pills',
    'supplement':  'health supplements capsules',
}

CATEGORY_EMOJIS = {
    'nail': '💅', 'hair': '💇', 'skin': '✨', 'face': '🧖',
    'lip': '💄', 'eye': '👁️', 'cream': '🧴', 'serum': '🫧',
    'brush': '🖌️', 'palette': '🎨', 'mascara': '👁️', 'foundation': '🪞',
    'perfume': '🌸', 'cologne': '🌿', 'shampoo': '🚿', 'conditioner': '💧',
    'moisturizer': '💧', 'oil': '🫙', 'toothbrush': '🦷', 'whitening': '🦷',
    'razor': '🪒', 'lash': '👁️', 'blush': '🌸', 'highlighter': '✨',
    'bronzer': '☀️', 'cleanser': '🫧', 'toner': '💦', 'mask': '🧖',
    'sunscreen': '☀️', 'acne': '✨', 'wigs': '💇', 'braiding': '💇',
    'lotion': '🧴', 'vitamin': '💊', 'supplement': '🌿',
}

def get_emoji(name):
    nl = name.lower()
    for kw, em in CATEGORY_EMOJIS.items():
        if kw in nl:
            return em
    return '🛍️'

def get_pixabay_query(name):
    nl = name.lower()
    for kw, q in CATEGORY_QUERIES.items():
        if kw in nl:
            return q
    return 'beauty cosmetics product'

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_pixabay_image(product_name):
    """Fetch a real product image from Pixabay."""
    query = get_pixabay_query(product_name)
    try:
        r = requests.get(
            'https://pixabay.com/api/',
            params={
                'key':        PIXABAY_KEY,
                'q':          query,
                'image_type': 'photo',
                'per_page':   10,
                'safesearch': 'true',
                'order':      'popular',
                'min_width':  300,
            },
            timeout=4
        )
        data = r.json()
        hits = data.get('hits', [])
        if hits:
            # Pick a random one among top results for variety
            pick = random.choice(hits[:5])
            return pick['webformatURL']
    except Exception:
        pass
    return None

def render_product_image(product_name):
    """Returns HTML img tag with Pixabay image or emoji fallback."""
    url   = fetch_pixabay_image(product_name)
    emoji = get_emoji(product_name)
    if url:
        return f'<img src="{url}" alt="{product_name}" style="width:100%;height:100%;object-fit:cover;border-radius:12px;">'
    else:
        return f'<div class="emoji-fb">{emoji}</div>'

# ═══════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_excel('Group10.xlsx',
                       usecols=['UserId','ProductId','product_name','Rating','Reviews','Timestamp'])
    df['Reviews']   = df['Reviews'].fillna('')
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], dayfirst=True, errors='coerce')
    return df

@st.cache_data
def load_lexicons():
    with open('pos.txt', 'r', encoding='utf-8') as f:
        pos_words = set(w.strip().lower() for w in f)
    with open('neg.txt', 'r', encoding='utf-8') as f:
        neg_words = set(w.strip().lower() for w in f)
    return pos_words, neg_words

@st.cache_data
def compute_sentiment(reviews_series, _pos_words, _neg_words):
    def score(r):
        words = re.sub(r'[^a-z\s]', ' ', str(r).lower()).split()
        return sum(1 for w in words if w in _pos_words) - sum(1 for w in words if w in _neg_words)
    return reviews_series.apply(score)

@st.cache_resource
def build_matrices(_df):
    hm  = _df.pivot_table(index='UserId', columns='ProductId', values='hybrid_score').fillna(0)
    sim = cosine_similarity(hm.T)
    return hm, pd.DataFrame(sim, index=hm.columns, columns=hm.columns)

# ═══════════════════════════════════════════════════════════════
# RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════
def item_based(user_vec, item_sim_df, already_bought, pp, n=3):
    liked = user_vec[user_vec > 0]
    if liked.empty: return []
    scores = pd.Series(dtype=float)
    for pid in liked.index:
        if pid in item_sim_df.index:
            sim = item_sim_df[pid].drop(pid, errors='ignore')
            scores = scores.add(sim[sim > 0], fill_value=0)
    scores = scores.drop(index=list(already_bought), errors='ignore')
    if len(scores[scores > 0]) < n:
        pop = pp[~pp.index.isin(already_bought)]['pop_score'].nlargest(n)
        scores = pd.concat([scores[scores > 0], pop[~pop.index.isin(scores[scores>0].index)]]).head(n)
    return scores.nlargest(n).index.tolist()

def row_to_product(row, tag):
    return {
        'pid':         row[0],
        'name':        row[1],
        'score':       row[2],
        'avg_rating':  row[3],
        'num_ratings': row[4],
        'num_reviews': row[5],
        'tag':         tag
    }

def top_global(tpg, already_bought, n=3):
    f = tpg[~tpg['ProductId'].isin(already_bought)]
    return f.head(n)[['ProductId','product_name','hybrid_score','avg_rating','num_ratings','num_reviews']].values.tolist()

def discovery(tpg, already_bought, exclude, n=2):
    pool = tpg[~tpg['ProductId'].isin(already_bought) & ~tpg['ProductId'].isin(exclude)].head(200)
    if pool.empty: return []
    return pool.sample(min(n, len(pool)), random_state=random.randint(0,9999))[['ProductId','product_name','hybrid_score','avg_rating','num_ratings','num_reviews']].values.tolist()

def build_recs(sv, item_sim_df, tpg, pp, already_bought, round_num):
    cols = ['ProductId','product_name','hybrid_score','avg_rating','num_ratings','num_reviews']

    if round_num == 1:
        # Round 1 : 5 Top Rated uniquement
        return [row_to_product(p, 'top') for p in top_global(tpg, already_bought, n=5)]

    # Round 2+ : 3 For You (forcé via popularity si similarité insuffisante)
    # Chercher d'abord via item-based
    liked_pids = [pid for pid in sv.index if sv[pid] > 0 and pid in item_sim_df.index]
    scores = pd.Series(dtype=float)
    for pid in liked_pids:
        sim = item_sim_df[pid].drop(pid, errors='ignore')
        scores = scores.add(sim[sim > 0], fill_value=0)
    scores = scores.drop(index=list(already_bought), errors='ignore')

    # Prendre les top candidats item-based
    foryou_pids = scores.nlargest(10).index.tolist()

    # Si pas assez, compléter avec popularity (exclure déjà achetés)
    if len(foryou_pids) < 3:
        pop_extra = pp[~pp.index.isin(already_bought) & ~pp.index.isin(foryou_pids)]['pop_score'].nlargest(10).index.tolist()
        foryou_pids = (foryou_pids + pop_extra)[:10]

    # Construire les 3 For You
    foryou = []
    for pid in foryou_pids:
        row = tpg[tpg['ProductId'] == pid]
        if len(row):
            r = row[cols].values[0]
            foryou.append(row_to_product(r, 'foryou'))
        if len(foryou) == 3:
            break

    # Si toujours pas 3, fallback sur top_global en 'foryou'
    if len(foryou) < 3:
        extra_pids = top_global(tpg, already_bought | {p['pid'] for p in foryou}, n=3-len(foryou))
        foryou += [row_to_product(p, 'foryou') for p in extra_pids]

    # 1 Top Rated
    excl_so_far = already_bought | {p['pid'] for p in foryou}
    top1 = top_global(tpg, excl_so_far, n=1)
    top_pick = [row_to_product(p, 'top') for p in top1]

    # 1 Discovery
    excl_all = excl_so_far | {p['pid'] for p in top_pick}
    disc = discovery(tpg, already_bought, excl_all, n=1)
    disc_pick = [row_to_product(p, 'discovery') for p in disc]

    return foryou + top_pick + disc_pick

# ═══════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════
defaults = {
    'round_num':1, 'already_bought':set(), 'purchase_history':[],
    'session_vector':None, 'selected_product':None,
    'current_recs':None, 'phase':'browse',
    'client_mode': None,   # 'new' ou 'existing'
    'existing_user_id': None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ═══════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════
with st.spinner('Loading recommendation engine...'):
    df = load_data()
    pos_words, neg_words = load_lexicons()
    df['sentiment_score'] = compute_sentiment(df['Reviews'], pos_words, neg_words)
    df['hybrid_score']    = df['Rating'] * (1 + df['sentiment_score'])
    tpg_all = df.groupby(['ProductId','product_name']).agg(
        hybrid_score=('hybrid_score', 'mean'),
        avg_rating=('Rating', 'mean'),
        num_ratings=('Rating', 'count'),
        num_reviews=('Reviews', lambda x: (x != '').sum())
    ).reset_index().drop_duplicates('ProductId')
    # Pour le round 1 : produits les plus commandés avec note entre 4 et 5
    tpg = (tpg_all[(tpg_all['avg_rating'] >= 4.0) & (tpg_all['avg_rating'] <= 5.0)]
           .sort_values('num_ratings', ascending=False))
    pp_df = df.groupby('ProductId').agg(avg_hybrid=('hybrid_score','mean'), count=('hybrid_score','count')).reset_index()
    pp_df['pop_score'] = pp_df['avg_hybrid'] * np.log1p(pp_df['count'])
    pp = pp_df.set_index('ProductId')
    hm, item_sim_df = build_matrices(df)
    # Reviews par produit pour affichage
    product_reviews = df[df['Reviews'] != ''].groupby('ProductId').apply(
        lambda x: x[['Rating','Reviews']].sort_values('Rating', ascending=False).head(5).to_dict('records')
    ).to_dict()
    if st.session_state.session_vector is None:
        st.session_state.session_vector = pd.Series(0.0, index=hm.columns)
    if st.session_state.current_recs is None:
        st.session_state.current_recs = build_recs(
            st.session_state.session_vector, item_sim_df, tpg, pp,
            st.session_state.already_bought, st.session_state.round_num)

# ═══════════════════════════════════════════════════════════════
# HERO
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <div>
        <div class="hero-logo">amazon<span>.</span>ai</div>
        <div class="hero-subtitle">Personalized Recommendation Engine</div>
    </div>
    <div>
        <div class="hero-session-label">Project — Groupe 10</div>
        <div class="hero-session-name">Flavien &nbsp;/&nbsp; Amel &nbsp;/&nbsp; Yazid</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PAGE DE SÉLECTION CLIENT
# ═══════════════════════════════════════════════════════════════
if st.session_state.client_mode is None:
    st.markdown("""
    <div style="max-width:520px;margin:4rem auto;text-align:center;">
        <div style="font-family:'Playfair Display',serif;font-size:2rem;color:#111827;margin-bottom:0.5rem;">
            Welcome 👋
        </div>
        <div style="font-size:0.9rem;color:#6b7280;margin-bottom:2.5rem;">
            Are you a new customer or an existing one?
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_l, col_r = st.columns(2, gap="large")

    with col_l:
        st.markdown("""
        <div style="background:#ffffff;border:1.5px solid #e5e7eb;border-radius:16px;
                    padding:1.8rem;text-align:center;margin-bottom:0.8rem;">
            <div style="font-size:2.5rem;margin-bottom:0.8rem;">🆕</div>
            <div style="font-weight:700;font-size:1rem;color:#111827;margin-bottom:0.4rem;">New Customer</div>
            <div style="font-size:0.8rem;color:#6b7280;">Discover our top products<br>and get personalized recommendations</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button('Start as New Customer', use_container_width=True, key='btn_new'):
            st.session_state.client_mode = 'new'
            st.rerun()

    with col_r:
        st.markdown("""
        <div style="background:#ffffff;border:1.5px solid #e5e7eb;border-radius:16px;
                    padding:1.8rem;text-align:center;margin-bottom:0.8rem;">
            <div style="font-size:2.5rem;margin-bottom:0.8rem;">👤</div>
            <div style="font-weight:700;font-size:1rem;color:#111827;margin-bottom:0.4rem;">Existing Customer</div>
            <div style="font-size:0.8rem;color:#6b7280;">Enter your User ID to get<br>personalized recommendations</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button('Login with User ID', use_container_width=True, key='btn_existing'):
            st.session_state.client_mode = 'existing'
            st.rerun()

    st.stop()

# ── Saisie User ID pour client existant ───────────────────────
if st.session_state.client_mode == 'existing' and st.session_state.existing_user_id is None:
    st.markdown("""
    <div style="max-width:520px;margin:3rem auto;">
        <div style="font-family:'Playfair Display',serif;font-size:1.6rem;color:#111827;margin-bottom:0.5rem;">
            👤 Existing Customer
        </div>
        <div style="font-size:0.85rem;color:#6b7280;margin-bottom:1.5rem;">
            Enter your User ID to load your purchase history and get personalized recommendations.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Liste déroulante des users existants (top 100 les plus actifs)
    top_users = df.groupby('UserId').size().nlargest(100).index.tolist()
    selected_uid = st.selectbox(
        'Select your User ID',
        options=['— Select a User ID —'] + top_users,
        key='user_select'
    )

    col_a, col_b = st.columns([1, 1], gap="medium")
    with col_a:
        if st.button('✅ Load My Recommendations', use_container_width=True, key='btn_load'):
            if selected_uid == '— Select a User ID —':
                st.error('Please select a User ID.')
            else:
                # Charger l'historique du user existant
                user_history = hm.loc[selected_uid] if selected_uid in hm.index else pd.Series(dtype=float)
                st.session_state.existing_user_id = selected_uid
                st.session_state.session_vector   = user_history if not user_history.empty else pd.Series(0.0, index=hm.columns)
                st.session_state.already_bought   = set(user_history[user_history > 0].index) if not user_history.empty else set()
                # Historique d'achat visible dans la sidebar
                user_purchases = df[df['UserId'] == selected_uid][['ProductId','product_name','Rating']].drop_duplicates()
                st.session_state.purchase_history = [
                    {'name': row['product_name'], 'rating': int(row['Rating']), 'pid': row['ProductId']}
                    for _, row in user_purchases.iterrows()
                ]
                st.session_state.round_num    = 2  # directement en mode personnalisé
                st.session_state.current_recs = build_recs(
                    st.session_state.session_vector, item_sim_df, tpg, pp,
                    st.session_state.already_bought, st.session_state.round_num)
                st.rerun()

    with col_b:
        st.markdown('<div class="back-btn">', unsafe_allow_html=True)
        if st.button('← Back', use_container_width=True, key='btn_back_uid'):
            st.session_state.client_mode = None
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.stop()

# ═══════════════════════════════════════════════════════════════
# LAYOUT
# ═══════════════════════════════════════════════════════════════
main_col, side_col = st.columns([3, 1], gap="large")

# ── SIDEBAR ────────────────────────────────────────────────────
with side_col:
    st.markdown(f"""
    <div class="side-card">
        <div class="side-title">Your Session</div>
        <div class="stat-grid">
            <div class="stat-item">
                <div class="stat-val">{st.session_state.round_num}</div>
                <div class="stat-label">Round</div>
            </div>
            <div class="stat-item">
                <div class="stat-val">{len(st.session_state.already_bought)}</div>
                <div class="stat-label">Bought</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.purchase_history:
        st.markdown('<div class="side-card">', unsafe_allow_html=True)
        st.markdown('<div class="side-title">Purchase History</div>', unsafe_allow_html=True)
        for item in reversed(st.session_state.purchase_history[-5:]):
            stars = '★' * item['rating'] + '☆' * (5 - item['rating'])
            st.markdown(f"""
            <div class="history-item">
                <span class="history-name">{get_emoji(item['name'])} {item['name'][:22]}...</span>
                <span class="history-rating">{stars}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="side-card">', unsafe_allow_html=True)
    st.markdown('<div class="side-title">Engine Info</div>', unsafe_allow_html=True)
    for label, val in [
        ('Products', f"{df['ProductId'].nunique():,}"),
        ('Users',    f"{df['UserId'].nunique():,}"),
        ('Sparsity', '99.98%'),
        ('Hit Rate', '77.5%'),
        ('Model',    'Hybrid CF'),
    ]:
        st.markdown(f'<div class="engine-row"><span class="engine-key">{label}</span><span class="engine-val">{val}</span></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Afficher l'ID user si client existant
    if st.session_state.client_mode == 'existing' and st.session_state.existing_user_id:
        uid = st.session_state.existing_user_id
        st.markdown(f"""
        <div class="side-card">
            <div class="side-title">Logged In As</div>
            <div style="font-size:0.72rem;color:#111827;font-weight:600;word-break:break-all;">{uid}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="reset-btn">', unsafe_allow_html=True)
    if st.button('🔄 New Session', use_container_width=True):
        for k in list(defaults.keys()):
            if k in st.session_state: del st.session_state[k]
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# ── MAIN ───────────────────────────────────────────────────────
with main_col:

    # BROWSE
    if st.session_state.phase == 'browse':
        recs      = st.session_state.current_recs
        round_num = st.session_state.round_num
        title     = "Today's Top Picks" if round_num == 1 else "Recommended For You"
        sub       = ("Discover our most popular products — rated by thousands of customers"
                     if round_num == 1 else
                     "Based on your purchase history — personalized just for you")

        st.markdown(f"""
        <div class="section-title">{title} <span class="round-pill">Round {round_num}</span></div>
        <div class="section-sub">{sub}</div>
        """, unsafe_allow_html=True)

        tag_map = {
            'top':       '<span class="card-tag tag-top">🏆 Top Rated</span>',
            'foryou':    '<span class="card-tag tag-foryou">🎯 For You</span>',
            'discovery': '<span class="card-tag tag-discovery">🆕 Discovery</span>',
        }

        cols = st.columns(5, gap="small")
        for i, (col, product) in enumerate(zip(cols, recs)):
            with col:
                img_html = render_product_image(product['name'])
                st.markdown(f"""
                <div class="product-card">
                    {tag_map.get(product['tag'],'')}
                    <div class="product-img-container">{img_html}</div>
                    <div class="product-name">{product['name'][:55]}{'...' if len(product['name'])>55 else ''}</div>
                    <div class="product-score">
                        ★ {product['avg_rating']:.1f}/5 &nbsp;·&nbsp;
                        <span style="color:#6b7280;">{product['num_ratings']} notes &nbsp;·&nbsp; {product['num_reviews']} reviews</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.markdown('<div style="height:0.4rem;"></div>', unsafe_allow_html=True)
                if st.button('🛒 Buy', key=f'buy_{i}_{round_num}', use_container_width=True):
                    st.session_state.selected_product = product
                    st.session_state.phase = 'rate'
                    st.rerun()

    # RATE
    elif st.session_state.phase == 'rate':
        product = st.session_state.selected_product
        emoji   = get_emoji(product['name'])
        img_html = render_product_image(product['name'])

        st.markdown(f'<div class="rate-title">Product Detail</div>', unsafe_allow_html=True)

        left_col, right_col = st.columns([1, 2], gap="large")

        with left_col:
            st.markdown(f"""
            <div style="border-radius:14px;overflow:hidden;height:220px;border:1px solid #e5e7eb;background:#f9fafb;
                        display:flex;align-items:center;justify-content:center;">{img_html}</div>
            <div style="margin-top:1rem;background:#ffffff;border:1.5px solid #e5e7eb;border-radius:12px;padding:1rem;">
                <div style="font-size:0.68rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:#6b7280;margin-bottom:0.5rem;">Product Info</div>
                <div style="font-size:0.85rem;font-weight:700;color:#111827;margin-bottom:0.5rem;">★ {product['avg_rating']:.1f} / 5</div>
                <div style="font-size:0.78rem;color:#6b7280;">{product['num_ratings']} ratings &nbsp;·&nbsp; {product['num_reviews']} reviews</div>
            </div>
            """, unsafe_allow_html=True)

        with right_col:
            st.markdown(f"""
            <div style="font-size:0.7rem;color:#78716c;letter-spacing:2px;text-transform:uppercase;margin-bottom:0.5rem;">You selected</div>
            <div style="font-size:1.15rem;font-weight:700;color:#92400e;margin-bottom:1.2rem;line-height:1.4;">{product['name']}</div>
            """, unsafe_allow_html=True)

            # Commentaires
            reviews = product_reviews.get(product['pid'], [])
            if reviews:
                st.markdown('<div style="font-size:0.78rem;font-weight:700;color:#6b7280;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:0.6rem;">Customer Reviews</div>', unsafe_allow_html=True)
                for rev in reviews[:4]:
                    stars_filled = '★' * int(rev['Rating']) + '☆' * (5 - int(rev['Rating']))
                    review_text  = str(rev['Reviews'])[:200] + ('...' if len(str(rev['Reviews'])) > 200 else '')
                    st.markdown(f"""
                    <div class="comment-card">
                        <div class="comment-stars">{stars_filled}</div>
                        <div class="comment-text">{review_text}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown('<div style="font-size:0.82rem;color:#9ca3af;font-style:italic;">No reviews available for this product.</div>', unsafe_allow_html=True)

            st.markdown('<div style="height:1.2rem;"></div>', unsafe_allow_html=True)
            st.markdown('<div style="font-size:0.85rem;font-weight:600;color:#374151;margin-bottom:0.5rem;">Rate this product:</div>', unsafe_allow_html=True)

            rating = st.radio(
                '',
                options=[1, 2, 3, 4, 5],
                format_func=lambda x: f"{'★'*x}{'☆'*(5-x)}  {x}/5",
                horizontal=True, index=4, key='rating_input'
            )

            st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

            if st.button('✅ Confirm Purchase & Get New Recommendations', use_container_width=True):
                pid     = product['pid']
                h_score = float(rating * 5)
                sv      = st.session_state.session_vector
                if pid in sv.index:
                    sv[pid] = h_score
                else:
                    st.session_state.session_vector = pd.concat([sv, pd.Series({pid: h_score})])
                st.session_state.purchase_history.append({'name': product['name'], 'rating': rating, 'pid': pid})
                st.session_state.already_bought.add(pid)
                st.session_state.round_num += 1
                st.session_state.phase = 'browse'
                st.session_state.selected_product = None
                st.session_state.current_recs = build_recs(
                    st.session_state.session_vector, item_sim_df, tpg, pp,
                    st.session_state.already_bought, st.session_state.round_num)
                st.rerun()

            st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
            st.markdown('<div class="back-btn">', unsafe_allow_html=True)
            if st.button('← Back to recommendations', use_container_width=True):
                st.session_state.phase = 'browse'
                st.session_state.selected_product = None
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
