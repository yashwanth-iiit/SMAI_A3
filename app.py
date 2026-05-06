import streamlit as st
import json
import os
from recommender import TripRecommender
from dotenv import load_dotenv

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Yatra — Indian Weekend Trip Recommender",
    page_icon="🧳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    color: #1a1a2e;
    line-height: 1.1;
    margin-bottom: 0;
}

.subtitle {
    color: #e07b39;
    font-size: 1rem;
    font-weight: 500;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

.card {
    background: white;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    border: 1px solid #f0ece4;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    position: relative;
}

.card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 30px rgba(0,0,0,0.10);
}

.rank-badge {
    position: absolute;
    top: 1rem;
    right: 1rem;
    background: #1a1a2e;
    color: #f5c518;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    letter-spacing: 0.08em;
}

.place-name {
    font-family: 'Playfair Display', serif;
    font-size: 1.4rem;
    color: #1a1a2e;
    margin-bottom: 0.2rem;
}

.place-meta {
    color: #888;
    font-size: 0.85rem;
    margin-bottom: 0.8rem;
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
}

.tag {
    background: #fef3e8;
    color: #e07b39;
    border-radius: 20px;
    padding: 0.15rem 0.7rem;
    font-size: 0.78rem;
    font-weight: 500;
    display: inline-block;
    margin: 0.1rem;
}

.tag-blue {
    background: #eaf0fb;
    color: #2d6acd;
}

.why-box {
    background: #f9f7f3;
    border-left: 3px solid #e07b39;
    border-radius: 0 8px 8px 0;
    padding: 0.75rem 1rem;
    margin-top: 0.8rem;
    font-size: 0.9rem;
    color: #444;
    font-style: italic;
}

.score-bar-bg {
    background: #eee;
    border-radius: 10px;
    height: 6px;
    width: 100%;
    margin-top: 0.5rem;
}

.score-bar-fill {
    background: linear-gradient(90deg, #e07b39, #f5c518);
    border-radius: 10px;
    height: 6px;
}

.sidebar-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.2rem;
    color: #1a1a2e;
    margin-bottom: 0.5rem;
}

.fav-card {
    background: #fef3e8;
    border-radius: 10px;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.88rem;
    color: #1a1a2e;
    border: 1px solid #f0dcc8;
}

.hero-bg {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 60%, #0f3460 100%);
    border-radius: 20px;
    padding: 2.5rem;
    margin-bottom: 2rem;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ── State init ────────────────────────────────────────────────────────────────
if "favourites" not in st.session_state:
    st.session_state.favourites = []
if "results" not in st.session_state:
    st.session_state.results = []
if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "main_search" not in st.session_state:
    st.session_state.main_search = ""
if "trigger_search" not in st.session_state:
    st.session_state.trigger_search = False
if "recommender" not in st.session_state:
    with st.spinner("Loading trip database…"):
        st.session_state.recommender = TripRecommender()

rec: TripRecommender = st.session_state.recommender

# ── Sidebar — Favourites ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-header">🌟 My Saved Trips</div>', unsafe_allow_html=True)
    if st.session_state.favourites:
        for fav in st.session_state.favourites:
            st.markdown(f'<div class="fav-card">📍 <b>{fav["name"]}</b><br><span style="color:#888;font-size:0.8rem">{fav["state"]}</span></div>', unsafe_allow_html=True)
        if st.button("🗑️ Clear all favourites"):
            st.session_state.favourites = []
            st.rerun()
    else:
        st.info("No trips saved yet. Click ♥ Save on any result!")

    st.divider()
    st.markdown("**Settings**")
    user_api_key = st.text_input("Gemini API Key", type="password", placeholder="Enter your API key here...")
    if not user_api_key and not os.environ.get("GEMINI_API_KEY"):
        st.info("💡 Add a Gemini API key for personalisedAI justifications!")
    elif user_api_key:
        st.success("API Key detected!")

    st.divider()
    st.markdown("**About**")
    st.caption("Powered by sentence-transformers embeddings + GeoNames India data.")

# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-bg">
  <div style="font-size:2.8rem; font-family:'Playfair Display',serif; font-weight:700; margin-bottom:0.3rem;">
    🧳 Yatra
  </div>
  <div style="opacity:0.7; font-size:0.95rem; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:1rem;">
    Weekend Trip Recommender · India
  </div>
  <div style="opacity:0.85; font-size:1.05rem; max-width:600px;">
    Describe your ideal getaway and we'll find the perfect Indian destination — from misty hill stations to ancient temples and sun-kissed beaches.
  </div>
</div>
""", unsafe_allow_html=True)

# ── Search form ───────────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_input(
        "✍️ Describe your ideal trip",
        placeholder="e.g. peaceful hill station with forests, trekking and cool weather",
        label_visibility="collapsed",
        key="main_search"
    )
    # Sync internal state
    st.session_state.query_input = query

with col2:
    top_k = st.selectbox("Show", [5, 8, 10], index=0, label_visibility="collapsed")

def set_prompt(prompt):
    st.session_state.main_search = prompt
    st.session_state.query_input = prompt
    st.session_state.trigger_search = True

# ── Chips / quick prompts ─────────────────────────────────────────────────────
st.markdown("**Quick ideas:**")
chip_cols = st.columns(6)
chips = [
    ("🏔️ Hill station", "peaceful hill station with cool weather and trekking"),
    ("🏖️ Beach", "tropical beach with clear water and seafood"),
    ("🛕 Heritage", "ancient temples and historical monuments"),
    ("🌿 Wildlife", "national park with tiger safari and wildlife"),
    ("🏕️ Adventure", "camping adventure in forests and rivers"),
    ("🧘 Wellness", "yoga retreat peaceful spiritual destination"),
]
for i, (label, prompt) in enumerate(chips):
    with chip_cols[i]:
        st.button(label, use_container_width=True, on_click=set_prompt, args=(prompt,))

# ── Filter row ────────────────────────────────────────────────────────────────
with st.expander("⚙️ Filters (optional)"):
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        state_filter = st.selectbox("State", ["All"] + rec.get_states())
    with fc2:
        budget_filter = st.selectbox("Budget", ["All", "Budget", "Mid-range", "Premium"])
    with fc3:
        season_filter = st.selectbox("Best season", ["All", "Summer", "Monsoon", "Winter"])

# ── Search button ─────────────────────────────────────────────────────────────
search_clicked = st.button("🔍 Find my trip", type="primary", use_container_width=True)

if (search_clicked or st.session_state.trigger_search) and query.strip():
    st.session_state.trigger_search = False # Reset flag
    with st.spinner("Finding best destinations…"):
        filters = {
            "state": None if state_filter == "All" else state_filter,
            "budget": None if budget_filter == "All" else budget_filter,
            "season": None if season_filter == "All" else season_filter,
        }
        st.session_state.results = rec.recommend(query, top_k=top_k, filters=filters, api_key=user_api_key)

elif search_clicked:
    st.warning("Please enter a trip description first.")

# ── Results ───────────────────────────────────────────────────────────────────
if st.session_state.results:
    st.markdown(f"### 🗺️ Top {len(st.session_state.results)} Destinations")

    for i, place in enumerate(st.session_state.results, 1):
        score_pct = int(place["score"] * 100)
        tags_html = "".join(f'<span class="tag">{t}</span>' for t in place.get("tags", []))
        type_tags = "".join(f'<span class="tag tag-blue">{t}</span>' for t in place.get("types", []))

        already_saved = any(f["name"] == place["name"] for f in st.session_state.favourites)

        with st.container():
            st.markdown(f"""
            <div class="card">
                <div class="rank-badge">#{i}</div>
                <div class="place-name">{place['name']}</div>
                <div class="place-meta">
                    <span>📍 {place['state']}</span>
                    <span>🌡️ {place.get('climate','—')}</span>
                    <span>💰 {place.get('budget','—')}</span>
                    <span>🗓️ Best: {place.get('best_season','—')}</span>
                </div>
                {tags_html} {type_tags}
                <div class="score-bar-bg"><div class="score-bar-fill" style="width:{score_pct}%"></div></div>
                <div style="font-size:0.78rem;color:#aaa;margin-top:0.2rem">Match score: {score_pct}%</div>
                <div class="why-box">💡 {place['why']}</div>
            </div>
            """, unsafe_allow_html=True)

            btn_label = "✅ Saved" if already_saved else "♥ Save"
            if st.button(btn_label, key=f"save_{i}", disabled=already_saved):
                st.session_state.favourites.append(place)
                st.rerun()

elif search_clicked:
    st.info("No results matched. Try different keywords or remove filters.")
