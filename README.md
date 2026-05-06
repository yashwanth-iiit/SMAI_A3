# 🧳 Yatra — Weekend Trip Recommender (T14.3)

A Streamlit web app that recommends Indian weekend destinations using **sentence-transformer embeddings + cosine similarity**, with optional Gemini API for personalised "why this place" justifications.

---

## Features
- **Natural language query** → top-k destination matches
- **Quick chips** for common trip types (beach, hill station, heritage, wildlife, …)
- **Filters** by state, budget, and best season
- **Match score bar** for transparency
- **"Why this?" justification** (Gemini API if key set, rule-based fallback otherwise)
- **Save to favourites** in sidebar (session state)

---

## Setup & Run

```bash
# 1. Clone / unzip the project
cd trip_recommender

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Set Gemini API key for AI-generated justifications
#    Get a free key at: https://aistudio.google.com/
#    Create a `.env` file in the root directory and add:
#    GEMINI_API_KEY="your_api_key_here"

# 5. Run
streamlit run app.py
```

The first run will download the `all-MiniLM-L6-v2` model (~80 MB) and cache embeddings in `cache/`.

---

## Deploying on HuggingFace Spaces

1. Create a new Space → Streamlit SDK.
2. Upload `app.py`, `recommender.py`, `requirements.txt`.
3. Add `GEMINI_API_KEY` in Space → Settings → Repository Secrets.

---

## How It Works

| Step | Detail |
|------|--------|
| **Data** | 40+ curated Indian destinations with rich descriptions, tags, climate, budget, best season |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` — 384-dim, runs on CPU |
| **Retrieval** | Cosine similarity between query embedding and all destination embeddings |
| **Filters** | Hard mask on state / budget / season before ranking |
| **Justification** | Gemini 1.5 Flash free API (1-sentence personalised reason) or rule-based fallback |

---

## Extending with GeoNames Data (optional upgrade)

The assignment mentions using the GeoNames India dump for a richer catalogue. To integrate:

```python
import zipfile, csv, requests, io

url = "https://download.geonames.org/export/dump/IN.zip"
r = requests.get(url)
z = zipfile.ZipFile(io.BytesIO(r.content))
with z.open("IN.txt") as f:
    reader = csv.reader(f, delimiter="\t")
    for row in reader:
        name, lat, lon, feature_class = row[1], row[4], row[5], row[6]
        # filter feature_class == 'S' (spots), 'T' (mountains), 'H' (water) etc.
```

Then generate descriptions using Gemini and add to the catalogue.

---

## Disclosure (LLM usage)
- Destination descriptions were drafted with Claude assistance and verified manually.
- The "why this place" justifications use the Gemini 1.5 Flash API at query time.
- All evaluation, similarity scoring, and retrieval logic is original code.

---

## Team
SMAI Assignment 3 · T14.3 · IIIT Hyderabad · 2025-26
