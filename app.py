from pathlib import Path
import ast
import json
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# THEME / CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    :root {
        --gold: #f2b544;
        --gold-light: #ffd078;
        --bg: #090b10;
        --panel: #151a25;
        --panel-2: #10141d;
        --border: #293243;
        --muted: #a5adba;
        --white: #f5f6f8;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(242,181,68,.10), transparent 28%),
            radial-gradient(circle at 90% 8%, rgba(57,91,145,.13), transparent 25%),
            var(--bg);
        color: var(--white);
    }

    [data-testid="stHeader"] {
        background: rgba(9,11,16,.88);
    }

    [data-testid="stSidebar"] {
        background: #0e121a;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Outfit', sans-serif !important;
        letter-spacing: -0.4px;
        color: var(--white);
    }

    .hero {
        padding: 2.2rem 2.3rem;
        border: 1px solid #343b4b;
        border-radius: 22px;
        background:
            linear-gradient(115deg, rgba(23,29,42,.98), rgba(12,15,22,.96)),
            radial-gradient(circle at 85% 20%, rgba(242,181,68,.22), transparent 35%);
        margin: .5rem 0 1.6rem 0;
        box-shadow: 0 18px 55px rgba(0,0,0,.22);
    }

    .hero-kicker {
        color: var(--gold-light);
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: .76rem;
        font-weight: 700;
        margin-bottom: .6rem;
    }

    .hero-title {
        font-family: 'Outfit', sans-serif;
        font-size: clamp(2.3rem, 5vw, 4rem);
        line-height: 1.05;
        font-weight: 800;
        margin: 0;
        color: #fff;
    }

    .hero-copy {
        color: #b5bdca;
        font-size: 1.05rem;
        max-width: 760px;
        margin-top: .9rem;
        line-height: 1.7;
    }

    .metric-card {
        background: linear-gradient(145deg, #171d29, #111620);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        min-height: 112px;
    }

    .metric-label {
        color: #b7bfcc;
        font-size: .78rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 700;
    }

    .metric-value {
        color: var(--gold);
        font-family: 'Outfit', sans-serif;
        font-size: 2.1rem;
        font-weight: 700;
        margin-top: .15rem;
    }

    .feature-card {
        background: linear-gradient(145deg, #141a25, #0f131b);
        border: 1px solid #30394a;
        border-radius: 16px;
        padding: 1.25rem;
        min-height: 190px;
        margin-bottom: .5rem;
    }

    .feature-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.35rem;
        font-weight: 700;
        color: #fff;
        margin-bottom: .45rem;
    }

    .feature-copy {
        color: #b4bdca;
        min-height: 45px;
        line-height: 1.55;
        font-size: .95rem;
    }

    .section-caption {
        color: var(--muted);
        margin-top: -.45rem;
        margin-bottom: 1.1rem;
    }

    .movie-card {
        background: #151b27;
        border: 1px solid #2a3445;
        border-radius: 14px;
        padding: 1rem;
        min-height: 150px;
        margin-bottom: .5rem;
    }

    .movie-name {
        color: #fff;
        font-family: 'Outfit', sans-serif;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: .5rem;
    }

    .movie-rating {
        color: var(--gold-light);
        font-weight: 700;
        font-size: .9rem;
        margin: .45rem 0;
    }

    .movie-meta {
        color: #aab3c1;
        font-size: .82rem;
        line-height: 1.5;
    }

    .stButton > button {
        background: linear-gradient(100deg, #f2b544, #e7a331);
        color: #17120a;
        border: 1px solid #f6c66c;
        border-radius: 10px;
        min-height: 2.75rem;
        font-weight: 700;
        transition: all .18s ease;
    }

    .stButton > button:hover {
        background: #ffd078;
        color: #17120a;
        border-color: #ffd078;
        transform: translateY(-1px);
        box-shadow: 0 7px 20px rgba(242,181,68,.16);
    }

    .stButton > button:focus {
        box-shadow: 0 0 0 .18rem rgba(242,181,68,.22);
        border-color: var(--gold-light);
    }

    .stSelectbox label, .stMultiSelect label, .stSlider label {
        color: #e9edf3 !important;
        font-weight: 600 !important;
    }

    div[data-baseweb="select"] > div {
        background: #151b27;
        border-color: #354054;
    }

    .stDataFrame {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }

    .info-note {
        background: rgba(242,181,68,.08);
        border: 1px solid rgba(242,181,68,.28);
        border-radius: 12px;
        padding: .9rem 1rem;
        color: #e8d4ac;
        line-height: 1.55;
    }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PATHS AND DATA LOADING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"


def find_dataset():
    """Find the cleaned dataset first, then the original TMDB CSV."""
    candidates = [
        DATA_DIR / "movies_cleaned.csv",
        DATA_DIR / "tmdb_5000_movies.csv",
        BASE_DIR / "movies_cleaned.csv",
        BASE_DIR / "tmdb_5000_movies.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def parse_genre_value(value):
    """Convert TMDB JSON genres, Python lists, or plain text into a list."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []

    if isinstance(value, list):
        items = value
    else:
        raw = str(value).strip()
        if not raw:
            return []

        items = None
        # TMDB CSV commonly stores genres as JSON text.
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(raw)
                if isinstance(parsed, list):
                    items = parsed
                    break
            except Exception:
                pass

        if items is None:
            # Handles delimited values and cleaned TMDB strings such as
            # "Action Adventure Science Fiction" without splitting
            # multi-word genres like "Science Fiction" into separate tokens.
            raw = raw.replace("|", ",").replace(";", ",")
            if "," in raw:
                items = [part.strip() for part in raw.split(",")]
            else:
                known_genres = [
                    "Science Fiction", "TV Movie", "Foreign", "History",
                    "Adventure", "Animation", "Comedy", "Crime", "Documentary",
                    "Drama", "Family", "Fantasy", "Music", "Mystery", "Romance",
                    "Thriller", "War", "Western", "Action", "Horror"
                ]
                remaining = raw.casefold()
                found = []
                for genre in sorted(known_genres, key=len, reverse=True):
                    pattern = r"(?<![a-z])" + re.escape(genre.casefold()) + r"(?![a-z])"
                    if re.search(pattern, remaining):
                        found.append(genre)
                        remaining = re.sub(pattern, " ", remaining)
                items = found if found else [raw.strip()]

    result = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name", "")
        else:
            name = str(item)
        name = name.strip()
        if name and name.lower() not in {"nan", "none"} and name not in result:
            result.append(name)
    return result


def safe_text(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


@st.cache_data(show_spinner="Loading the movie dataset...")
def load_movies():
    path = find_dataset()
    if path is None:
        return pd.DataFrame(), None, (
            "Dataset not found. Place movies_cleaned.csv inside the dataset folder."
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return pd.DataFrame(), path, f"Could not read dataset: {exc}"

    if df.empty:
        return df, path, "The dataset is empty."

    # Normalize common column names.
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "title" not in df.columns and "original_title" in df.columns:
        df["title"] = df["original_title"]

    if "title" not in df.columns:
        return pd.DataFrame(), path, "The dataset must contain a 'title' column."

    if "genres" not in df.columns:
        df["genres"] = ""

    for col in ["overview", "tagline", "keywords", "original_title"]:
        if col not in df.columns:
            df[col] = ""

    for col in ["vote_average", "vote_count", "popularity", "budget", "revenue", "runtime"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["genre_list"] = df["genres"].apply(parse_genre_value)
    df["genre_text"] = df["genre_list"].apply(lambda x: " ".join(x))
    df["overview"] = df["overview"].apply(safe_text)
    df["tagline"] = df["tagline"].apply(safe_text)
    df["keywords"] = df["keywords"].apply(safe_text)

    # Remove records without a usable title.
    df = df[df["title"].ne("")].copy()
    df = df.drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)

    # Bayesian weighted rating: balances rating with vote volume.
    C = float(df["vote_average"].mean()) if len(df) else 0.0
    m = float(df["vote_count"].quantile(0.70)) if len(df) else 0.0
    if m <= 0:
        m = 1.0

    v = df["vote_count"]
    R = df["vote_average"]
    df["weighted_rating"] = np.where(
        v + m > 0,
        (v / (v + m)) * R + (m / (v + m)) * C,
        C,
    )

    # Text used by TF-IDF content similarity.
    df["content_text"] = (
        df["title"].fillna("") + " " +
        df["genre_text"].fillna("") + " " +
        df["overview"].fillna("") + " " +
        df["tagline"].fillna("") + " " +
        df["keywords"].fillna("")
    ).str.lower()

    return df.reset_index(drop=True), path, None


movies, DATASET_PATH, DATA_ERROR = load_movies()


# ============================================================
# MODEL COMPONENTS
# ============================================================

@st.cache_resource(show_spinner="Preparing recommendation models...")
def build_content_model(content_text):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=12000,
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(content_text)
    similarity = cosine_similarity(matrix, dense_output=False)
    return vectorizer, matrix, similarity


@st.cache_resource(show_spinner="Loading recommendation model files...")
def load_saved_models():
    saved = {}
    if not MODEL_DIR.exists():
        return saved
    for filename in [
        "genre_encoder.pkl",
        "genre_movies.pkl",
        "genre_similarity.pkl",
        "movies_data.pkl",
        "rating_parameters.pkl",
        "tfidf_similarity.pkl",
        "tfidf_vectorizer.pkl",
    ]:
        file_path = MODEL_DIR / filename
        if file_path.exists():
            try:
                saved[filename] = joblib.load(file_path)
            except Exception:
                # The app can still operate by building models from the CSV.
                pass
    return saved


saved_models = load_saved_models() if not movies.empty else {}

if not movies.empty:
    try:
        _, tfidf_matrix, tfidf_similarity = build_content_model(
            tuple(movies["content_text"].tolist())
        )
    except Exception:
        tfidf_matrix = None
        tfidf_similarity = None
else:
    tfidf_matrix = None
    tfidf_similarity = None


# ============================================================
# RECOMMENDATION FUNCTIONS
# ============================================================

def genre_recommendations(selected_genres, top_n=20, min_rating=0.0):
    """Recommend movies belonging to one or more selected genres."""
    if movies.empty or not selected_genres:
        return pd.DataFrame()

    selected = {g.casefold() for g in selected_genres}

    def matches(genres):
        return bool(selected.intersection({g.casefold() for g in genres}))

    result = movies[movies["genre_list"].apply(matches)].copy()
    result = result[result["vote_average"] >= float(min_rating)]
    result = result.sort_values(
        ["weighted_rating", "popularity", "vote_count"],
        ascending=False,
    )
    return result.head(int(top_n))


def similar_movie_recommendations(movie_title, top_n=10):
    """Find movies similar to a selected title using TF-IDF content similarity."""
    if movies.empty or tfidf_similarity is None:
        return pd.DataFrame()

    matches = movies.index[movies["title"].str.casefold() == movie_title.casefold()]
    if len(matches) == 0:
        return pd.DataFrame()

    movie_index = int(matches[0])
    scores = np.asarray(tfidf_similarity[movie_index].todense()).ravel()
    ranked_indices = np.argsort(scores)[::-1]
    ranked_indices = [
        int(idx) for idx in ranked_indices
        if int(idx) != movie_index and scores[int(idx)] > 0
    ][: int(top_n)]

    result = movies.iloc[ranked_indices].copy()
    result["similarity_score"] = [float(scores[idx]) for idx in ranked_indices]
    return result.sort_values(
        ["similarity_score", "weighted_rating"],
        ascending=False,
    )


def top_rated_recommendations(top_n=20, min_votes=100):
    if movies.empty:
        return pd.DataFrame()
    result = movies[movies["vote_count"] >= int(min_votes)].copy()
    return result.sort_values(
        ["weighted_rating", "vote_count"],
        ascending=False,
    ).head(int(top_n))


def format_genres(genre_list):
    return ", ".join(genre_list) if genre_list else "Genre not available"


def render_movie_cards(data, columns=3, show_similarity=False):
    """Render movie results in responsive Streamlit columns."""
    if data is None or data.empty:
        st.info("No movies found for these settings. Try another genre or lower the filters.")
        return

    for start in range(0, len(data), columns):
        row = st.columns(columns)
        for offset, (_, movie) in enumerate(data.iloc[start:start + columns].iterrows()):
            with row[offset]:
                title = safe_text(movie.get("title", "Untitled"))
                genres = format_genres(movie.get("genre_list", []))
                rating = float(movie.get("vote_average", 0) or 0)
                votes = int(movie.get("vote_count", 0) or 0)
                popularity = float(movie.get("popularity", 0) or 0)
                overview = safe_text(movie.get("overview", ""))

                st.markdown(
                    f"""
                    <div class="movie-card">
                        <div class="movie-name">🎬 {title}</div>
                        <div class="movie-rating">★ {rating:.1f}/10</div>
                        <div class="movie-meta">{genres}</div>
                        <div class="movie-meta" style="margin-top:8px;">
                            {votes:,} votes · Popularity {popularity:.1f}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if show_similarity and "similarity_score" in movie.index:
                    st.caption(f"Content similarity: {float(movie['similarity_score']):.3f}")

                if overview:
                    with st.expander("Movie overview"):
                        st.write(overview)
                else:
                    st.caption("No overview available in the dataset.")


# ============================================================
# SESSION STATE AND NAVIGATION
# ============================================================

PAGES = [
    "Home",
    "Explore by Genre",
    "Find Similar Movies",
    "Top Rated Movies",
    "About the Project",
]

if "page_navigation" not in st.session_state:
    st.session_state["page_navigation"] = "Home"


def navigate_to(page_name):
    if page_name in PAGES:
        st.session_state["page_navigation"] = page_name


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding:0 .25rem .8rem .25rem;">
            <div style="font-family:Outfit;font-size:1.8rem;font-weight:800;color:#f2b544;">
                🎬 CineMatch
            </div>
            <div style="font-size:.72rem;letter-spacing:1.4px;color:#929cab;">
                YOUR MOVIE DISCOVERY SPACE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    st.radio(
        "NAVIGATION",
        PAGES,
        key="page_navigation",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**RECOMMENDATION METHODS**")
    st.caption("🎭 Genre-based filtering")
    st.caption("🧠 TF-IDF content similarity")
    st.caption("⭐ Bayesian weighted ratings")

    st.divider()
    if not movies.empty:
        st.caption(f"Dataset loaded · {len(movies):,} movies")
    else:
        st.caption("Dataset not loaded")


# ============================================================
# SHARED HEADER
# ============================================================

if movies.empty:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Movie recommendation platform</div>
            <div class="hero-title">CineMatch 🎬</div>
            <div class="hero-copy">
                Discover movies through genre exploration, content similarity,
                and rating-based recommendations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(DATA_ERROR or "The movie dataset could not be loaded.")
    st.markdown(
        """
        **Required project structure**
        ```text
        Movie-Recommendation-System/
        ├── app.py
        ├── dataset/
        │   └── movies_cleaned.csv
        └── models/
            ├── genre_encoder.pkl
            ├── genre_movies.pkl
            ├── genre_similarity.pkl
            ├── movies_data.pkl
            ├── rating_parameters.pkl
            ├── tfidf_similarity.pkl
            └── tfidf_vectorizer.pkl
        ```
        The model files are optional for this version; CineMatch builds its
        content-similarity model from the CSV when needed.
        """
    )
    st.stop()


# ============================================================
# HOME PAGE
# ============================================================

current_page = st.session_state["page_navigation"]

if current_page == "Home":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Find your next favourite film</div>
            <div class="hero-title">CineMatch <span style="color:#f2b544;">🎬</span></div>
            <div class="hero-copy">
                A smarter way to discover movies. Explore genres, find films with
                similar content, and browse highly rated titles — all in one place.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(3)
    metrics = [
        ("TOTAL MOVIES", f"{len(movies):,}"),
        ("AVAILABLE GENRES", str(len({g for values in movies["genre_list"] for g in values}))),
        ("RECOMMENDATION METHODS", "3"),
    ]
    for col, (label, value) in zip(metric_cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("## Explore CineMatch")
    st.markdown('<div class="section-caption">Choose your preferred way to discover movies.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">🎭 Explore by Genre</div>
                <div class="feature-copy">
                    Browse movies belonging to your favourite genre or combine
                    multiple genres to narrow your discovery.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Explore Genres →",
            key="home_genre",
            use_container_width=True,
            on_click=navigate_to,
            args=("Explore by Genre",),
        )

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">⭐ Top Rated Movies</div>
                <div class="feature-copy">
                    Discover highly rated films using a weighted rating that
                    considers both audience scores and vote counts.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "View Top Movies →",
            key="home_rating",
            use_container_width=True,
            on_click=navigate_to,
            args=("Top Rated Movies",),
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">🔎 Find Similar Movies</div>
                <div class="feature-copy">
                    Select a movie and discover other titles with similar
                    genres, keywords, and descriptions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Find Similar →",
            key="home_similar",
            use_container_width=True,
            on_click=navigate_to,
            args=("Find Similar Movies",),
        )

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">🧠 About CineMatch</div>
                <div class="feature-copy">
                    Understand the dataset, recommendation approaches,
                    text processing, and model evaluation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "About the Project →",
            key="home_about",
            use_container_width=True,
            on_click=navigate_to,
            args=("About the Project",),
        )

    st.write("")
    st.markdown("## Popular Movies")
    popular = movies.sort_values(
        ["popularity", "vote_count"],
        ascending=False,
    ).head(6)
    render_movie_cards(popular, columns=3)


# ============================================================
# EXPLORE BY GENRE
# ============================================================

elif current_page == "Explore by Genre":
    st.markdown("# 🎭 Explore by Genre")
    st.markdown(
        '<div class="section-caption">Choose a genre to discover movies from that category. '
        'You can select more than one genre.</div>',
        unsafe_allow_html=True,
    )

    all_genres = sorted({g for values in movies["genre_list"] for g in values})
    if not all_genres:
        st.warning("No genre information was found in the dataset.")
    else:
        selected_genres = st.multiselect(
            "Select genre(s)",
            options=all_genres,
            default=["Science Fiction"] if "Science Fiction" in all_genres else [],
            placeholder="Choose one or more genres",
        )

        left, right = st.columns(2)
        with left:
            min_rating = st.slider("Minimum audience rating", 0.0, 10.0, 0.0, 0.5)
        with right:
            result_count = st.selectbox("Number of movies", [10, 20, 30, 50], index=1)

        if selected_genres:
            results = genre_recommendations(
                selected_genres,
                top_n=result_count,
                min_rating=min_rating,
            )
            st.markdown(f"### {len(results)} movies found")
            st.caption("Results match at least one of the selected genres and are ranked by weighted rating, popularity, and vote count.")
            render_movie_cards(results, columns=3)
        else:
            st.info("Select at least one genre to see recommendations.")


# ============================================================
# FIND SIMILAR MOVIES
# ============================================================

elif current_page == "Find Similar Movies":
    st.markdown("# 🔎 Find Similar Movies")
    st.markdown(
        '<div class="section-caption">Choose a movie as a reference. CineMatch compares its genre, '
        'overview, tagline, and keyword information with other movies.</div>',
        unsafe_allow_html=True,
    )

    titles = sorted(movies["title"].dropna().unique().tolist(), key=str.casefold)
    selected_title = st.selectbox(
        "Choose a movie",
        titles,
        index=(titles.index("Inception") if "Inception" in titles else 0),
    )
    result_count = st.selectbox("Number of similar movies", [5, 10, 15, 20], index=1)

    if st.button("Find Similar Movies", key="run_similar", use_container_width=True):
        st.session_state["last_similar_title"] = selected_title
        st.session_state["last_similar_count"] = result_count

    if st.session_state.get("last_similar_title"):
        result_title = st.session_state["last_similar_title"]
        result_count = st.session_state.get("last_similar_count", 10)

        selected_row = movies[movies["title"].str.casefold() == result_title.casefold()].iloc[0]
        st.markdown("### Selected movie")
        st.markdown(
            f"""
            <div class="movie-card">
                <div class="movie-name">🎬 {safe_text(selected_row['title'])}</div>
                <div class="movie-rating">★ {float(selected_row['vote_average']):.1f}/10</div>
                <div class="movie-meta">{format_genres(selected_row['genre_list'])}</div>
                <div class="movie-meta" style="margin-top:8px;">{safe_text(selected_row['overview'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        similar = similar_movie_recommendations(result_title, result_count)
        st.markdown("### Recommended movies")
        st.caption("Ranked by TF-IDF cosine similarity. The selected movie is excluded from its own recommendations.")
        render_movie_cards(similar, columns=3, show_similarity=True)


# ============================================================
# TOP RATED MOVIES
# ============================================================

elif current_page == "Top Rated Movies":
    st.markdown("# ⭐ Top Rated Movies")
    st.markdown(
        '<div class="section-caption">Rank movies using Bayesian weighted ratings, '
        'which reduce the effect of titles with very few votes.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        min_votes = st.slider("Minimum number of votes", 0, 5000, 100, 50)
    with right:
        result_count = st.selectbox("Number of movies", [10, 20, 30, 50], index=1)

    results = top_rated_recommendations(result_count, min_votes)
    st.markdown(f"### Top {len(results)} movies")
    if not results.empty:
        display_cols = [
            "title", "genre_text", "vote_average", "vote_count", "weighted_rating"
        ]
        table = results[display_cols].rename(
            columns={
                "title": "Movie",
                "genre_text": "Genres",
                "vote_average": "Rating / 10",
                "vote_count": "Votes",
                "weighted_rating": "Weighted rating",
            }
        ).reset_index(drop=True)
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.write("")
        render_movie_cards(results, columns=3)
    else:
        st.info("No movies meet the selected minimum vote count.")


# ============================================================
# ABOUT THE PROJECT
# ============================================================

elif current_page == "About the Project":
    st.markdown("# 🧠 About CineMatch")
    st.markdown(
        "CineMatch is a movie recommendation application that uses movie metadata "
        "to help users discover films through different recommendation approaches."
    )

    st.markdown("## Recommendation approaches")

    with st.container(border=True):
        st.markdown("### 1. Genre-based recommendation")
        st.write(
            "Users select one or more genres, such as Science Fiction, Comedy, "
            "or Adventure. The application filters movies that match at least "
            "one selected genre and ranks the results using weighted rating, "
            "popularity, and vote count."
        )

    with st.container(border=True):
        st.markdown("### 2. Content-based recommendation using TF-IDF")
        st.write(
            "The application combines available text fields such as title, genres, "
            "overview, tagline, and keywords. TF-IDF converts this text into numerical "
            "vectors, and cosine similarity measures how closely two movie profiles match."
        )

    with st.container(border=True):
        st.markdown("### 3. Rating-based recommendation")
        st.write(
            "The application uses a Bayesian weighted rating. This balances a movie's "
            "average rating with the overall dataset average and the number of votes, "
            "so a movie with only a few votes is not automatically ranked above "
            "well-established titles."
        )

    st.markdown("## Dataset information")
    st.write(f"- **Dataset file:** `{DATASET_PATH.name if DATASET_PATH else 'Not found'}`")
    st.write(f"- **Number of movies loaded:** {len(movies):,}")
    st.write(f"- **Genres identified:** {len({g for values in movies['genre_list'] for g in values})}")
    st.write("- **Main fields used:** title, genres, overview, tagline, keywords, vote average, vote count, and popularity.")

    st.markdown("## Model evaluation")
    st.write(
        "Precision@K can be used to measure the proportion of relevant movies "
        "within the top K recommendations. The relevance definition should match "
        "the recommendation task: genre overlap for genre recommendations, and "
        "content similarity or manually judged relevance for content-based recommendations."
    )

    st.markdown("## Project limitations")
    st.write(
        "- Recommendations depend on the completeness and quality of the dataset.\n"
        "- Missing descriptions or keywords can reduce content similarity quality.\n"
        "- Genre filtering returns movies matching at least one selected genre.\n"
        "- TF-IDF captures text overlap; it does not understand plot meaning like a language model."
    )

    st.markdown(
        '<div class="info-note">CineMatch is a content-based and metadata-driven academic '
        'demonstration. Its recommendations are generated from the supplied dataset and '
        'are not live streaming or personalised user-history recommendations.</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.markdown(
    """
    <div style="text-align:center;color:#7f8998;font-size:.82rem;padding:.5rem 0 1rem 0;">
        CineMatch 🎬 · Movie Recommendation System · Built with Python, Pandas,
        Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
