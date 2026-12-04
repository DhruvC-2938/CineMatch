# 🎬 CineMatch — Movie Recommendation System

**Discover movies you'll love. Explore genres, find similar movies, and discover top-rated films.**

CineMatch is a machine learning-based movie recommendation platform built using Python and Streamlit. It helps users discover movies through genre exploration, content-based similarity, and rating-based recommendations.

---

## 🌟 Project Overview

Finding movies that match individual interests can be difficult when thousands of titles are available. CineMatch addresses this problem by analyzing movie metadata and applying recommendation techniques to help users discover relevant movies.

The platform provides three recommendation approaches:

1. **Genre-Based Filtering** — Discover movies by selecting one or multiple genres.
2. **Content-Based Filtering (TF-IDF)** — Find movies with similar genres, descriptions, taglines, and keywords.
3. **Bayesian Weighted Ratings** — Discover highly rated movies while considering the number of audience votes.

## 🚀 Live Demo

Explore CineMatch: https://cinematch-29308.streamlit.app/

## ✨ Features

- 🎭 **Explore by Genre:** Browse movies by selecting one or multiple genres.
- 🔎 **Find Similar Movies:** Select a movie and discover other movies with similar content.
- ⭐ **Top Rated Movies:** Rank movies using Bayesian weighted ratings.
- 📊 **Movie Information:** View ratings, genres, popularity, vote counts, and descriptions.
- 🎨 **Interactive UI:** Modern dark-themed interface built with Streamlit.
- 🧠 **Multiple Recommendation Models:** Compare genre-based, TF-IDF, and rating-based approaches.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / UI | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Recommendation | TF-IDF, Cosine Similarity |
| Rating Algorithm | Bayesian Weighted Rating |
| Model Storage | Joblib |
| Visualization | Matplotlib, Seaborn |
| Development | Jupyter Notebook, VS Code |

## 📂 Project Structure

```text
CineMatch/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   ├── tmdb_5000_movies.csv
│   └── movies_cleaned.csv
│
├── models/
│   ├── genre_encoder.pkl
│   ├── genre_movies.pkl
│   ├── genre_similarity.pkl
│   ├── movies_data.pkl
│   ├── rating_parameters.pkl
│   ├── tfidf_similarity.pkl
│   └── tfidf_vectorizer.pkl
│
└── notebooks/
    └── movie_recommendation.ipynb
```

## ⚙️ Recommendation Approaches

### 1. Genre-Based Filtering

Users select their preferred genres, such as Science Fiction, Action, Adventure, Comedy, or Drama.

The system filters movies matching at least one selected genre and ranks the results using weighted ratings, popularity, and vote count.

### 2. Content-Based Filtering — TF-IDF

The system builds a combined text profile using:

- Movie title
- Genres
- Overview
- Tagline
- Keywords

TF-IDF (Term Frequency–Inverse Document Frequency) converts movie descriptions into numerical feature vectors.

Cosine similarity is then used to calculate the similarity between movie profiles.

The selected movie is excluded from its own recommendations.

### 3. Bayesian Weighted Rating

Movies are ranked using a weighted rating formula that considers both the average rating and the number of votes.

**Formula:**

\[
WR = \frac{v}{v+m}R+\frac{m}{v+m}C
\]

Where:

- **R:** Average rating of the movie.
- **v:** Number of votes received by the movie.
- **m:** Minimum vote threshold.
- **C:** Average rating across the dataset.

This prevents movies with very few votes from automatically receiving the highest rankings.

## 📊 Model Evaluation

The recommendation approaches were evaluated using Precision@K.

Precision@K measures the proportion of relevant movies among the top K recommendations.

Sample evaluation results from the project notebook:

| Movie | Genre Precision@5 | TF-IDF Precision@5 |
|---|---:|---:|
| Inception | 1.00 | 0.20 |
| The Matrix | 1.00 | 0.60 |
| Interstellar | 1.00 | 0.60 |

**Rating-Based Precision@5:** 1.00

The relevance criteria are defined separately for each recommendation approach. These results represent the notebook's evaluation examples and are not a universal measure of recommendation quality.

## 🚀 Installation and Execution

### Prerequisites

- Python installed
- Git installed
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/DhruvC-2938/CineMatch.git
```

### Step 2: Navigate to the Project

```bash
cd CineMatch
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run CineMatch

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📁 Dataset

The project uses movie metadata containing information such as:

- Movie titles
- Genres
- Movie descriptions
- Keywords
- Taglines
- Audience ratings
- Vote counts
- Popularity
- Budget and revenue

The application prioritizes `movies_cleaned.csv` and can fall back to `tmdb_5000_movies.csv`.

## 🔮 Future Improvements

- Movie poster integration using a movie database API.
- Personalized recommendations based on user preferences.
- Advanced NLP-based semantic similarity.
- User accounts and recommendation history.
- Improved recommendation evaluation using additional relevance metrics.

## 👨‍💻 Author

**Dhruv Chavda**

B.Tech — Computer Science and Engineering

GitHub: [@DhruvC-2938](https://github.com/DhruvC-2938)

## 📜 License

This project is developed for educational and academic purposes.

---

**CineMatch 🎬 — Find your next favourite movie!**
