"""
BookWise - A Content-Based Book Recommendation System
Built with Python + Streamlit.

How it works (content-based filtering):
1. Each book has text features (category + keywords + description).
2. Text is converted into TF-IDF vectors.
3. Cosine similarity measures how close two books (or a user profile and a book) are.
4. The most similar books that the user has not already chosen are recommended.
"""

import re

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. IN-MEMORY DATASET (15 books, 3 categories)
# ---------------------------------------------------------------------------
BOOKS = [
    # ---- Fiction ----
    {"id": 1, "title": "The Alchemist", "author": "Paulo Coelho", "category": "Fiction",
     "keywords": "journey destiny dreams spiritual adventure self-discovery",
     "description": "A young shepherd travels in search of treasure and learns to follow his dreams and listen to his heart."},
    {"id": 2, "title": "1984", "author": "George Orwell", "category": "Fiction",
     "keywords": "dystopia surveillance government control freedom truth",
     "description": "In a totalitarian society ruled by constant surveillance, one man struggles to think freely and find the truth."},
    {"id": 3, "title": "To Kill a Mockingbird", "author": "Harper Lee", "category": "Fiction",
     "keywords": "justice racism childhood morality courage society",
     "description": "A young girl watches her father, a lawyer, defend an innocent man and learns about justice and prejudice."},
    {"id": 4, "title": "The Great Gatsby", "author": "F. Scott Fitzgerald", "category": "Fiction",
     "keywords": "wealth love ambition american-dream society tragedy",
     "description": "A mysterious millionaire chases love and status in the glittering but empty world of 1920s America."},
    {"id": 5, "title": "Pride and Prejudice", "author": "Jane Austen", "category": "Fiction",
     "keywords": "romance class society marriage manners family",
     "description": "Elizabeth Bennet navigates family pressure, social class and misjudgement on the path to love."},

    # ---- Science & Technology ----
    {"id": 6, "title": "A Brief History of Time", "author": "Stephen Hawking", "category": "Science & Technology",
     "keywords": "universe cosmos physics black-holes time space",
     "description": "An accessible explanation of the universe, from the Big Bang and black holes to the nature of time."},
    {"id": 7, "title": "Cosmos", "author": "Carl Sagan", "category": "Science & Technology",
     "keywords": "universe astronomy space exploration science wonder",
     "description": "A journey through space and time exploring the origins of life, planets, stars and human curiosity."},
    {"id": 8, "title": "The Selfish Gene", "author": "Richard Dawkins", "category": "Science & Technology",
     "keywords": "evolution genes biology life natural-selection science",
     "description": "Explains evolution from the gene's point of view and how natural selection shapes behaviour."},
    {"id": 9, "title": "The Innovators", "author": "Walter Isaacson", "category": "Science & Technology",
     "keywords": "computers internet technology innovation history collaboration",
     "description": "The story of the people who created the computer and the internet and how teamwork drives innovation."},
    {"id": 10, "title": "Life 3.0", "author": "Max Tegmark", "category": "Science & Technology",
     "keywords": "artificial-intelligence future technology society ethics machines",
     "description": "Explores how artificial intelligence may reshape society, work and the future of life itself."},

    # ---- Self-Development ----
    {"id": 11, "title": "Atomic Habits", "author": "James Clear", "category": "Self-Development",
     "keywords": "habits productivity routine improvement discipline change",
     "description": "A practical guide to building good habits and breaking bad ones through small, consistent changes."},
    {"id": 12, "title": "Deep Work", "author": "Cal Newport", "category": "Self-Development",
     "keywords": "focus productivity concentration distraction work technology",
     "description": "Argues that the ability to focus without distraction is a rare skill that brings success in modern work."},
    {"id": 13, "title": "Mindset", "author": "Carol S. Dweck", "category": "Self-Development",
     "keywords": "growth learning psychology motivation improvement belief",
     "description": "Shows how believing abilities can grow leads to learning, resilience and achievement."},
    {"id": 14, "title": "Thinking, Fast and Slow", "author": "Daniel Kahneman", "category": "Self-Development",
     "keywords": "psychology decision-making thinking bias behaviour mind",
     "description": "Explores two systems of thought and the biases that influence our judgments and decisions."},
    {"id": 15, "title": "The 7 Habits of Highly Effective People", "author": "Stephen R. Covey", "category": "Self-Development",
     "keywords": "habits effectiveness character leadership goals discipline",
     "description": "Presents principles of personal effectiveness built on character, goals and responsibility."},
]


# ---------------------------------------------------------------------------
# 2. RECOMMENDATION ENGINE (content-based filtering)
# ---------------------------------------------------------------------------
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "her", "his", "in", "is", "it", "its", "of", "on", "one", "or", "our", "that",
    "the", "their", "them", "to", "was", "we", "which", "who", "with", "how",
    "through", "into", "can", "may", "us", "own",
}


def tokenize(text):
    """Lower-case the text and split it into words (stop words removed)."""
    words = re.findall(r"\b\w\w+\b", text.lower())
    return [w for w in words if w not in STOP_WORDS]


def normalize(vec):
    """Scale a vector to length 1 so that dot product = cosine similarity."""
    length = np.linalg.norm(vec)
    return vec / length if length > 0 else vec


def vectorize(text, model):
    """Turn free text into a TF-IDF vector using the book vocabulary."""
    vec = np.zeros(len(model["vocab"]))
    for word in tokenize(text):
        if word in model["index"]:
            vec[model["index"][word]] += 1
    return normalize(vec * model["idf"])


@st.cache_resource
def build_model():
    """Convert every book into a TF-IDF vector and pre-compute similarity."""
    df = pd.DataFrame(BOOKS)
    # Keywords are repeated so they weigh more than the description text.
    df["features"] = df["category"] + " " + (df["keywords"] + " ") * 2 + df["description"]

    docs = [tokenize(text) for text in df["features"]]
    vocab = sorted({w for doc in docs for w in doc})
    index = {w: i for i, w in enumerate(vocab)}
    n_docs = len(docs)

    # Term frequency: how often each word appears in each book
    tf = np.zeros((n_docs, len(vocab)))
    for row, doc in enumerate(docs):
        for w in doc:
            tf[row, index[w]] += 1

    # Inverse document frequency: rarer words get a higher weight
    doc_freq = (tf > 0).sum(axis=0)
    idf = np.log((1 + n_docs) / (1 + doc_freq)) + 1

    matrix = np.array([normalize(row) for row in tf * idf])
    similarity = matrix @ matrix.T  # cosine similarity between all books
    model = {"vocab": vocab, "index": index, "idf": idf}
    return df, model, matrix, similarity


def shared_terms(model, vec_a, vec_b, top_n=4):
    """Return the strongest terms two vectors share (used as the 'why')."""
    overlap = vec_a * vec_b
    top = overlap.argsort()[::-1][:top_n]
    return [model["vocab"][i] for i in top if overlap[i] > 0]


def recommend_similar(book_id, top_n, category_filter):
    """Recommend books most similar to one selected book."""
    df, model, matrix, similarity = build_model()
    idx = df.index[df["id"] == book_id][0]
    ranked = similarity[idx].argsort()[::-1]
    results = []
    for i in ranked:
        if i == idx:
            continue
        if category_filter != "All" and df.loc[i, "category"] != category_filter:
            continue
        why = shared_terms(model, matrix[idx], matrix[i])
        results.append((df.loc[i], similarity[idx][i], why))
        if len(results) == top_n:
            break
    return results


def recommend_for_profile(liked_ids, interest_text, top_n, category_filter):
    """Build a user profile from liked books + typed interests, then rank books."""
    df, model, matrix, _ = build_model()

    liked_idx = [df.index[df["id"] == b][0] for b in liked_ids]
    profile = np.zeros(matrix.shape[1])
    if liked_idx:
        profile += matrix[liked_idx].mean(axis=0)
    if interest_text.strip():
        profile += vectorize(interest_text, model)
    if profile.sum() == 0:
        return []
    profile = normalize(profile)

    scores = matrix @ profile  # cosine similarity with every book
    results = []
    for i in scores.argsort()[::-1]:
        if i in liked_idx or scores[i] <= 0:
            continue
        if category_filter != "All" and df.loc[i, "category"] != category_filter:
            continue
        why = shared_terms(model, profile, matrix[i])
        results.append((df.loc[i], scores[i], why))
        if len(results) == top_n:
            break
    return results


# ---------------------------------------------------------------------------
# 3. USER INTERFACE
# ---------------------------------------------------------------------------
def show_book_card(book, score=None, why=None):
    with st.container(border=True):
        st.markdown(f"**{book['title']}**  \n*{book['author']}* · `{book['category']}`")
        st.write(book["description"])
        if score is not None:
            st.progress(min(float(score), 1.0), text=f"Match score: {score * 100:.1f}%")
        if why:
            st.caption("Why recommended — shared themes: " + ", ".join(why))


def main():
    st.set_page_config(page_title="BookWise", page_icon="📚", layout="wide")
    df, _, _, _ = build_model()
    categories = ["All"] + sorted(df["category"].unique())
    titles = dict(zip(df["id"], df["title"]))

    if "liked" not in st.session_state:  # in-memory storage per session
        st.session_state.liked = []

    st.title("📚 BookWise")
    st.caption("A content-based book recommendation system · Python + Streamlit")

    # Sidebar settings
    st.sidebar.header("Settings")
    top_n = st.sidebar.slider("Number of recommendations", 1, 10, 4)
    category_filter = st.sidebar.selectbox("Limit results to category", categories)
    st.sidebar.divider()
    st.sidebar.metric("Books in catalogue", len(df))
    st.sidebar.metric("Books you liked", len(st.session_state.liked))

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔍 Similar to a book", "⭐ My profile", "📖 Catalogue", "ℹ️ How it works"]
    )

    # --- Tab 1: item-to-item recommendation
    with tab1:
        st.subheader("Find books similar to one you enjoyed")
        chosen = st.selectbox("Choose a book", df["id"], format_func=lambda x: titles[x])
        show_book_card(df[df["id"] == chosen].iloc[0])
        if st.button("Recommend similar books", type="primary"):
            recs = recommend_similar(chosen, top_n, category_filter)
            if not recs:
                st.warning("No books match this filter. Try choosing 'All'.")
            for book, score, why in recs:
                show_book_card(book, score, why)

    # --- Tab 2: profile-based recommendation
    with tab2:
        st.subheader("Build your reading profile")
        st.session_state.liked = st.multiselect(
            "Books you liked",
            df["id"],
            default=st.session_state.liked,
            format_func=lambda x: titles[x],
        )
        interests = st.text_input(
            "Topics you are interested in (optional)",
            placeholder="e.g. artificial intelligence, love, productivity",
        )
        if st.button("Get my recommendations", type="primary"):
            recs = recommend_for_profile(
                st.session_state.liked, interests, top_n, category_filter
            )
            if not recs:
                st.warning("Select at least one book or type some interests first.")
            for book, score, why in recs:
                show_book_card(book, score, why)

    # --- Tab 3: browse
    with tab3:
        st.subheader("Browse all books")
        cat = st.radio("Category", categories, horizontal=True)
        view = df if cat == "All" else df[df["category"] == cat]
        st.dataframe(
            view[["title", "author", "category", "keywords"]],
            hide_index=True,
            use_container_width=True,
        )

    # --- Tab 4: explanation
    with tab4:
        st.subheader("How BookWise recommends books")
        st.markdown(
            """
**Method: Content-Based Filtering**

1. **Features** – each book is described by its category, keywords and description.
2. **TF-IDF vectorisation** – text is turned into numbers; words that are distinctive
   to a book receive higher weight than common words.
3. **Cosine similarity** – measures the angle between two vectors (0 = unrelated, 1 = identical).
4. **Ranking** – books are sorted by similarity; the book(s) you already chose are excluded.
5. **Profile mode** – the vectors of the books you liked are averaged (plus your typed interests)
   to form a user profile, which is compared with every book.

**Limitations:** only 15 sample books, no real user ratings, and no collaborative
filtering. Data is stored in memory and resets when the app restarts.
            """
        )


if __name__ == "__main__":
    main()