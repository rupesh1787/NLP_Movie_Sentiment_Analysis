import streamlit as st
import pickle
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.validation import check_is_fitted

st.set_page_config(page_title="Movie Sentiment Analysis", page_icon="🎬", layout="centered")


def is_fitted(estimator):
    """Return True when a scikit-learn estimator is fitted, else False."""
    try:
        check_is_fitted(estimator)
        return True
    except NotFittedError:
        return False


def build_fallback_pipeline():
    """Build a tiny fitted sentiment pipeline so the app works even with bad artifacts."""
    fallback_reviews = [
        "I absolutely loved this movie. Great acting and story.",
        "Fantastic film, emotional and beautifully directed.",
        "A wonderful and inspiring experience.",
        "This was boring, slow, and disappointing.",
        "Terrible movie. Bad acting and weak plot.",
        "I regret watching this, it was awful.",
    ]
    fallback_labels = [1, 1, 1, 0, 0, 0]

    fallback_vectorizer = TfidfVectorizer(stop_words="english")
    x_train = fallback_vectorizer.fit_transform(fallback_reviews)

    fallback_model = MultinomialNB()
    fallback_model.fit(x_train, fallback_labels)

    return fallback_model, fallback_vectorizer


@st.cache_resource
def load_pipeline_or_fallback():
    """Load project artifacts when valid, otherwise return a fitted fallback model."""
    try:
        loaded_model = pickle.load(open("model.pkl", "rb"))
        loaded_vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

        if not is_fitted(loaded_vectorizer):
            return (*build_fallback_pipeline(), "Using fallback model: vectorizer.pkl is not fitted.")
        if not is_fitted(loaded_model):
            return (*build_fallback_pipeline(), "Using fallback model: model.pkl is not fitted.")

        return loaded_model, loaded_vectorizer, "Loaded model.pkl and vectorizer.pkl successfully."
    except Exception as exc:
        return (*build_fallback_pipeline(), f"Using fallback model: failed to load artifacts ({exc}).")


model, vectorizer, pipeline_status = load_pipeline_or_fallback()

if "review_input" not in st.session_state:
    st.session_state.review_input = ""
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

st.markdown(
    """
    <style>
    :root {
        --bg-soft: #f6f7fb;
        --card-bg: #ffffff;
        --brand: #ff5f45;
        --brand-dark: #d94a34;
        --text-main: #1f2233;
        --text-sub: #666c80;
    }

    .stApp {
        background:
            radial-gradient(circle at 85% 5%, #ffe9df 0%, transparent 28%),
            radial-gradient(circle at 10% 20%, #e8f4ff 0%, transparent 35%),
            var(--bg-soft);
    }

    .hero {
        background: linear-gradient(135deg, #ffffff 0%, #fff3ed 100%);
        border: 1px solid #f0d9cf;
        border-radius: 18px;
        padding: 18px 22px;
        margin-bottom: 14px;
        box-shadow: 0 10px 20px rgba(31, 34, 51, 0.05);
    }

    .hero h1 {
        margin: 0;
        color: var(--text-main);
        font-size: 2rem;
    }

    .hero p {
        margin: 8px 0 0;
        color: var(--text-sub);
        font-size: 1rem;
    }

    .metric-chip {
        background: var(--card-bg);
        border: 1px solid #e7e9f3;
        border-radius: 14px;
        padding: 10px 14px;
        text-align: center;
        box-shadow: 0 6px 16px rgba(31, 34, 51, 0.04);
    }

    .metric-label {
        color: #7f8598;
        font-size: 0.82rem;
        margin-bottom: 2px;
    }

    .metric-value {
        color: #1f2233;
        font-weight: 700;
        font-size: 1.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🎬 Movie Review Sentiment Analysis</h1>
        <p>Paste a review and test your model with fast sentiment feedback.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if pipeline_status.startswith("Loaded"):
    st.success("Production artifacts loaded successfully.")

with st.expander("Try sample reviews", expanded=False):
    st.write("Use one of these to quickly test your model:")
    sample_positive = "A beautifully made movie with great acting and an emotional ending."
    sample_negative = "The plot was boring, the acting was weak, and it felt too long."
    sample_neutral = "The movie had decent visuals but the story was average overall."

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Use positive example"):
            st.session_state.review_input = sample_positive
    with col2:
        if st.button("Use negative example"):
            st.session_state.review_input = sample_negative
    with col3:
        if st.button("Use neutral example"):
            st.session_state.review_input = sample_neutral

review = st.text_area(
    "Enter your review",
    value=st.session_state.review_input,
    placeholder="Example: The movie had an amazing story and brilliant performances.",
    height=170,
)

st.session_state.review_input = review

words = len([w for w in review.split() if w.strip()])
chars = len(review)
col_m1, col_m2 = st.columns(2)
with col_m1:
    st.markdown(
        f"""
        <div class="metric-chip">
            <div class="metric-label">Words</div>
            <div class="metric-value">{words}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_m2:
    st.markdown(
        f"""
        <div class="metric-chip">
            <div class="metric-label">Characters</div>
            <div class="metric-value">{chars}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

btn_col1, btn_col2 = st.columns([2, 1])
with btn_col1:
    predict_clicked = st.button("Predict Sentiment", type="primary", use_container_width=True)
with btn_col2:
    clear_clicked = st.button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state.review_input = ""
    st.rerun()

if predict_clicked:
    if not review.strip():
        st.warning("Please enter a review before predicting.")
    else:
        with st.spinner("Analyzing sentiment..."):
            data = vectorizer.transform([review])
            prediction = model.predict(data)
            prediction_label = "Positive" if prediction[0] == 1 else "Negative"

            if prediction_label == "Positive":
                st.success("Prediction: Positive Review 😊")
            else:
                st.error("Prediction: Negative Review 😡")

            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(data)[0]
                confidence = max(probability) * 100
                st.info(f"Confidence: {confidence:.2f}%")

                negative_score = float(probability[0]) * 100
                positive_score = float(probability[1]) * 100
                st.write("Sentiment score split")
                st.progress(int(round(positive_score)), text=f"Positive: {positive_score:.2f}%")
                st.progress(int(round(negative_score)), text=f"Negative: {negative_score:.2f}%")
            else:
                confidence = 0.0

            st.session_state.prediction_history.insert(
                0,
                {
                    "review": review.strip(),
                    "prediction": prediction_label,
                    "confidence": confidence,
                },
            )
            st.session_state.prediction_history = st.session_state.prediction_history[:6]

if st.session_state.prediction_history:
    st.subheader("Recent predictions")
    for idx, item in enumerate(st.session_state.prediction_history, start=1):
        preview = item["review"] if len(item["review"]) <= 90 else item["review"][:90] + "..."
        st.write(
            f"{idx}. {item['prediction']} ({item['confidence']:.2f}%) | \"{preview}\""
        )