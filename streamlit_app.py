import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from wordcloud import WordCloud

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hotel_review_model.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
DATA_PATH = BASE_DIR / "hotel_reviews_1000.csv"
MAX_LEN = 100
IMPACT_LABELS = ["Low Business Impact", "Medium Business Impact", "High Business Impact"]
IMPACT_COLORS = {"Low": "#dc3545", "Medium": "#e0a800", "High": "#198754"}

st.set_page_config(
    page_title="Hotel Review Analysis",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main {background: #f7f9fc;}
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    .hero {padding: 1.6rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#1d5675); color: white; margin-bottom: 1.2rem;}
    .hero h1 {color: white; margin: 0; font-size: 2rem;}
    .hero p {color: #e6f1f7; margin: .4rem 0 0;}
    div[data-testid="stMetric"] {background: white; border: 1px solid #e7edf3; padding: 1rem; border-radius: 12px;}
    .result {padding: 1.2rem; border-radius: 14px; background: white; border: 1px solid #e5eaf0;}
</style>
<div class="hero">
  <h1>🏨 Hotel Review Analysis</h1>
  <p>Deep-learning based business impact prediction and review analytics</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained deep-learning model...")
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {TOKENIZER_PATH.name}")
    trained_model = load_model(MODEL_PATH, compile=False)
    with TOKENIZER_PATH.open("rb") as file:
        trained_tokenizer = pickle.load(file)
    return trained_model, trained_tokenizer


@st.cache_data
def load_reviews():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATA_PATH.name}")
    data = pd.read_csv(DATA_PATH)
    required = {"Review", "Rating", "Sentiment", "BusinessImpact"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(sorted(missing)))
    return data.dropna(subset=["Review", "BusinessImpact"]).copy()


def predict_impact(review, trained_model, trained_tokenizer):
    sequences = trained_tokenizer.texts_to_sequences([review])
    padded = pad_sequences(sequences, maxlen=MAX_LEN)
    probabilities = trained_model.predict(padded, verbose=0)[0]
    index = int(probabilities.argmax())
    return IMPACT_LABELS[index], probabilities


try:
    model, tokenizer = load_artifacts()
    reviews = load_reviews()
except Exception as exc:
    st.error("The application could not load its model or dataset.")
    st.exception(exc)
    st.stop()

with st.sidebar:
    st.header("Project overview")
    st.write("This app uses the saved LSTM model and tokenizer from the original project.")
    st.success("Model and tokenizer loaded")
    st.metric("Dataset reviews", f"{len(reviews):,}")
    st.caption("Predictions are model estimates, not verified business decisions.")

tab_predict, tab_analytics, tab_data = st.tabs(
    ["🔎 Review Prediction", "📊 Analytics", "📁 Dataset"]
)

with tab_predict:
    st.subheader("Predict business impact")
    st.write("Enter a hotel review to estimate its likely impact on the business.")
    sample_reviews = [
        "The rooms were clean and the staff were friendly. I enjoyed my stay.",
        "The bathroom was dirty, staff were rude and the service was very slow.",
        "The stay was average. The room was okay and nothing stood out.",
    ]
    example = st.selectbox("Try an example", ["Choose an example..."] + sample_reviews)
    review_text = st.text_area(
        "Hotel review",
        value="" if example == "Choose an example..." else example,
        height=150,
        placeholder="Type or paste a hotel review here...",
    )
    if st.button("Analyze review", type="primary", use_container_width=True):
        if not review_text.strip():
            st.warning("Please enter a review before analyzing.")
        else:
            with st.spinner("Analyzing review..."):
                label, probabilities = predict_impact(review_text.strip(), model, tokenizer)
            st.markdown('<div class="result">', unsafe_allow_html=True)
            st.markdown("### Predicted business impact")
            st.subheader(label)
            confidence = float(probabilities.max()) * 100
            st.metric("Model confidence", f"{confidence:.1f}%")
            st.caption("Confidence is the model's highest class probability; it is not a guarantee of correctness.")
            st.markdown("**Class probability breakdown**")
            for name, probability in zip(IMPACT_LABELS, probabilities):
                st.progress(float(probability), text=f"{name}: {probability * 100:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)

with tab_analytics:
    st.subheader("Review analytics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total reviews", f"{len(reviews):,}")
    c2.metric("Average rating", f"{reviews['Rating'].mean():.2f}/5")
    c3.metric("Positive reviews", f"{(reviews['Sentiment'] == 'Positive').sum():,}")
    c4.metric("Negative reviews", f"{(reviews['Sentiment'] == 'Negative').sum():,}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Sentiment distribution")
        sentiment_counts = reviews["Sentiment"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct="%1.1f%%", startangle=90)
        ax.axis("equal")
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
    with right:
        st.markdown("#### Business impact distribution")
        impact_counts = reviews["BusinessImpact"].value_counts().reindex(["Low", "Medium", "High"]).dropna()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(impact_counts.index, impact_counts.values)
        ax.set_ylabel("Number of reviews")
        ax.set_xlabel("Business impact")
        ax.bar_label(bars)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    st.markdown("#### Word cloud")
    all_text = " ".join(reviews["Review"].astype(str).tolist())
    if all_text.strip():
        cloud = WordCloud(width=1100, height=420, background_color="white", collocations=False).generate(all_text)
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.imshow(cloud, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

with tab_data:
    st.subheader("Dataset preview")
    st.write("The app uses the included 1,000-row sample dataset.")
    st.dataframe(reviews, use_container_width=True, hide_index=True)
    st.download_button(
        "Download dataset CSV",
        data=reviews.to_csv(index=False).encode("utf-8"),
        file_name="hotel_reviews_1000.csv",
        mime="text/csv",
    )
