from __future__ import annotations

import base64
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.preprocessing import preprocess_text, preprocessing_steps


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "best_model.pkl"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
CLEANED_DATASET_PATH = ROOT_DIR / "dataset" / "cleaned_reviews.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"
ASSETS_DIR = ROOT_DIR / "assets"

APP_ICON_PATH = ASSETS_DIR / "app.ico"
P5R_BG_PATH = ASSETS_DIR / "p5r_bg_red_joker.png"
P5R_LOGO_PATH = ASSETS_DIR / "p5r_logo_take_your_heart.png"


def encode_asset(path: Path) -> str | None:
    """Encode local image asset to base64 so Streamlit can render it without extra web requests."""
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


page_icon = str(APP_ICON_PATH) if APP_ICON_PATH.exists() else "🎭"

st.set_page_config(
    page_title="Persona 5 Royal Sentiment Analyzer",
    page_icon=page_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)

bg_b64 = encode_asset(P5R_BG_PATH)
logo_b64 = encode_asset(P5R_LOGO_PATH)

background_css = (
    f"""
    background-image:
        linear-gradient(90deg, rgba(0,0,0,.18), rgba(0,0,0,.62)),
        url("data:image/png;base64,{bg_b64}");
    background-size: cover;
    background-position: center center;
    background-attachment: fixed;
    """
    if bg_b64
    else """
    background:
        radial-gradient(circle at top left, rgba(245, 0, 20, .38), transparent 32%),
        linear-gradient(135deg, #080808 0%, #210005 58%, #e60012 100%);
    """
)

logo_html = (
    f'<img class="p5-logo" src="data:image/png;base64,{logo_b64}" alt="Take Your Heart Logo">'
    if logo_b64
    else '<div class="p5-fallback-logo">TAKE YOUR HEART</div>'
)

sidebar_logo_html = (
    f'<img class="p5-sidebar-logo" src="data:image/png;base64,{logo_b64}" alt="Take Your Heart Logo">'
    if logo_b64
    else '<div class="p5-sidebar-fallback">TAKE YOUR HEART</div>'
)

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;600;700;800;900&display=swap');

:root {{
    --p5-red: #f20d19;
    --p5-red-2: #b40010;
    --p5-black: #050505;
    --p5-white: #ffffff;
    --p5-gray: #151515;
    --p5-cyan: #28d8ff;
    --p5-yellow: #ffe600;
}}

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    {background_css}
    color: var(--p5-white);
}}

.block-container {{
    padding-top: 1.15rem;
    padding-bottom: 2rem;
    max-width: 1420px;
}}

[data-testid="stHeader"] {{
    background: transparent;
}}

[data-testid="stSidebar"] {{
    background:
        linear-gradient(180deg, rgba(0,0,0,.98), rgba(28,0,5,.98)),
        repeating-linear-gradient(-45deg, rgba(255,255,255,.055), rgba(255,255,255,.055) 8px, transparent 8px, transparent 17px);
    border-right: 5px solid var(--p5-red);
}}

[data-testid="stSidebar"] * {{
    color: white !important;
}}

.p5-sidebar-wrap {{
    position: relative;
    background: linear-gradient(135deg, rgba(242,13,25,.96), rgba(0,0,0,.92) 72%);
    border: 3px solid white;
    box-shadow: 7px 7px 0 white, 13px 13px 0 var(--p5-red);
    padding: 1rem;
    margin: .25rem 0 1.35rem 0;
    overflow: hidden;
}}

.p5-sidebar-wrap:before {{
    content: "";
    position: absolute;
    width: 160px;
    height: 52px;
    right: -70px;
    top: 10px;
    background: rgba(255,255,255,.20);
    transform: rotate(-18deg);
}}

.p5-sidebar-logo {{
    width: 100%;
    max-width: 230px;
    display: block;
    margin: .15rem auto .65rem auto;
    filter: drop-shadow(0 7px 8px rgba(0,0,0,.6));
}}

.p5-sidebar-fallback {{
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.1rem;
    line-height: .9;
    text-shadow: 3px 3px 0 black;
}}

.p5-sidebar-title {{
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.15rem;
    line-height: .9;
    letter-spacing: .03rem;
    text-shadow: 3px 3px 0 black;
}}

.p5-tag {{
    display: inline-block;
    background: black;
    color: white;
    border: 2px solid white;
    box-shadow: 4px 4px 0 white;
    padding: .22rem .66rem;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: .08rem;
    transform: rotate(-2deg);
}}

.p5-red-tag {{
    display: inline-block;
    background: var(--p5-red);
    color: white;
    border: 2px solid white;
    box-shadow: 4px 4px 0 black;
    padding: .22rem .66rem;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: .08rem;
    transform: rotate(1.5deg);
}}

.p5-hero {{
    position: relative;
    border: 5px solid white;
    background:
        linear-gradient(112deg, rgba(242,13,25,.96) 0%, rgba(242,13,25,.96) 48%, rgba(0,0,0,.97) 49%, rgba(0,0,0,.97) 100%);
    box-shadow: 11px 11px 0 white, 20px 20px 0 var(--p5-red);
    padding: 1.35rem 1.55rem 1.45rem 1.55rem;
    margin: .15rem 0 1.65rem 0;
    overflow: hidden;
}}

.p5-hero:before {{
    content: "";
    position: absolute;
    inset: 0;
    background:
        radial-gradient(circle at 15% 20%, rgba(255,255,255,.18), transparent 15%),
        radial-gradient(circle at 80% 18%, rgba(255,255,255,.16), transparent 11%),
        repeating-linear-gradient(-60deg, rgba(255,255,255,.04), rgba(255,255,255,.04) 10px, transparent 10px, transparent 20px);
    pointer-events: none;
}}

.p5-hero:after {{
    content: "";
    position: absolute;
    right: -42px;
    bottom: -20px;
    width: 270px;
    height: 64px;
    background: white;
    transform: rotate(-14deg);
    opacity: .98;
}}

.p5-hero-grid {{
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: 1.18fr .72fr;
    gap: 1.2rem;
    align-items: center;
}}

.p5-title {{
    font-family: 'Bebas Neue', sans-serif;
    font-size: 4.45rem;
    line-height: .88;
    letter-spacing: .025rem;
    margin: .72rem 0 .62rem 0;
    text-transform: uppercase;
    text-shadow: 5px 5px 0 black;
}}

.p5-title span {{
    display: inline-block;
    color: black;
    background: white;
    padding: .04rem .52rem .02rem .52rem;
    transform: skew(-11deg) rotate(-1deg);
    text-shadow: none;
    box-shadow: 7px 7px 0 black;
}}

.p5-subtitle {{
    font-size: 1.05rem;
    max-width: 875px;
    color: rgba(255,255,255,.96);
    line-height: 1.55;
}}

.p5-logo {{
    width: 100%;
    max-width: 390px;
    display: block;
    margin-left: auto;
    filter: drop-shadow(0 12px 11px rgba(0,0,0,.56));
}}

.p5-fallback-logo {{
    font-family: 'Bebas Neue', sans-serif;
    font-size: 3.3rem;
    line-height: .92;
    text-align: center;
    text-shadow: 5px 5px 0 black;
}}

.p5-chip-row {{
    display: flex;
    flex-wrap: wrap;
    gap: .55rem;
    margin-top: .9rem;
}}

.p5-chip {{
    background: white;
    color: black;
    border: 2px solid black;
    box-shadow: 4px 4px 0 black;
    padding: .34rem .68rem;
    font-weight: 900;
    text-transform: uppercase;
    transform: skew(-11deg);
}}

.p5-chip span {{
    display: inline-block;
    transform: skew(11deg);
}}

.p5-card {{
    position: relative;
    background: linear-gradient(180deg, rgba(0,0,0,.90), rgba(18,18,18,.91));
    border: 3px solid white;
    box-shadow: 8px 8px 0 var(--p5-red);
    padding: 1.15rem;
    margin-bottom: 1rem;
    overflow: hidden;
}}

.p5-card:after {{
    content: "";
    position: absolute;
    width: 140px;
    height: 46px;
    right: -58px;
    top: 18px;
    background: rgba(255,255,255,.18);
    transform: rotate(-17deg);
}}

.p5-card-white {{
    background: rgba(255,255,255,.93);
    color: black;
    border: 3px solid black;
    box-shadow: 8px 8px 0 var(--p5-red);
    padding: 1rem;
}}

.p5-section-label {{
    display: inline-block;
    background: black;
    color: white;
    border: 2px solid white;
    box-shadow: 5px 5px 0 var(--p5-red);
    padding: .24rem .74rem;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: .1rem;
    transform: rotate(-2deg);
    margin-bottom: .8rem;
}}

.p5-menu-note {{
    background: rgba(0,0,0,.80);
    border-left: 8px solid var(--p5-red);
    border-top: 2px solid white;
    border-bottom: 2px solid white;
    padding: .85rem 1rem;
    margin-bottom: 1rem;
}}

.p5-result-positive {{
    border: 4px solid white;
    background: linear-gradient(135deg, #07100b, #006738);
    padding: 1.3rem;
    box-shadow: 8px 8px 0 var(--p5-red);
}}

.p5-result-negative {{
    border: 4px solid white;
    background: linear-gradient(135deg, #111, #850012);
    padding: 1.3rem;
    box-shadow: 8px 8px 0 white;
}}

.p5-result-caption {{
    text-transform: uppercase;
    letter-spacing: .14rem;
    font-weight: 900;
    opacity: .9;
}}

.p5-big-label {{
    font-family: 'Bebas Neue', sans-serif;
    font-size: 3.35rem;
    line-height: .95;
    letter-spacing: .025rem;
    text-transform: uppercase;
    text-shadow: 4px 4px 0 black;
}}

.p5-about {{
    border-left: 8px solid var(--p5-red);
    padding-left: 1rem;
}}

div.stButton > button {{
    width: 100%;
    border: 3px solid white;
    border-radius: 0;
    background: linear-gradient(180deg, #ff1b2b, #bd0011);
    color: white;
    box-shadow: 6px 6px 0 white;
    font-weight: 900;
    letter-spacing: .08rem;
    text-transform: uppercase;
    transition: .13s ease-in-out;
}}

div.stButton > button:hover {{
    background: white;
    color: var(--p5-red);
    border-color: var(--p5-red);
    box-shadow: 6px 6px 0 var(--p5-red);
    transform: translate(-1px, -1px);
}}

textarea, input {{
    background-color: rgba(0,0,0,.87) !important;
    color: white !important;
    border: 2px solid rgba(255,255,255,.66) !important;
    border-radius: 0 !important;
}}

[data-baseweb="tab-list"] {{
    gap: .35rem;
}}

button[data-baseweb="tab"] {{
    background: rgba(0,0,0,.90) !important;
    border: 2px solid white !important;
    color: white !important;
    font-weight: 900 !important;
    border-radius: 0 !important;
    text-transform: uppercase;
    transform: skew(-10deg);
}}

button[data-baseweb="tab"] div {{
    transform: skew(10deg);
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    background: var(--p5-red) !important;
    box-shadow: 5px 5px 0 white;
}}

[data-testid="stMetric"] {{
    background: linear-gradient(135deg, rgba(0,0,0,.82), rgba(242,13,25,.26));
    border: 2px solid rgba(255,255,255,.92);
    box-shadow: 5px 5px 0 rgba(255,255,255,.95);
    padding: .95rem;
}}

.stAlert {{
    border-radius: 0 !important;
    border-width: 2px !important;
}}

[data-testid="stDataFrame"] {{
    border: 2px solid rgba(255,255,255,.65);
}}

hr {{
    border-color: rgba(255,255,255,.34);
}}

@media (max-width: 980px) {{
    .p5-hero-grid {{
        grid-template-columns: 1fr;
    }}

    .p5-title {{
        font-size: 3.2rem;
    }}

    .p5-logo {{
        margin: 0 auto;
        max-width: 290px;
    }}
}}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_cleaned_dataset():
    if not CLEANED_DATASET_PATH.exists():
        return None
    return pd.read_csv(CLEANED_DATASET_PATH)


def predict_sentiment(model, review_text: str):
    clean_review = preprocess_text(review_text)
    prediction = model.predict([clean_review])[0]

    confidence = None
    probabilities = None
    classes = list(getattr(model, "classes_", []))

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([clean_review])[0]
        probabilities = dict(zip(classes, proba))
        confidence = float(max(proba))

    return prediction, confidence, probabilities, clean_review


metadata = load_metadata()
model = load_model()
df_clean = load_cleaned_dataset()

st.markdown(
    f"""
    <div class="p5-hero">
        <div class="p5-hero-grid">
            <div>
                <div class="p5-tag">NLP UAS PROJECT</div>
                <div class="p5-title">Persona 5 Royal<br><span>Sentiment Analyzer</span></div>
                <div class="p5-subtitle">
                    Aplikasi analisis sentimen review game Persona 5 Royal berbasis TF-IDF dan Machine Learning.
                    UI ini memakai nuansa Phantom Thieves: merah, hitam, putih, panel tajam, dan background custom dari asset yang Anda berikan.
                </div>
                <div class="p5-chip-row">
                    <div class="p5-chip"><span>Steam Review</span></div>
                    <div class="p5-chip"><span>Positive vs Negative</span></div>
                    <div class="p5-chip"><span>Naive Bayes</span></div>
                    <div class="p5-chip"><span>No Retraining Needed</span></div>
                </div>
            </div>
            <div>
                {logo_html}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        f"""
        <div class="p5-sidebar-wrap">
            {sidebar_logo_html}
            <div class="p5-tag">Thieves Guild</div>
            <div class="p5-sidebar-title">Mission Brief</div>
            <div>Analyze the heart of every review.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("**Topik:** Sentiment Analysis")
    st.write("**Dataset:** Steam Review Persona 5 Royal")
    st.write("**UI:** Streamlit")
    st.write("**Model:** TF-IDF + Machine Learning")

    if metadata:
        st.divider()
        st.markdown("### Model Intel")
        st.success(metadata.get("best_model", "-"))
        st.write("**Jumlah data:**", metadata.get("dataset_total", "-"))
        st.write("**Distribusi kelas:**")
        st.json(metadata.get("class_distribution", {}))
    else:
        st.warning("Model belum ditemukan. Jalankan training jika model belum pernah dibuat.")


tab_predict, tab_dashboard, tab_evaluation, tab_about = st.tabs([
    "Prediksi Review",
    "Dashboard Dataset",
    "Evaluasi Model",
    "Tentang Proyek",
])

with tab_predict:
    st.markdown('<div class="p5-section-label">Steal The Sentiment</div>', unsafe_allow_html=True)

    if model is None:
        st.error("File model belum ada. Pastikan `models/best_model.pkl` masih ada di folder project.")
    else:
        col_input, col_result = st.columns([1.12, 0.88])

        with col_input:
            st.markdown('<div class="p5-card">', unsafe_allow_html=True)
            st.subheader("Masukkan Review Game")
            st.markdown(
                """
                <div class="p5-menu-note">
                    Tulis review sendiri, pilih contoh cepat, lalu klik tombol prediksi. 
                    Sistem akan menampilkan sentimen, confidence score, probabilitas, dan tahapan preprocessing.
                </div>
                """,
                unsafe_allow_html=True,
            )

            sample_positive = (
                "Persona 5 Royal is stylish, emotional, and incredibly addictive. "
                "The story, music, and characters made the whole journey unforgettable."
            )
            sample_negative = (
                "The game feels too long and repetitive. Some parts are slow, "
                "the pacing gets tiring, and the extra content does not fix the main issues."
            )

            sample_choice = st.radio(
                "Contoh cepat",
                ["Tulis sendiri", "Contoh positive", "Contoh negative"],
                horizontal=True,
            )

            default_text = ""
            if sample_choice == "Contoh positive":
                default_text = sample_positive
            elif sample_choice == "Contoh negative":
                default_text = sample_negative

            review_input = st.text_area(
                "Review",
                value=default_text,
                height=245,
                placeholder="Contoh: This game has amazing music and characters, but the pacing is sometimes too slow...",
            )

            predict_button = st.button("Take The Sentiment")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_result:
            st.markdown('<div class="p5-card">', unsafe_allow_html=True)
            st.subheader("Battle Result")
            st.caption("Hasil prediksi dari model terbaik yang sudah dilatih sebelumnya.")

            if predict_button:
                if not review_input.strip():
                    st.warning("Masukkan teks review terlebih dahulu.")
                else:
                    label, confidence, probabilities, clean_review = predict_sentiment(model, review_input)
                    result_class = "p5-result-positive" if label == "positive" else "p5-result-negative"
                    result_title = "POSITIVE" if label == "positive" else "NEGATIVE"
                    result_caption = "Phantom Approval" if label == "positive" else "Shadow Rejection"

                    st.markdown(
                        f"""
                        <div class="{result_class}">
                            <div class="p5-result-caption">{result_caption}</div>
                            <div class="p5-big-label">{result_title}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if confidence is not None:
                        st.metric("Confidence Score", f"{confidence * 100:.2f}%")

                    if probabilities:
                        proba_df = pd.DataFrame(
                            {
                                "label": list(probabilities.keys()),
                                "probability (%)": [round(v * 100, 2) for v in probabilities.values()],
                            }
                        )
                        st.dataframe(proba_df, use_container_width=True, hide_index=True)

                    with st.expander("Lihat hasil preprocessing"):
                        steps = preprocessing_steps(review_input)
                        st.write("**Case Folding:**")
                        st.code(steps["case_folding"])
                        st.write("**Cleaning Text:**")
                        st.code(steps["cleaning_text"])
                        st.write("**Tokenization:**")
                        st.write(steps["tokenization"])
                        st.write("**Stopword Removal:**")
                        st.write(steps["stopword_removal"])
                        st.write("**Stemming:**")
                        st.write(steps["stemming"])
                        st.write("**Final Clean Text:**")
                        st.code(clean_review)
            else:
                st.info("Klik tombol prediksi untuk melihat hasil sentimen.")

            st.markdown("</div>", unsafe_allow_html=True)

with tab_dashboard:
    st.markdown('<div class="p5-section-label">Phan-Site Dataset View</div>', unsafe_allow_html=True)
    st.subheader("Ringkasan Dataset dan EDA")

    if df_clean is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Jumlah Review", f"{len(df_clean):,}")
        col2.metric("Jumlah Atribut", len(df_clean.columns))
        col3.metric("Positive", int((df_clean["sentiment_label"] == "positive").sum()))
        col4.metric("Negative", int((df_clean["sentiment_label"] == "negative").sum()))

        st.markdown('<div class="p5-menu-note">Preview dataset hasil preprocessing yang sudah dibuat saat training sebelumnya.</div>', unsafe_allow_html=True)
        st.dataframe(df_clean.head(20), use_container_width=True)
    else:
        st.warning("Dataset hasil preprocessing belum ditemukan. Jalankan training jika file `dataset/cleaned_reviews.csv` belum ada.")

    col_a, col_b = st.columns(2)
    with col_a:
        img = OUTPUT_DIR / "class_distribution.png"
        if img.exists():
            st.image(str(img), caption="Distribusi kelas")
        img = OUTPUT_DIR / "document_length_histogram.png"
        if img.exists():
            st.image(str(img), caption="Histogram panjang dokumen")

    with col_b:
        img = OUTPUT_DIR / "top20_words.png"
        if img.exists():
            st.image(str(img), caption="Top 20 kata paling sering muncul")
        img = OUTPUT_DIR / "wordcloud.png"
        if img.exists():
            st.image(str(img), caption="Word Cloud")

with tab_evaluation:
    st.markdown('<div class="p5-section-label">Mementos Evaluation</div>', unsafe_allow_html=True)
    st.subheader("Evaluasi Model")

    comparison_path = OUTPUT_DIR / "model_comparison.csv"
    if comparison_path.exists():
        comparison_df = pd.read_csv(comparison_path)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        best = comparison_df.iloc[0]
        st.success(
            f"Model terbaik adalah {best['model']} dengan F1-score weighted {best['f1_weighted']:.4f}."
        )
    else:
        st.warning("File evaluasi model belum ditemukan.")

    cm_path = OUTPUT_DIR / "confusion_matrix_best.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion Matrix model terbaik")

    st.markdown("### Classification Report")
    report_files = sorted(OUTPUT_DIR.glob("classification_report_*.txt"))
    if report_files:
        selected_report = st.selectbox(
            "Pilih report",
            report_files,
            format_func=lambda p: p.stem.replace("classification_report_", "").replace("_", " ").title(),
        )
        st.code(selected_report.read_text(encoding="utf-8"))
    else:
        st.info("Classification report belum tersedia.")

with tab_about:
    st.markdown('<div class="p5-section-label">Confidant Notes</div>', unsafe_allow_html=True)
    st.subheader("Tentang Proyek")
    st.markdown(
        """
        <div class="p5-card p5-about">
            Proyek ini menggunakan pendekatan klasifikasi teks untuk mendeteksi sentimen review game.
            Dataset yang digunakan berasal dari review Steam Persona 5 Royal, kemudian diproses melalui tahapan
            pembersihan teks, tokenization, stopword removal, stemming, representasi TF-IDF, training beberapa model,
            dan evaluasi menggunakan accuracy, precision, recall, F1-score, serta confusion matrix.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        **Tahapan utama:**
        1. Load dataset review Persona 5 Royal.
        2. Exploratory Data Analysis untuk distribusi kelas, panjang dokumen, word cloud, dan kata dominan.
        3. Preprocessing teks: case folding, cleaning, tokenization, stopword removal, stemming, dan TF-IDF.
        4. Training beberapa model machine learning.
        5. Evaluasi menggunakan accuracy, precision, recall, F1-score, dan confusion matrix.
        6. Implementasi model terbaik ke aplikasi Streamlit.

        **Catatan:** Patch ini hanya mengubah `app.py` dan folder `assets`, sehingga model tidak perlu dilatih ulang.
        """
    )
