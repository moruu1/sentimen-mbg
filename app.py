import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import preprocess, preprocess_steps

st.set_page_config(
    page_title="Analisis Sentimen MBG",
    page_icon="🍱",
    layout="centered",
)

LABEL_STYLE = {
    "Positif": {"emoji": "😊", "color": "#16a34a", "desc": "Opini cenderung mendukung / memuji program."},
    "Netral": {"emoji": "😐", "color": "#d97706", "desc": "Opini cenderung informatif / tidak condong ke satu sisi."},
    "Negatif": {"emoji": "😠", "color": "#dc2626", "desc": "Opini cenderung mengkritik / menolak program."},
}

CONTOH = [
    "Dukung program makan bergizi gratis, semoga lancar",
    "MBG bikin anak keracunan, bubarkan aja",
    "pakai ompreng mbg gan",
    "Menu MBG hari ini nasi, ayam, sayur",
]

st.markdown(
    """
    <style>
      .stApp {background: linear-gradient(160deg, #eef2ff 0%, #fdf2f8 55%, #fff7ed 100%);}
      header[data-testid="stHeader"] {background: transparent;}
      .block-container {padding-top: 2.2rem; max-width: 760px;}
      .hero {
        background: linear-gradient(120deg, #6366f1 0%, #ec4899 60%, #f59e0b 100%);
        border-radius: 20px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(99,102,241,.25);
      }
      .hero h1 {font-size: 2rem; margin: 0 0 .3rem 0; color: #fff !important; padding: 0;}
      .hero p  {color: rgba(255,255,255,.92); margin: 0;}
      .stTabs [aria-selected="true"] {color: #6366f1 !important;}
      .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6366f1, #ec4899); border: 0; color: #fff;
      }
      .stButton > button:not([kind="primary"]) {background: #fff; border: 1px solid #c7d2fe;}
      .stButton > button:not([kind="primary"]):hover {border-color: #6366f1; color: #6366f1;}
      .result-card {
        border-radius: 16px; padding: 1.2rem 1.4rem; margin: .6rem 0 1rem 0;
        border: 1px solid rgba(128,128,128,.25);
        border-left: 8px solid var(--c);
        background: #ffffffcc;
      }
      .result-card .lbl  {font-size: 1.9rem; font-weight: 700; color: var(--c);}
      .result-card .desc {opacity: .8; margin-top: .15rem;}
      .bar-row {display:flex; align-items:center; gap:.6rem; margin:.25rem 0; font-size:.92rem;}
      .bar-row .n {width: 70px;}
      .bar-bg {flex:1; height:10px; background: rgba(128,128,128,.2); border-radius: 99px; overflow:hidden;}
      .bar-fg {height:100%; border-radius: 99px;}
      .bar-row .v {width: 48px; text-align:right; opacity:.8;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model…")
def load_model():
    model = joblib.load("best_svm_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


@st.cache_data(show_spinner=False, max_entries=5000)
def cached_preprocess(text: str) -> str:
    return preprocess(text)


model, vectorizer = load_model()


def predict_one(text: str):
    steps = preprocess_steps(text)
    X = vectorizer.transform([steps["Stemming"]])
    label = model.predict(X)[0]
    scores = model.decision_function(X)[0]
    # softmax hanya untuk visualisasi skor relatif antar kelas
    e = np.exp(scores - scores.max())
    rel = dict(zip(model.classes_, e / e.sum()))
    return label, rel, steps, X.nnz


def render_bars(rel: dict):
    html = ""
    for lbl in ["Positif", "Netral", "Negatif"]:
        v = rel.get(lbl, 0)
        c = LABEL_STYLE[lbl]["color"]
        html += (
            f'<div class="bar-row"><span class="n">{lbl}</span>'
            f'<div class="bar-bg"><div class="bar-fg" style="width:{v*100:.0f}%;background:{c}"></div></div>'
            f'<span class="v">{v*100:.0f}%</span></div>'
        )
    st.markdown(html, unsafe_allow_html=True)


st.markdown(
    '<div class="hero"><h1>🍱 Analisis Sentimen Program MBG</h1>'
    "<p>Klasifikasi opini publik tentang Program Makan Bergizi Gratis "
    "menggunakan TF-IDF + Support Vector Machine.</p></div>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["✍️ Analisis Teks", "📄 Upload CSV", "ℹ️ Tentang Model"])

# ------------------------------------------------------------------ TAB 1
with tab1:
    if "teks" not in st.session_state:
        st.session_state.teks = ""

    st.caption("Coba contoh cepat:")
    cols = st.columns(2)
    for i, c in enumerate(CONTOH):
        if cols[i % 2].button(c, key=f"ex{i}", use_container_width=True):
            st.session_state.teks = c

    teks = st.text_area(
        "Masukkan teks / tweet",
        key="teks",
        height=120,
        placeholder="Contoh: program MBG sangat membantu anak sekolah…",
    )

    if st.button("🔍 Cek Sentimen", type="primary", use_container_width=True):
        if not teks.strip():
            st.warning("⚠️ Silakan masukkan teks terlebih dahulu!")
        else:
            label, rel, steps, nnz = predict_one(teks)
            s = LABEL_STYLE.get(label, LABEL_STYLE["Netral"])
            st.markdown(
                f'<div class="result-card" style="--c:{s["color"]}">'
                f'<div class="lbl">{s["emoji"]} {label}</div>'
                f'<div class="desc">{s["desc"]}</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown("**Skor relatif tiap kelas**")
            render_bars(rel)
            st.caption(
                "Skor dihitung dari decision function SVM (bukan probabilitas murni); "
                "dipakai untuk melihat seberapa dekat teks ke tiap kelas."
            )
            if nnz == 0:
                st.info(
                    "Tidak ada kata dari teks ini yang dikenal model (di luar kosakata training), "
                    "jadi hasil prediksi kurang bisa diandalkan."
                )
            with st.expander("Lihat tahapan preprocessing"):
                for k, v in steps.items():
                    st.markdown(f"**{k}**")
                    st.code(v or "(kosong)", language=None)

# ------------------------------------------------------------------ TAB 2
with tab2:
    st.write(
        "Upload file CSV berisi kolom teks untuk dianalisis sekaligus "
        "(maksimal 500 baris agar tetap cepat)."
    )
    up = st.file_uploader("File CSV", type="csv")
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")
            df = None
        if df is not None:
            if df.empty:
                st.warning("File CSV kosong.")
            else:
                default = "full_text" if "full_text" in df.columns else df.columns[0]
                col = st.selectbox("Kolom teks", df.columns, index=list(df.columns).index(default))
                if st.button("Proses", type="primary"):
                    df = df.dropna(subset=[col]).head(500).copy()
                    prog = st.progress(0.0, text="Memproses…")
                    cleaned = []
                    n = len(df)
                    for i, t in enumerate(df[col].astype(str)):
                        cleaned.append(cached_preprocess(t))
                        if i % 10 == 0 or i == n - 1:
                            prog.progress((i + 1) / n, text=f"Memproses {i + 1}/{n}")
                    prog.empty()
                    df["sentimen_prediksi"] = model.predict(vectorizer.transform(cleaned))
                    st.session_state["batch"] = df

        if "batch" in st.session_state:
            res = st.session_state["batch"]
            counts = (
                res["sentimen_prediksi"].value_counts().reindex(["Positif", "Netral", "Negatif"]).fillna(0).astype(int)
            )
            st.subheader("Distribusi sentimen")
            st.bar_chart(counts, color="#6366f1")
            st.dataframe(res, use_container_width=True, hide_index=True)
            buf = io.StringIO()
            res.to_csv(buf, index=False)
            st.download_button("⬇️ Unduh hasil (CSV)", buf.getvalue(), "hasil_sentimen.csv", "text/csv")

# ------------------------------------------------------------------ TAB 3
with tab3:
    st.markdown(
        """
**Topik:** opini publik di Twitter/X tentang Program Makan Bergizi Gratis (MBG).

**Alur pipeline**
1. **Cleaning** – hapus mention, link, RT, angka & simbol, case folding
2. **Normalisasi** – kamus kata tidak baku → baku (mis. *gk → tidak*)
3. **Stopword removal** – Sastrawi (kata negasi *tidak, bukan, jangan* dipertahankan)
4. **Stemming** – Sastrawi
5. **Pelabelan** – lexicon-based dengan kamus InSet (Positif / Netral / Negatif)
6. **Ekstraksi fitur** – TF-IDF
7. **Klasifikasi** – Support Vector Machine (SVM) dengan hyperparameter tuning

**Parameter model terbaik:** kernel RBF, C = 10, gamma = 0.1
        """
    )
    st.info(
        "Label training dibuat otomatis dengan kamus (lexicon), bukan anotasi manusia, "
        "sehingga model mewarisi keterbatasan kamus tersebut — terutama pada kelas Netral "
        "yang datanya sedikit."
    )
    st.caption("Dibuat sebagai proyek portofolio · Streamlit · scikit-learn · Sastrawi")
