"""
Pipeline preprocessing teks — disalin PERSIS dari notebook training
(cleaning -> normalisasi -> tokenizing -> stopword removal -> stemming).

Model SVM dilatih pada teks yang sudah diproses seperti ini, jadi teks input
user HARUS melewati langkah yang sama sebelum masuk ke TF-IDF.
"""
import re

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

KAMUS_NORMALISASI = {
    "gk": "tidak", "ga": "tidak", "nggak": "tidak", "tdk": "tidak",
    "yg": "yang", "dr": "dari", "klo": "kalau", "kl": "kalau",
    "bgt": "banget", "gt": "gitu", "gtu": "gitu", "udh": "sudah",
    "udah": "sudah", "krn": "karena", "blm": "belum", "sdh": "sudah",
    "utk": "untuk", "pd": "pada", "kpd": "kepada", "trs": "terus", "jg": "juga",
}

_NEGASI = {"tidak", "bukan", "jangan"}
_STOPWORDS = {w for w in StopWordRemoverFactory().get_stop_words() if w not in _NEGASI}
_STEMMER = StemmerFactory().create_stemmer()


def clean_twitter_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"@[A-Za-z0-9_]+", "", text)        # mention
    text = re.sub(r"http\S+|www.\S+", "", text)       # link
    text = re.sub(r"RT[\s]+", "", text)               # RT
    text = re.sub(r"[^A-Za-z\s]", " ", text)          # angka & simbol
    text = re.sub(r"\s+", " ", text).strip()          # spasi berlebih
    return text.lower()                               # case folding


def normalisasi(text: str) -> str:
    return " ".join(KAMUS_NORMALISASI.get(w, w) for w in text.split())


def remove_stopword(text: str) -> str:
    return " ".join(w for w in text.split() if w not in _STOPWORDS)


def stemming(text: str) -> str:
    return " ".join(_STEMMER.stem(w) for w in text.split())


def preprocess_steps(text: str) -> dict:
    """Kembalikan hasil tiap tahap (untuk ditampilkan di UI)."""
    s1 = clean_twitter_text(text)
    s2 = normalisasi(s1)
    s3 = remove_stopword(s2)
    s4 = stemming(s3)
    return {
        "Cleaning & case folding": s1,
        "Normalisasi": s2,
        "Stopword removal": s3,
        "Stemming": s4,
    }


def preprocess(text: str) -> str:
    return preprocess_steps(text)["Stemming"]
