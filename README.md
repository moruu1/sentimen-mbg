# 🍱 Analisis Sentimen Program MBG

Web app klasifikasi sentimen (Positif / Netral / Negatif) opini publik tentang
Program Makan Bergizi Gratis. TF-IDF + SVM, dibangun dengan Streamlit.

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy gratis (Streamlit Community Cloud)
1. Upload semua file di folder ini ke repo GitHub publik (termasuk 2 file `.pkl`).
2. Buka https://share.streamlit.io → login GitHub → **New app**.
3. Pilih repo, branch `main`, main file `app.py` → **Deploy**.
4. Dapat link `https://namaapp.streamlit.app` untuk dipasang di portofolio.

Catatan: `scikit-learn==1.6.1` sengaja di-pin karena model dilatih dengan versi itu.
