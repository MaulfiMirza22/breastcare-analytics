# BreastCare Analytics | Kelompok 2
05TPLE011 | Teknik Informatika | Universitas Pamulang

Azili Hamdani Putra (241011401717), Maulfi Mirza Maulana (241011401714), Syaeful Anwar (231011400675).

Empat algoritma: Logistic Regression, SVM (GridSearchCV), Decision Tree, Random Forest. Split stratifikasi 70:30 yang sama. Tiga model tambahan menggunakan parameter dasar; hanya SVM dioptimasi. Metrik kelas positif M=1. Perbandingan data uji bersifat deskriptif, bukan validasi klinis.

Jalankan `python -m pip install -r requirements.txt` lalu `python -m streamlit run app.py`. Notebook Breast_Cancer_UAS_V2.ipynb menghasilkan semua artefak termasuk models.pkl. Salin seluruh hasil ekspor bersamaan.

Tema biru dipertahankan untuk konsistensi dengan desain sebelumnya. Pengujian notebook, serialisasi dan sintaks berhasil; browser belum diuji karena Streamlit tidak tersedia pada lingkungan pengembangan.
