# Prediksi DBD Indonesia (STGNN)

Pipeline prediksi kasus Demam Berdarah Dengue (DBD) per kabupaten/kota di Jawa Tengah menggunakan Spatio-Temporal Graph Neural Network (Graph Convolution + GRU) yang siap dijalankan di Google Colab.

## Struktur Proyek

```text
.
├── notebooks/
│   ├── prediksi_dbd_indonesia_stgnn_colab.ipynb   # Notebook utama (Google Colab)
│   └── archive/
│       └── STGNN_Dengue_Prediction_RealData.ipynb   # Prototipe awal (level provinsi)
├── scripts/
│   ├── create_colab_notebook.py                     # Generator notebook utama (Python)
│   ├── create_colab_notebook.mjs                    # Generator notebook utama (Node.js)
│   ├── verify_case_sources.py                       # Cek live endpoint CKAN Portal Data Jateng
│   └── verify_notebook_syntax.py                    # Validasi sintaks Python semua code cell
├── data/
│   └── raw/                                         # Sampel CSV kasus DBD lokal
├── requirements.txt
└── .gitignore
```

## Alur Kerja Notebook

1. Akuisisi data kasus historis DBD dari CKAN API Portal Data Jawa Tengah (2024Q1–2025Q2) dengan fallback `datastore_search`.
2. Akuisisi data iklim harian dari NASA POWER API (suhu, kelembaban, curah hujan).
3. Akuisisi NDVI bulanan dari NASA Earth Observations (NEO) / MODIS `MOD_NDVI_M` (dengan fallback piksel valid terdekat untuk titik pesisir).
4. EDA kasus, spasial, iklim, korelasi, dan distribusi.
5. Preprocessing panel spasial-temporal (complete-case filter), standardisasi fitur, window temporal, dan split kronologis train/test.
6. Konstruksi graf spasial antar kabupaten/kota dan pelatihan model Graph Convolution + GRU dibandingkan baseline naive.
7. Klasifikasi risiko `Alert` (ambang `mean + 1.25 * std`) serta ekspor forecast CSV, evaluasi CSV, metrik CSV, dan bobot model `.pt`.

## Penggunaan Lokal (Generator & Verifikasi)

```bash
pip install -r requirements.txt

# Regenerasi notebook utama
python scripts/create_colab_notebook.py

# Validasi sintaks seluruh sel kode notebook
python scripts/verify_notebook_syntax.py

# Verifikasi ketersediaan endpoint sumber data kasus
python scripts/verify_case_sources.py
```
