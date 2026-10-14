import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(True),
    }


cells = [
    md(
        """
# Prediksi Risiko DBD Indonesia dengan STGNN

Notebook Google Colab lengkap dari pengambilan data, EDA, preprocessing, modeling, evaluasi, sampai ekspor hasil.

Notebook Google Colab ini mengikuti alur kerja website Explain Dengue:

1. Mengambil **kasus DBD historis** dari sumber open data asli wilayah Indonesia, bukan dari website Explain Dengue.
2. Mengambil **data iklim** dari **NASA POWER**, salah satu sumber yang disebutkan di website.
3. Mengambil **NDVI** dari **NASA Earth Observations / MODIS**, sumber lingkungan yang juga disebutkan website.
4. Menyusun data spasial per kabupaten/kota sebagai graf.
5. Melatih model **Spatio-Temporal Graph Neural Network sederhana**: graph convolution + GRU.
6. Menghasilkan prediksi kasus periode berikutnya dan klasifikasi risiko dengan ambang **mean + 1.25 x standar deviasi**.

Dataset kasus yang dipakai adalah dataset nyata dari **Portal Data Jawa Tengah / Dinas Kesehatan Provinsi Jawa Tengah**. Data iklim diunduh langsung dari **NASA POWER API**, dan NDVI diunduh dari **NASA Earth Observations (NEO) / MODIS**. Tidak ada data sintetis.

> Fokus notebook ini adalah membuat pipeline AI yang bisa dijalankan di Colab. Karena data kasus publik yang mudah diakses tersedia per triwulan, prediksi dibuat pada level periode triwulan, bukan bulanan.
"""
    ),
    md(
        """
## Daftar isi

1. Persiapan library dan konfigurasi.
2. Akuisisi data kasus DBD asli Indonesia.
3. EDA kasus DBD.
4. Metadata spasial wilayah.
5. Akuisisi data iklim NASA POWER dan NDVI NASA NEO/MODIS.
6. EDA iklim, NDVI, dan hubungan dengan kasus.
7. Preprocessing panel spasial-temporal.
8. Pembuatan graf spasial.
9. Training model STGNN.
10. Evaluasi model dan baseline.
11. Forecast risiko periode berikutnya.
12. Ekspor hasil akhir dan ringkasan.
"""
    ),
    md(
        """
## Sumber data

- Kasus DBD: Portal Data Jawa Tengah, beberapa resource CSV `Jumlah Kasus DBD menurut Kabupaten/Kota` untuk triwulan 2024-2025.
- Iklim: NASA POWER Daily API (`T2M`, `RH2M`, `PRECTOTCORR`) lalu dirata-ratakan ke periode triwulan.
- NDVI: NASA Earth Observations / MODIS (`MOD_NDVI_M`) CSV bulanan, disampling ke koordinat wilayah.

Catatan: OpenWeather tidak dipakai karena membutuhkan API key. NASA POWER dan NASA NEO tersedia terbuka tanpa kunci API.
"""
    ),
    md(
        """
## Desain metodologi

**Unit analisis**

- Baris data akhir adalah kombinasi `periode x wilayah`.
- Wilayah adalah kabupaten/kota di Provinsi Jawa Tengah.
- Target adalah `cases`, yaitu jumlah kasus DBD pada periode target.

**Fitur model**

- `cases`: kasus historis, dipakai sebagai sinyal autoregresif.
- `temp_c`: suhu rata-rata periode dari NASA POWER.
- `humidity_pct`: kelembaban rata-rata periode dari NASA POWER.
- `rain_mm_day`: curah hujan rata-rata harian dalam periode dari NASA POWER.
- `ndvi`: rata-rata NDVI MODIS/NASA NEO pada periode tersebut.

**Model**

- Graph Convolution menangkap hubungan spasial antar wilayah berdasarkan jarak geografis.
- GRU menangkap pola temporal dari beberapa periode sebelumnya.
- Output model adalah prediksi jumlah kasus pada periode berikutnya.

**Klasifikasi risiko**

Wilayah diberi label:

- `Alert` jika prediksi kasus lebih besar dari `mean historis + 1.25 x standar deviasi historis`.
- `No Alert` jika prediksi masih di bawah atau sama dengan ambang tersebut.
"""
    ),
    code(
        """
!pip -q install torch pandas numpy scikit-learn matplotlib seaborn requests
"""
    ),
    md(
        """
## 0. Import library dan konfigurasi

Cell ini memuat library utama:

- `pandas` dan `numpy` untuk pemrosesan data.
- `requests` untuk mengambil data dari API dan URL CSV.
- `matplotlib` dan `seaborn` untuk visualisasi.
- `scikit-learn` untuk scaling dan metrik evaluasi.
- `torch` untuk membangun model STGNN.

Seed dibuat tetap agar hasil training lebih mudah direplikasi.
"""
    ),
    code(
        """
import io
import math
import re
import time
import zipfile
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

pd.set_option("display.max_columns", 100)
sns.set_theme(style="whitegrid")
"""
    ),
    md(
        """
## 1. Akuisisi data kasus DBD asli dari Portal Data Jawa Tengah

Tujuan tahap ini:

- Mengunduh beberapa file CSV kasus DBD dari Portal Data Jawa Tengah.
- Membaca CSV secara robust karena beberapa file memakai `;` dan memiliki baris judul sebelum header.
- Menormalkan nama wilayah agar konsisten antar file.
- Menghasilkan tabel `cases` dengan kolom `period`, `region`, dan `cases`.

Data pada tahap ini adalah data kasus sungguhan dari open data pemerintah, bukan data sintetis dan bukan data dari website Explain Dengue.
"""
    ),
    code(
        """
CKAN_PACKAGE_SHOW = "https://data.jatengprov.go.id/api/3/action/package_show"
CKAN_DATASTORE_SEARCH = "https://data.jatengprov.go.id/api/3/action/datastore_search"

# Daftar ini memakai package slug CKAN resmi, bukan URL download tebak-tebakan.
# Notebook akan resolve resource aktif dari API CKAN dan memvalidasi download/datastore saat runtime.
CASE_RESOURCES = [
    {
        "period": "2024Q1",
        "package": "jumlah-kasus-baru-dbd-menurut-kabupaten-kota-th-2024-tw-1-di-provinsi-jawa-tengah",
    },
    {
        "period": "2024Q2",
        "package": "jumlah-kasus-dbd-menurut-kabupaten-kota-th-2024-triwulan-2-di-provinsi-jawa-tengah",
    },
    {
        "period": "2025Q1",
        "package": "jumlah-kasus-dbd-menurut-kabupaten-kota-tahun-2025-triwulan-1-di-provinsi-jawa-tengah",
    },
    {
        "period": "2025Q2",
        "package": "jumlah-kasus-dbd-triwulan-2-2025",
    },
]


def parse_csv_robust(content):
    text = content.decode("utf-8", errors="replace")
    candidates = [
        {"sep": ";", "skiprows": 1, "header": None},
        {"sep": ",", "skiprows": 1, "header": None},
        {"sep": ";", "skiprows": 1},
        {"sep": ";", "skiprows": 0},
        {"sep": ",", "skiprows": 0},
        {"sep": ",", "skiprows": 1},
        {"sep": None, "skiprows": 0, "engine": "python"},
    ]
    for opts in candidates:
        try:
            df = pd.read_csv(io.StringIO(text), **opts)
            df = df.dropna(axis=1, how="all")
            if df.shape[1] >= 2:
                return df
        except Exception:
            pass
    return pd.read_csv(io.BytesIO(content), sep=None, engine="python")


def get_case_resource(package_slug):
    response = requests.get(CKAN_PACKAGE_SHOW, params={"id": package_slug}, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success"):
        raise ValueError(f"CKAN package tidak bisa dibaca: {package_slug} -> {payload}")
    package = payload["result"]
    csv_resources = [
        r for r in package.get("resources", [])
        if str(r.get("format", "")).upper().replace(".", "") == "CSV" and r.get("state") == "active"
    ]
    if not csv_resources:
        raise ValueError(f"Tidak ada resource CSV aktif pada package: {package_slug}")
    resource = csv_resources[0].copy()
    resource["package_slug"] = package_slug
    resource["package_title"] = package.get("title", package_slug)
    return resource


def read_resource_dataframe(resource):
    url = resource.get("url", "")
    direct_error = None
    if url:
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            return parse_csv_robust(response.content), "download_url"
        except Exception as exc:
            direct_error = repr(exc)

    if resource.get("datastore_active"):
        response = requests.get(
            CKAN_DATASTORE_SEARCH,
            params={"resource_id": resource["id"], "limit": 5000},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("success"):
            records = payload["result"]["records"]
            return pd.DataFrame(records), "datastore_search"

    raise RuntimeError(
        "Resource kasus tidak bisa diakses. "
        f"package={resource.get('package_slug')} resource_id={resource.get('id')} "
        f"url={url} direct_error={direct_error}"
    )


def normalize_name(value):
    value = str(value).strip().upper()
    value = re.sub(r"^(KABUPATEN|KAB\\.)\\s+", "", value)
    value = re.sub(r"\\s+", " ", value)
    return value


def detect_case_columns(df):
    lower = {c: str(c).lower() for c in df.columns}
    region_candidates = [
        c for c, v in lower.items()
        if ("kab" in v or "kota" in v or "wilayah" in v) and "kode" not in v
    ]
    if not region_candidates:
        region_candidates = [df.columns[0]]

    numeric_cols = []
    for c in df.columns:
        s = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        if s.notna().sum() >= max(5, len(df) // 3):
            numeric_cols.append(c)
    numeric_cols = [c for c in numeric_cols if c != region_candidates[0]]
    if not numeric_cols:
        raise ValueError(f"Tidak menemukan kolom numerik kasus pada kolom: {list(df.columns)}")
    return region_candidates[0], numeric_cols[-1]


case_frames = []
source_rows = []
for item in CASE_RESOURCES:
    resource = get_case_resource(item["package"])
    raw, access_method = read_resource_dataframe(resource)
    region_col, case_col = detect_case_columns(raw)
    part = raw[[region_col, case_col]].copy()
    part.columns = ["region", "cases"]
    part["region"] = part["region"].map(normalize_name)
    part["cases"] = pd.to_numeric(part["cases"].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    part["period"] = item["period"]
    part["source_url"] = resource.get("url")
    part["source_package"] = resource.get("package_slug")
    part = part.dropna(subset=["region", "cases"])
    part = part[~part["region"].str.contains("JUMLAH|TOTAL|PROVINSI", na=False)]
    case_frames.append(part)
    source_rows.append({
        "period": item["period"],
        "package": resource.get("package_slug"),
        "title": resource.get("package_title"),
        "resource_id": resource.get("id"),
        "access_method": access_method,
        "url": resource.get("url"),
        "rows_loaded": len(part),
    })

cases = pd.concat(case_frames, ignore_index=True)
cases["cases"] = cases["cases"].astype(float)
cases = cases.groupby(["period", "region"], as_index=False).agg({"cases": "sum"})
case_sources = pd.DataFrame(source_rows)

display(case_sources)
print(cases.shape)
display(cases.head())
print("Periode:", sorted(cases["period"].unique()))
print("Jumlah wilayah:", cases["region"].nunique())
"""
    ),
    md(
        """
### Data dictionary kasus

| Kolom | Tipe | Penjelasan |
|---|---:|---|
| `period` | kategori | Periode observasi, misalnya `2024Q1`. |
| `region` | kategori | Nama kabupaten/kota yang sudah dinormalisasi. |
| `cases` | numerik | Jumlah kasus DBD pada periode dan wilayah tersebut. |

Kriteria kualitas minimum sebelum lanjut:

- Tidak ada `cases` kosong.
- Tidak ada duplikasi kombinasi `period-region`.
- Jumlah wilayah konsisten antar periode setelah digabung dengan metadata koordinat.
"""
    ),
    md(
        """
## 1A. EDA kasus DBD

EDA pada tahap ini menjawab pertanyaan:

- Berapa jumlah baris, periode, dan wilayah?
- Apakah ada missing value atau duplikasi `period-region`?
- Bagaimana total kasus berubah dari periode ke periode?
- Wilayah mana yang memiliki akumulasi kasus tertinggi?
- Apakah ada outlier atau distribusi kasus yang sangat timpang?

Visualisasi yang dibuat:

- Bar chart total kasus per periode.
- Bar chart top wilayah.
- Heatmap kasus wilayah x periode.
- Boxplot distribusi kasus per periode.
"""
    ),
    code(
        """
print("Ringkasan struktur data kasus")
display(cases.info())

quality_case = pd.DataFrame({
    "metric": [
        "baris",
        "jumlah_periode",
        "jumlah_wilayah",
        "missing_region",
        "missing_cases",
        "duplicate_period_region",
        "min_cases",
        "median_cases",
        "max_cases",
    ],
    "value": [
        len(cases),
        cases["period"].nunique(),
        cases["region"].nunique(),
        int(cases["region"].isna().sum()),
        int(cases["cases"].isna().sum()),
        int(cases.duplicated(["period", "region"]).sum()),
        cases["cases"].min(),
        cases["cases"].median(),
        cases["cases"].max(),
    ],
})
display(quality_case)

period_summary = (
    cases.groupby("period")["cases"]
    .agg(total_cases="sum", mean_cases="mean", median_cases="median", max_cases="max", n_regions="count")
    .reset_index()
)
display(period_summary)

plt.figure(figsize=(8, 4))
sns.barplot(data=period_summary, x="period", y="total_cases", color="#d94848")
plt.title("Total kasus DBD per periode")
plt.xlabel("Periode")
plt.ylabel("Total kasus")
plt.show()

top_regions = (
    cases.groupby("region")["cases"]
    .sum()
    .sort_values(ascending=False)
    .head(15)
    .reset_index()
)
plt.figure(figsize=(10, 6))
sns.barplot(data=top_regions, y="region", x="cases", color="#e76f51")
plt.title("Top 15 wilayah berdasarkan akumulasi kasus")
plt.xlabel("Akumulasi kasus")
plt.ylabel("")
plt.show()

case_pivot = cases.pivot(index="region", columns="period", values="cases").fillna(0)
plt.figure(figsize=(9, 12))
sns.heatmap(case_pivot, cmap="Reds", linewidths=0.2, linecolor="white")
plt.title("Heatmap kasus DBD per wilayah dan periode")
plt.xlabel("Periode")
plt.ylabel("Wilayah")
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(data=cases, x="period", y="cases", color="#f4a261")
plt.title("Distribusi kasus DBD per periode")
plt.xlabel("Periode")
plt.ylabel("Kasus")
plt.show()
"""
    ),
    md(
        """
## 2. Metadata koordinat kabupaten/kota

Model spasial membutuhkan koordinat wilayah untuk dua hal:

1. Mengambil data iklim dan NDVI berdasarkan latitude/longitude.
2. Membentuk graf spasial berdasarkan kedekatan geografis.

Koordinat di bawah adalah metadata lokasi pusat wilayah. Ini bukan data kasus sintetis; nilai kasus tetap berasal dari open data.
"""
    ),
    code(
        """
# Koordinat perkiraan pusat kabupaten/kota. Ini bukan data kasus sintetis; hanya metadata lokasi
# untuk mengambil iklim NASA POWER dan membangun graf kedekatan spasial.
COORDS = {
    "CILACAP": (-7.733, 109.000), "BANYUMAS": (-7.424, 109.239), "PURBALINGGA": (-7.389, 109.363),
    "BANJARNEGARA": (-7.397, 109.695), "KEBUMEN": (-7.677, 109.653), "PURWOREJO": (-7.713, 110.008),
    "WONOSOBO": (-7.363, 109.900), "MAGELANG": (-7.470, 110.217), "BOYOLALI": (-7.533, 110.595),
    "KLATEN": (-7.705, 110.606), "SUKOHARJO": (-7.680, 110.833), "WONOGIRI": (-7.815, 110.920),
    "KARANGANYAR": (-7.596, 110.951), "SRAGEN": (-7.430, 111.022), "GROBOGAN": (-7.086, 110.915),
    "BLORA": (-6.969, 111.418), "REMBANG": (-6.707, 111.341), "PATI": (-6.755, 111.038),
    "KUDUS": (-6.804, 110.841), "JEPARA": (-6.590, 110.668), "DEMAK": (-6.894, 110.638),
    "SEMARANG": (-7.176, 110.401), "TEMANGGUNG": (-7.316, 110.174), "KENDAL": (-6.924, 110.205),
    "BATANG": (-6.907, 109.730), "PEKALONGAN": (-7.031, 109.624), "PEMALANG": (-6.891, 109.380),
    "TEGAL": (-6.869, 109.140), "BREBES": (-6.869, 108.900), "KOTA MAGELANG": (-7.479, 110.217),
    "KOTA SURAKARTA": (-7.566, 110.816), "KOTA SALATIGA": (-7.331, 110.508),
    "KOTA SEMARANG": (-6.966, 110.416), "KOTA PEKALONGAN": (-6.889, 109.675), "KOTA TEGAL": (-6.868, 109.137),
}

regions = sorted(set(cases["region"]).intersection(COORDS.keys()))
cases = cases[cases["region"].isin(regions)].copy()
print("Wilayah dipakai:", len(regions))
print(regions)
"""
    ),
    md(
        """
## 2A. EDA spasial wilayah

Tahap ini mengecek coverage koordinat dan memberi gambaran kasar sebaran kasus di peta koordinat.

Output penting:

- Daftar wilayah yang dipakai model.
- Daftar wilayah yang tidak punya koordinat jika ada.
- Scatter plot longitude-latitude dengan ukuran titik berdasarkan total kasus.
"""
    ),
    code(
        """
coord_df = (
    pd.DataFrame.from_dict(COORDS, orient="index", columns=["lat", "lon"])
    .rename_axis("region")
    .reset_index()
)
coord_df = coord_df[coord_df["region"].isin(regions)].copy()
region_totals = cases.groupby("region")["cases"].sum().reset_index(name="total_cases")
coord_df = coord_df.merge(region_totals, on="region", how="left")

display(coord_df.head())

missing_coords = sorted(set(cases["region"]) - set(COORDS))
print("Wilayah tanpa koordinat:", missing_coords)

plt.figure(figsize=(8, 7))
sns.scatterplot(
    data=coord_df,
    x="lon",
    y="lat",
    size="total_cases",
    hue="total_cases",
    palette="Reds",
    sizes=(40, 450),
    legend=True,
)
for _, row in coord_df.nlargest(8, "total_cases").iterrows():
    plt.text(row["lon"] + 0.015, row["lat"] + 0.015, row["region"], fontsize=8)
plt.title("Sebaran wilayah dan total kasus DBD")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()
"""
    ),
    md(
        """
## 3. Akuisisi data iklim NASA POWER dan NDVI NASA NEO/MODIS

Website Explain Dengue menyebut variabel iklim dan NDVI sebagai sumber informasi lingkungan. Tahap ini mengambil:

- `T2M`: suhu udara 2 meter dari NASA POWER.
- `RH2M`: kelembaban relatif dari NASA POWER.
- `PRECTOTCORR`: curah hujan terkoreksi dari NASA POWER.
- `MOD_NDVI_M`: NDVI bulanan MODIS dari NASA NEO.

Data harian NASA POWER dirata-ratakan menjadi periode triwulan. NDVI bulanan juga dirata-ratakan menjadi triwulan.

Catatan performa: cell ini melakukan banyak request dan membaca file NDVI global, jadi paling lama dibanding cell lain.
"""
    ),
    code(
        """
PERIOD_DATES = {
    "2024Q1": ("20240101", "20240331"),
    "2024Q2": ("20240401", "20240630"),
    "2025Q1": ("20250101", "20250331"),
    "2025Q2": ("20250401", "20250630"),
}
PERIOD_MONTHS = {
    "2024Q1": ["2024-01", "2024-02", "2024-03"],
    "2024Q2": ["2024-04", "2024-05", "2024-06"],
    "2025Q1": ["2025-01", "2025-02", "2025-03"],
    "2025Q2": ["2025-04", "2025-05", "2025-06"],
}
NASA_PARAMS = "T2M,RH2M,PRECTOTCORR"


def fetch_nasa_power(lat, lon, start, end):
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters={NASA_PARAMS}&community=RE&longitude={lon}&latitude={lat}"
        f"&start={start}&end={end}&format=JSON"
    )
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    js = r.json()["properties"]["parameter"]
    df = pd.DataFrame(js)
    df.index = pd.to_datetime(df.index)
    return df.replace(-999, np.nan).astype(float)


_ndvi_cache = {}


def fetch_neo_ndvi_grid(month):
    if month not in _ndvi_cache:
        url = f"https://neo.gsfc.nasa.gov/archive/csv/MOD_NDVI_M/MOD_NDVI_M_{month}.CSV.gz"
        grid = pd.read_csv(url, header=None, compression="gzip")
        grid = grid.replace(99999.0, np.nan)
        _ndvi_cache[month] = grid
    return _ndvi_cache[month]


def sample_ndvi(month, lat, lon):
    # NASA NEO CSV 0.1 derajat: baris dari 90N ke 90S, kolom dari 180W ke 180E.
    grid = fetch_neo_ndvi_grid(month)
    row = int(np.clip(round((90 - lat) * 10), 0, grid.shape[0] - 1))
    col = int(np.clip(round((lon + 180) * 10), 0, grid.shape[1] - 1))
    value = grid.iat[row, col]
    if pd.notna(value):
        return float(value)

    # Beberapa titik pesisir bisa jatuh pada piksel laut/invalid. Jangan isi sintetis:
    # ambil piksel valid terdekat dari grid NASA NEO yang sama.
    for radius in range(1, 8):
        r0, r1 = max(0, row - radius), min(grid.shape[0], row + radius + 1)
        c0, c1 = max(0, col - radius), min(grid.shape[1], col + radius + 1)
        window = grid.iloc[r0:r1, c0:c1].stack(dropna=True)
        if len(window):
            nearest = None
            nearest_dist = float("inf")
            for (rr, cc), val in window.items():
                dist = (rr - row) ** 2 + (cc - col) ** 2
                if dist < nearest_dist:
                    nearest = val
                    nearest_dist = dist
            return float(nearest)
    return np.nan


def fetch_ndvi_period(period, lat, lon):
    values = [sample_ndvi(month, lat, lon) for month in PERIOD_MONTHS[period]]
    return float(np.nanmean(values))


climate_rows = []
for region in regions:
    lat, lon = COORDS[region]
    for period, (start, end) in PERIOD_DATES.items():
        daily = fetch_nasa_power(lat, lon, start, end)
        climate_rows.append({
            "region": region,
            "period": period,
            "temp_c": daily["T2M"].mean(),
            "humidity_pct": daily["RH2M"].mean(),
            "rain_mm_day": daily["PRECTOTCORR"].mean(),
            "ndvi": fetch_ndvi_period(period, lat, lon),
            "lat": lat,
            "lon": lon,
        })
        time.sleep(0.05)

climate = pd.DataFrame(climate_rows)
display(climate.head())
"""
    ),
    md(
        """
### Data dictionary fitur lingkungan

| Kolom | Sumber | Penjelasan |
|---|---|---|
| `temp_c` | NASA POWER `T2M` | Suhu udara 2 meter rata-rata periode, derajat Celsius. |
| `humidity_pct` | NASA POWER `RH2M` | Kelembaban relatif rata-rata periode, persen. |
| `rain_mm_day` | NASA POWER `PRECTOTCORR` | Curah hujan terkoreksi rata-rata harian, mm/hari. |
| `ndvi` | NASA NEO/MODIS `MOD_NDVI_M` | Indeks vegetasi rata-rata periode. |
| `lat`, `lon` | Metadata wilayah | Koordinat pusat wilayah untuk sampling data lingkungan dan graf. |
"""
    ),
    md(
        """
## 3A. EDA iklim dan NDVI

Tahap ini memeriksa apakah fitur lingkungan masuk akal sebelum dipakai model.

Yang dicek:

- Ringkasan statistik setiap fitur lingkungan.
- Distribusi suhu, kelembaban, curah hujan, dan NDVI per periode.
- Tren rata-rata fitur lingkungan antar periode.
"""
    ),
    code(
        """
climate_quality = climate[["temp_c", "humidity_pct", "rain_mm_day", "ndvi"]].agg(["count", "mean", "std", "min", "median", "max"]).T
display(climate_quality)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col, title in zip(
    axes.ravel(),
    ["temp_c", "humidity_pct", "rain_mm_day", "ndvi"],
    ["Suhu rata-rata", "Kelembaban rata-rata", "Curah hujan rata-rata", "NDVI rata-rata"],
):
    sns.boxplot(data=climate, x="period", y=col, ax=ax, color="#82c0cc")
    ax.set_title(title)
    ax.set_xlabel("")
plt.tight_layout()
plt.show()

climate_period = climate.groupby("period")[["temp_c", "humidity_pct", "rain_mm_day", "ndvi"]].mean().reset_index()
display(climate_period)

fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for ax, col in zip(axes.ravel(), ["temp_c", "humidity_pct", "rain_mm_day", "ndvi"]):
    sns.lineplot(data=climate_period, x="period", y=col, marker="o", ax=ax)
    ax.set_title(f"Rata-rata {col} per periode")
    ax.set_xlabel("")
plt.tight_layout()
plt.show()
"""
    ),
    md(
        """
## 4. Integrasi data kasus, iklim, dan NDVI

Tahap ini menggabungkan semua sumber data ke satu tabel analitik.

Output utama:

- `data`: tabel final long format berisi `period`, `region`, target `cases`, fitur iklim, NDVI, dan koordinat.
- `panel`: panel lengkap `periode x wilayah`.
- `X_raw`: tensor mentah berdimensi `(time, nodes, features)`.
- `y_raw`: target kasus berdimensi `(time, nodes)`.

Di sini juga dibuat korelasi dan scatter plot untuk melihat hubungan awal antara kasus dengan fitur lingkungan.
"""
    ),
    code(
        """
data = cases.merge(climate, on=["region", "period"], how="inner")
data = data.sort_values(["period", "region"]).reset_index(drop=True)
display(data.head())

feature_cols = ["cases", "temp_c", "humidity_pct", "rain_mm_day", "ndvi"]
all_periods = sorted(data["period"].unique())
all_regions = sorted(data["region"].unique())

print("Ukuran data gabungan:", data.shape)
print("Periode tersedia:", all_periods)
print("Wilayah tersedia sebelum complete-case filter:", len(all_regions))

missing_report = data[["cases", "temp_c", "humidity_pct", "rain_mm_day", "ndvi"]].isna().sum().reset_index()
missing_report.columns = ["column", "missing_count"]
display(missing_report)

coverage = (
    data.assign(row_complete=~data[feature_cols].isna().any(axis=1))
    .groupby("region")
    .agg(
        periods_present=("period", "nunique"),
        complete_rows=("row_complete", "sum"),
        total_cases=("cases", "sum"),
    )
    .reset_index()
)
display(coverage.sort_values(["complete_rows", "periods_present", "region"]).head(15))

required_periods = len(all_periods)
complete_regions = sorted(
    coverage.loc[
        (coverage["periods_present"] == required_periods)
        & (coverage["complete_rows"] == required_periods),
        "region",
    ]
)
excluded_regions = sorted(set(all_regions) - set(complete_regions))

print("Wilayah lengkap yang dipakai model:", len(complete_regions))
print("Wilayah dikeluarkan karena tidak lengkap atau ada fitur kosong:", excluded_regions)

if len(complete_regions) < 5:
    raise ValueError(
        "Terlalu sedikit wilayah lengkap untuk model graf. "
        "Cek tabel coverage dan sumber data kasus/iklim/NDVI."
    )

data_model = data[data["region"].isin(complete_regions)].dropna(subset=feature_cols).copy()
periods = sorted(data_model["period"].unique())
regions = sorted(data_model["region"].unique())

corr = data_model[feature_cols].corr(numeric_only=True)
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Korelasi kasus, iklim, dan NDVI")
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.ravel(), ["temp_c", "humidity_pct", "rain_mm_day", "ndvi"]):
    sns.scatterplot(data=data_model, x=col, y="cases", hue="period", ax=ax, alpha=0.8)
    ax.set_title(f"Kasus vs {col}")
plt.tight_layout()
plt.show()

panel = (
    data_model.set_index(["period", "region"])[feature_cols]
    .reindex(pd.MultiIndex.from_product([periods, regions], names=["period", "region"]))
    .reset_index()
)
if panel[feature_cols].isna().any().any():
    bad_rows = panel[panel[feature_cols].isna().any(axis=1)].copy()
    display(bad_rows.head(30))
    raise ValueError(
        "Masih ada nilai kosong setelah complete-case filter. "
        "Lihat bad_rows di atas untuk periode/wilayah yang bermasalah."
    )

X_raw = panel[feature_cols].to_numpy().reshape(len(periods), len(regions), len(feature_cols))
y_raw = X_raw[:, :, 0]

print("Tensor fitur mentah:", X_raw.shape, "(time, nodes, features)")
"""
    ),
    md(
        """
## 4A. Preprocessing untuk model

Tahap preprocessing dibuat eksplisit agar alurnya jelas:

1. Membuat window temporal dengan `LOOKBACK = 2`, artinya model melihat dua periode sebelumnya.
2. Membentuk target kasus pada periode berikutnya.
3. Membagi data secara kronologis: periode awal untuk train, periode terakhir untuk test.
4. Melakukan standardisasi fitur memakai `StandardScaler`.
5. Scaler hanya di-fit dari data train untuk mengurangi data leakage.

Karena dataset publik yang tersedia pendek, test set hanya periode paling akhir. Untuk riset serius, tambahkan lebih banyak periode data.
"""
    ),
    code(
        """
# Tahap preprocessing yang dilakukan:
# 1. Panel diseimbangkan: setiap periode harus punya semua wilayah.
# 2. Target adalah jumlah kasus periode t.
# 3. Fitur input adalah window beberapa periode sebelum t.
# 4. Semua fitur numerik distandardisasi memakai StandardScaler.
# 5. Sampel dibagi kronologis agar evaluasi memakai periode paling akhir.

LOOKBACK = 2
raw_samples_x, samples_y, target_periods, baseline_last_cases = [], [], [], []
for t in range(LOOKBACK, len(periods)):
    raw_samples_x.append(X_raw[t - LOOKBACK : t])
    samples_y.append(y_raw[t])
    baseline_last_cases.append(y_raw[t - 1])
    target_periods.append(periods[t])

raw_samples_x = np.stack(raw_samples_x)
y = torch.tensor(np.stack(samples_y), dtype=torch.float32)
baseline_last_cases = np.stack(baseline_last_cases)

n_samples = raw_samples_x.shape[0]
if n_samples < 2:
    raise ValueError("Butuh minimal 2 sampel temporal untuk train/test. Tambahkan periode data kasus.")

train_size = max(1, n_samples - 1)
train_idx = np.arange(train_size)
test_idx = np.arange(train_size, n_samples)

scaler = StandardScaler()
train_fit_matrix = raw_samples_x[train_idx].reshape(-1, len(feature_cols))
scaler.fit(train_fit_matrix)
samples_x = scaler.transform(raw_samples_x.reshape(-1, len(feature_cols))).reshape(raw_samples_x.shape)
X = torch.tensor(samples_x, dtype=torch.float32)

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

print("LOOKBACK:", LOOKBACK)
print("Jumlah sampel:", n_samples)
print("Target periods:", target_periods)
print("Train target periods:", [target_periods[i] for i in train_idx])
print("Test target periods:", [target_periods[i] for i in test_idx])
print("X_train:", tuple(X_train.shape), "X_test:", tuple(X_test.shape))
"""
    ),
    md(
        """
### Bentuk data setelah preprocessing

Setelah cell preprocessing:

- `X_train`: input training dengan bentuk `(sample, lookback, wilayah, fitur)`.
- `y_train`: target training dengan bentuk `(sample, wilayah)`.
- `X_test`: input evaluasi periode terakhir.
- `y_test`: target aktual periode terakhir.
- `target_periods`: daftar periode yang diprediksi oleh tiap sample.

Interpretasi sederhana:

Jika `LOOKBACK = 2`, maka untuk memprediksi `2024Q3`, model memakai informasi `2024Q1` dan `2024Q2`.
"""
    ),
    md(
        """
## 5. Pembuatan graf spasial

Setiap wilayah dianggap sebagai node. Edge dibuat dari kedekatan geografis:

- Hitung jarak Haversine antar wilayah.
- Hubungkan setiap wilayah ke `k = 5` tetangga terdekat.
- Buat graf simetris.
- Tambahkan self-loop.
- Normalisasi adjacency dengan rumus `D^-1/2 A D^-1/2`.

Adjacency ini dipakai oleh Graph Convolution untuk mencampur informasi antar wilayah bertetangga.
"""
    ),
    code(
        """
def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


n = len(regions)
dist = np.zeros((n, n), dtype=np.float32)
for i, a in enumerate(regions):
    for j, b in enumerate(regions):
        dist[i, j] = haversine(*COORDS[a], *COORDS[b])

# Hubungkan 5 tetangga terdekat per wilayah, lalu normalisasi A_hat = D^-1/2 (A+I) D^-1/2
k = 5
A = np.zeros((n, n), dtype=np.float32)
for i in range(n):
    neighbors = np.argsort(dist[i])[1 : k + 1]
    A[i, neighbors] = 1
A = np.maximum(A, A.T)
A = A + np.eye(n, dtype=np.float32)
D_inv_sqrt = np.diag(1.0 / np.sqrt(A.sum(axis=1)))
A_norm = D_inv_sqrt @ A @ D_inv_sqrt
A_t = torch.tensor(A_norm, dtype=torch.float32)

plt.figure(figsize=(7, 6))
sns.heatmap(A_norm, cmap="viridis", cbar=True)
plt.title("Adjacency graf wilayah Jawa Tengah")
plt.show()
"""
    ),
    md(
        """
## 6. Model STGNN: Graph Convolution + GRU

Arsitektur model:

1. Untuk setiap timestep, fitur setiap wilayah dilewatkan ke Graph Convolution.
2. Graph Convolution mencampur fitur wilayah dengan fitur tetangganya berdasarkan adjacency.
3. Representasi spasial dari beberapa timestep masuk ke GRU.
4. GRU menghasilkan embedding temporal.
5. Linear head menghasilkan prediksi jumlah kasus.
6. `softplus` memastikan output prediksi tidak negatif.

Loss yang dipakai adalah `SmoothL1Loss` karena lebih stabil terhadap outlier dibanding MSE murni.
"""
    ),
    code(
        """
class GraphConv(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        # x: batch, nodes, features
        x = torch.einsum("ij,bjf->bif", adj, x)
        return self.linear(x)


class STGNN(nn.Module):
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.gcn = GraphConv(n_features, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, adj):
        # x: batch, time, nodes, features
        batch, steps, nodes, feats = x.shape
        gcn_steps = []
        for t in range(steps):
            h = F.relu(self.gcn(x[:, t], adj))
            gcn_steps.append(h)
        h = torch.stack(gcn_steps, dim=2)  # batch, nodes, time, hidden
        h = h.reshape(batch * nodes, steps, -1)
        _, last = self.gru(h)
        out = self.head(last.squeeze(0)).reshape(batch, nodes)
        return F.softplus(out)


model = STGNN(n_features=len(feature_cols), hidden=48)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
loss_fn = nn.SmoothL1Loss()

history = []
EPOCHS = 800
for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    train_pred = model(X_train, A_t)
    loss = loss_fn(train_pred, y_train)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        test_pred = model(X_test, A_t)
        test_loss = loss_fn(test_pred, y_test).item()
    history.append({"epoch": epoch, "train_loss": loss.item(), "test_loss": test_loss})
    if epoch % 100 == 0:
        print(f"epoch={epoch:03d} train_loss={loss.item():.4f} test_loss={test_loss:.4f}")

history_df = pd.DataFrame(history)
plt.figure(figsize=(7, 3))
plt.plot(history_df["epoch"], history_df["train_loss"], label="train")
plt.plot(history_df["epoch"], history_df["test_loss"], label="test")
plt.title("Training loss")
plt.xlabel("epoch")
plt.ylabel("SmoothL1")
plt.legend()
plt.show()
"""
    ),
    md(
        """
## 7. Evaluasi model dan pembanding baseline

Evaluasi dilakukan dengan:

- `MAE`: rata-rata error absolut dalam satuan kasus.
- `RMSE`: memberi penalti lebih besar untuk error besar.
- `MAPE`: persentase error, dengan proteksi agar kasus nol tidak membuat pembagian bermasalah.

Notebook juga memakai baseline naive:

> Prediksi periode target = kasus pada periode sebelumnya.

Baseline ini penting. Model AI baru berguna jika hasilnya masuk akal dibanding pendekatan sederhana.
"""
    ),
    code(
        """
model.eval()
with torch.no_grad():
    fitted_all = model(X, A_t).numpy()
    fitted_train = model(X_train, A_t).numpy()
    fitted_test = model(X_test, A_t).numpy()


def regression_metrics(actual, predicted, label):
    actual = np.asarray(actual).ravel()
    predicted = np.asarray(predicted).ravel()
    return {
        "split": label,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": mean_absolute_percentage_error(np.maximum(actual, 1), np.maximum(predicted, 1)),
    }


baseline_test = baseline_last_cases[test_idx]
metrics_df = pd.DataFrame([
    regression_metrics(y_train.numpy(), fitted_train, "STGNN train"),
    regression_metrics(y_test.numpy(), fitted_test, "STGNN test"),
    regression_metrics(y_test.numpy(), baseline_test, "Baseline naive test"),
])
display(metrics_df)

eval_df = []
for sample_idx, period in enumerate(target_periods):
    for region_idx, region in enumerate(regions):
        eval_df.append({
            "period": period,
            "region": region,
            "split": "train" if sample_idx in train_idx else "test",
            "actual_cases": y.numpy()[sample_idx, region_idx],
            "predicted_cases": fitted_all[sample_idx, region_idx],
            "baseline_last_cases": baseline_last_cases[sample_idx, region_idx],
            "absolute_error": abs(y.numpy()[sample_idx, region_idx] - fitted_all[sample_idx, region_idx]),
        })
eval_df = pd.DataFrame(eval_df)

display(eval_df.sort_values("actual_cases", ascending=False).head(15))

plt.figure(figsize=(6, 5))
sns.scatterplot(data=eval_df, x="actual_cases", y="predicted_cases", hue="split")
maxv = max(eval_df["actual_cases"].max(), eval_df["predicted_cases"].max())
plt.plot([0, maxv], [0, maxv], "r--")
plt.title("Aktual vs prediksi")
plt.show()

error_top = eval_df.sort_values("absolute_error", ascending=False).head(15)
plt.figure(figsize=(10, 6))
sns.barplot(data=error_top, y="region", x="absolute_error", hue="period", dodge=False)
plt.title("Top 15 absolute error")
plt.xlabel("Absolute error")
plt.ylabel("")
plt.show()
"""
    ),
    code(
        """
# Forecast satu periode berikutnya dari dua periode terakhir yang tersedia.
last_window_raw = X_raw[-LOOKBACK:][None, ...]
last_window_scaled = scaler.transform(last_window_raw.reshape(-1, len(feature_cols))).reshape(last_window_raw.shape)
last_window = torch.tensor(last_window_scaled, dtype=torch.float32)
with torch.no_grad():
    next_pred = model(last_window, A_t).numpy().ravel()

baseline = (
    data.groupby("region")["cases"]
    .agg(["mean", "std"])
    .reindex(regions)
    .fillna(0)
)
threshold = baseline["mean"] + 1.25 * baseline["std"].fillna(0)

forecast = pd.DataFrame({
    "region": regions,
    "predicted_cases_next_period": np.round(next_pred, 1),
    "historical_mean": baseline["mean"].values.round(1),
    "historical_sd": baseline["std"].fillna(0).values.round(1),
    "alert_threshold_mu_plus_1_25sd": threshold.values.round(1),
})
forecast["risk"] = np.where(
    forecast["predicted_cases_next_period"] > forecast["alert_threshold_mu_plus_1_25sd"],
    "Alert",
    "No Alert",
)
forecast["risk_gap"] = (
    forecast["predicted_cases_next_period"] - forecast["alert_threshold_mu_plus_1_25sd"]
).round(1)
forecast = forecast.sort_values("predicted_cases_next_period", ascending=False)
display(forecast.head(15))

plt.figure(figsize=(10, 6))
sns.barplot(data=forecast.head(15), y="region", x="predicted_cases_next_period", hue="risk", dodge=False)
plt.title("Top 15 prediksi risiko DBD periode berikutnya")
plt.xlabel("Prediksi kasus")
plt.ylabel("")
plt.show()

plt.figure(figsize=(10, 6))
ordered = forecast.sort_values("risk_gap", ascending=False).head(15)
sns.barplot(data=ordered, y="region", x="risk_gap", hue="risk", dodge=False)
plt.axvline(0, color="black", linewidth=1)
plt.title("Top 15 jarak prediksi terhadap ambang alert")
plt.xlabel("Prediksi - ambang")
plt.ylabel("")
plt.show()
"""
    ),
    md(
        """
## 8. Interpretasi risiko dan ekspor hasil akhir

Tahap akhir menerjemahkan prediksi menjadi output yang bisa dipakai:

- `predicted_cases_next_period`: prediksi jumlah kasus periode berikutnya.
- `historical_mean`: rata-rata historis wilayah tersebut.
- `historical_sd`: standar deviasi historis wilayah tersebut.
- `alert_threshold_mu_plus_1_25sd`: ambang risiko.
- `risk_gap`: selisih prediksi terhadap ambang.
- `risk`: `Alert` atau `No Alert`.

File yang diekspor bisa diunduh dari panel file Colab setelah cell dijalankan.
"""
    ),
    code(
        """
final_columns = [
    "region",
    "predicted_cases_next_period",
    "historical_mean",
    "historical_sd",
    "alert_threshold_mu_plus_1_25sd",
    "risk_gap",
    "risk",
]
final_forecast = forecast[final_columns].copy()

print("Jumlah wilayah Alert:", int((final_forecast["risk"] == "Alert").sum()))
print("Jumlah wilayah No Alert:", int((final_forecast["risk"] == "No Alert").sum()))
display(final_forecast)

alert_regions = final_forecast[final_forecast["risk"] == "Alert"].copy()
if len(alert_regions):
    print("Prioritas wilayah alert:")
    display(alert_regions.sort_values("risk_gap", ascending=False))
else:
    print("Tidak ada wilayah yang melewati ambang alert pada forecast ini.")

final_forecast.to_csv("forecast_risiko_dbd_jawa_tengah.csv", index=False)
eval_df.to_csv("evaluasi_model_dbd_jawa_tengah.csv", index=False)
metrics_df.to_csv("metrik_model_dbd_jawa_tengah.csv", index=False)
torch.save(model.state_dict(), "stgnn_dbd_jawa_tengah.pt")

print("File output:")
print("- forecast_risiko_dbd_jawa_tengah.csv")
print("- evaluasi_model_dbd_jawa_tengah.csv")
print("- metrik_model_dbd_jawa_tengah.csv")
print("- stgnn_dbd_jawa_tengah.pt")
"""
    ),
    md(
        """
### Cara membaca file output

1. `forecast_risiko_dbd_jawa_tengah.csv`
   - File utama untuk membaca hasil prediksi risiko.
   - Urutkan berdasarkan `risk_gap` untuk melihat wilayah paling melewati ambang.

2. `evaluasi_model_dbd_jawa_tengah.csv`
   - Berisi aktual vs prediksi untuk tiap wilayah dan periode target.
   - Gunakan untuk mencari wilayah dengan error besar.

3. `metrik_model_dbd_jawa_tengah.csv`
   - Ringkasan MAE, RMSE, dan MAPE untuk train/test serta baseline naive.

4. `stgnn_dbd_jawa_tengah.pt`
   - Bobot model PyTorch hasil training.
   - Dapat dipakai ulang jika arsitektur model yang sama dibuat kembali.
"""
    ),
    md(
        """
## 9. Ringkasan cara kerja

Notebook ini meniru prinsip Explain Dengue:

- **Pengumpulan data**: kasus DBD historis dari open data Indonesia, iklim dari NASA POWER, NDVI dari NASA NEO/MODIS.
- **EDA**: validasi struktur data, missing value, distribusi kasus, tren periode, heatmap wilayah, sebaran spasial, korelasi kasus-iklim-NDVI.
- **Preprocessing**: normalisasi nama wilayah, panel seimbang periode x wilayah, standardisasi fitur, window temporal, split kronologis train/test.
- **Analisis spasial**: wilayah dijadikan node graf, edge dibuat dari kedekatan geografis.
- **Analisis temporal**: dua periode sebelumnya digunakan sebagai input GRU.
- **Prediksi**: model memprediksi jumlah kasus periode berikutnya dan dibandingkan dengan baseline naive.
- **Klasifikasi risiko**: `Alert` jika prediksi melebihi `mean + 1.25 x SD` baseline historis wilayah tersebut.
- **Tahap akhir**: hasil forecast, evaluasi, metrik, dan bobot model diekspor sebagai file.

Keterbatasan:

- Data kasus publik yang mudah diakses berbentuk triwulan, bukan bulanan penuh seperti website referensi.
- Model ini versi edukasi Colab yang ringan. Untuk produksi, gunakan rentang waktu lebih panjang, validasi out-of-sample ketat, dan tambahkan variabel lingkungan lain.
"""
    ),
    md(
        """
## 10. Checklist validasi

Sebelum hasil dipakai, cek hal berikut:

- Semua URL sumber data masih aktif.
- Jumlah wilayah pada `cases`, `climate`, dan `data` konsisten.
- Tidak ada missing value pada fitur model.
- Loss train turun dan loss test tidak ekstrem.
- Metrik STGNN dibandingkan baseline naive, bukan dilihat sendirian.
- Wilayah `Alert` masuk akal secara epidemiologi dan tidak hanya akibat outlier kecil pada data pendek.
- Jika akan dipakai untuk keputusan nyata, tambahkan data lebih panjang dan validasi dengan ahli kesehatan masyarakat.
"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "prediksi_dbd_indonesia_stgnn_colab.ipynb"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(
    json.dumps(notebook, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"Wrote {OUT_PATH}")
