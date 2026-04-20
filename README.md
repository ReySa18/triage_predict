# 🏥 Prediksi Skor Triage dengan XGBoost & SHAP

Sistem prediksi level triase pasien Instalasi Gawat Darurat (IGD) menggunakan **XGBoost** dengan **Explainable AI (SHAP)** untuk interpretabilitas model, mengikuti framework **CRISP-DM**.

## 📊 Hasil Model

| Metrik | Target | Hasil | Status |
|---|---|---|---|
| **Accuracy** | ≥ 85% | **93.11%** | ✅ Tercapai |
| **F1-Score (macro)** | ≥ 0.80 | **0.9193** | ✅ Tercapai |
| **F1-Score (weighted)** | - | **0.9316** | - |

### Classification Report

| Kelas | Precision | Recall | F1-Score |
|---|---|---|---|
| Non-Urgent (0) | 0.97 | 0.95 | 0.96 |
| Less Urgent (1) | 0.86 | 0.90 | 0.88 |
| Urgent (2) | 0.90 | 0.91 | 0.90 |
| Emergency (3) | 0.92 | 0.94 | 0.93 |

---

## 📁 Struktur Proyek

```
├── dataset.csv                           # Dataset (18.000 records, 9 fitur + 1 target)
├── requirements.txt                      # Dependencies Python
├── notebooks/
│   ├── 01_business_understanding.ipynb   # Fase 1: Definisi masalah & tujuan
│   ├── 02_data_understanding_eda.ipynb   # Fase 2: Exploratory Data Analysis
│   ├── 03_data_preparation.ipynb         # Fase 3: Preprocessing & SMOTE
│   ├── 04_modeling_xgboost.ipynb         # Fase 4: Training & Hyperparameter Tuning
│   ├── 05_evaluation_shap.ipynb          # Fase 5: Evaluasi & SHAP Analysis
│   └── 06_deployment.ipynb               # Fase 6: Demo prediksi
├── src/
│   ├── preprocessing.py                  # Pipeline preprocessing
│   ├── model.py                          # Training & tuning functions
│   ├── evaluation.py                     # Metrik evaluasi & visualisasi
│   └── shap_analysis.py                  # SHAP visualizations
├── models/                               # Model tersimpan (.pkl)
├── outputs/figures/                      # Visualisasi yang dihasilkan
└── app/app.py                            # Streamlit web app
```

---

## 🚀 Tahapan Penggunaan

### 1. Clone Repository

```bash
git clone https://github.com/ReySa18/triage_predict.git
cd triage_predict
```

### 2. Buat Virtual Environment (Opsional tapi Disarankan)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Jalankan Notebooks (Berurutan)

Buka Jupyter Notebook:

```bash
jupyter notebook notebooks/
```

Jalankan notebook **secara berurutan** sesuai nomor:

| No | Notebook | Deskripsi | Waktu |
|---|---|---|---|
| 01 | `01_business_understanding.ipynb` | Membaca definisi masalah & tujuan | – (hanya markdown) |
| 02 | `02_data_understanding_eda.ipynb` | Eksplorasi data, visualisasi distribusi, korelasi | ~1 menit |
| 03 | `03_data_preparation.ipynb` | Encoding, split data, SMOTE balancing | ~30 detik |
| 04 | `04_modeling_xgboost.ipynb` | Baseline + XGBoost + Hyperparameter Tuning | ~5-10 menit |
| 05 | `05_evaluation_shap.ipynb` | Confusion matrix, ROC, SHAP analysis | ~1 menit |
| 06 | `06_deployment.ipynb` | Demo prediksi untuk berbagai skenario pasien | ~10 detik |

> **⚠️ Penting**: Notebook harus dijalankan berurutan karena notebook 04-06 membutuhkan output dari notebook sebelumnya (file `.pkl` di folder `models/`).

### 5. Jalankan Web App (Opsional)

Setelah model sudah dilatih (notebook 04 sudah dijalankan):

```bash
streamlit run app/app.py
```

Buka browser di `http://localhost:8501`. Fitur web app:
- Input parameter vital pasien melalui sidebar
- Prediksi level triage secara real-time
- Visualisasi probabilitas per kelas
- Penjelasan SHAP untuk setiap prediksi

---

## 📋 Dataset

Dataset berisi **18.000 records** pasien dengan 9 fitur dan 1 target:

| Fitur | Tipe | Deskripsi |
|---|---|---|
| `age` | Float | Usia pasien (0-95 tahun) |
| `heart_rate` | Float | Detak jantung (33-152 bpm) |
| `systolic_blood_pressure` | Float | Tekanan darah sistolik (66-220 mmHg) |
| `oxygen_saturation` | Float | Saturasi oksigen (80-100%) |
| `body_temperature` | Float | Suhu tubuh (34.5-41.1°C) |
| `pain_level` | Integer | Tingkat nyeri (1-10) |
| `chronic_disease_count` | Integer | Jumlah penyakit kronis (0-10) |
| `previous_er_visits` | Integer | Jumlah kunjungan ER sebelumnya (0-11) |
| `arrival_mode` | Categorical | Cara kedatangan (walk_in, wheelchair, ambulance) |

**Target**: `triage_level` (0=Non-Urgent, 1=Less Urgent, 2=Urgent, 3=Emergency)

---

## 🔬 Metodologi: CRISP-DM

```
1. Business Understanding  →  Definisi masalah triase IGD
2. Data Understanding      →  EDA, statistik deskriptif, korelasi
3. Data Preparation        →  Label Encoding, Stratified Split 80/20, SMOTE
4. Modeling                →  Baseline (LR, RF) + XGBoost + RandomizedSearchCV
5. Evaluation              →  Accuracy, F1, Confusion Matrix, ROC-AUC, SHAP
6. Deployment              →  Model .pkl + Streamlit Web App
```

---

## 🛠 Teknologi

- **Python 3.10+**
- **XGBoost** — Gradient Boosting Classifier
- **SHAP** — Explainable AI
- **scikit-learn** — Preprocessing, evaluasi, baseline models
- **imbalanced-learn** — SMOTE
- **Streamlit** — Web application
- **Matplotlib & Seaborn** — Visualisasi

---

## 📝 Catatan

- Model ini dibangun untuk tujuan **penelitian dan edukasi**
- **Tidak menggantikan** penilaian klinis dokter/perawat
- Perlu validasi klinis lebih lanjut sebelum digunakan di lingkungan nyata
