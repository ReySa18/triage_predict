# Implementation Plan: Prediksi Skor Triage dengan XGBoost & SHAP (CRISP-DM)

## Ringkasan Proyek

Membangun model Machine Learning untuk **prediksi skor Triage** (klasifikasi multi-kelas: 0, 1, 2, 3) menggunakan **XGBoost** dengan **Explainable AI (SHAP)** untuk interpretabilitas model, mengikuti framework **CRISP-DM** secara sistematis.

## Profil Dataset

| Aspek | Detail |
|---|---|
| **File** | [dataset.csv](file:///d:/skripsi/dataset.csv) |
| **Jumlah Baris** | 18.000 |
| **Jumlah Fitur** | 9 fitur + 1 target |
| **Missing Values** | Tidak ada (0 di seluruh kolom) |
| **Target Variable** | `triage_level` (4 kelas: 0, 1, 2, 3) |

### Fitur-fitur Dataset

| Fitur | Tipe | Range | Deskripsi |
|---|---|---|---|
| `age` | Float | 0.0 – 95.0 | Usia pasien |
| `heart_rate` | Float | 33.4 – 152.3 | Detak jantung (bpm) |
| `systolic_blood_pressure` | Float | 65.8 – 219.7 | Tekanan darah sistolik (mmHg) |
| `oxygen_saturation` | Float | 79.5 – 100.0 | Saturasi oksigen (%) |
| `body_temperature` | Float | 34.47 – 41.13 | Suhu tubuh (°C) |
| `pain_level` | Integer | 1 – 10 | Tingkat nyeri pasien |
| `chronic_disease_count` | Integer | 0 – 10 | Jumlah penyakit kronis |
| `previous_er_visits` | Integer | 0 – 11 | Jumlah kunjungan ER sebelumnya |
| `arrival_mode` | Categorical | walk_in, wheelchair, ambulance | Cara kedatangan |

### Distribusi Target (Imbalanced)

| Triage Level | Jumlah | Persentase |
|---|---|---|
| **0** (Non-Urgent) | 9.924 | 55.13% |
| **1** (Less Urgent) | 4.484 | 24.91% |
| **2** (Urgent) | 2.701 | 15.01% |
| **3** (Emergency) | 891 | 4.95% |

> [!WARNING]
> Dataset memiliki **class imbalance** yang signifikan. Kelas 0 mendominasi (~55%), sedangkan kelas 3 hanya ~5%. Strategi penanganan diperlukan (SMOTE, class weights, dll).

### Korelasi Fitur dengan Target

| Fitur | Korelasi |
|---|---|
| `pain_level` | +0.901 (sangat kuat) |
| `body_temperature` | +0.745 |
| `heart_rate` | +0.698 |
| `oxygen_saturation` | -0.714 (negatif kuat) |
| `previous_er_visits` | +0.613 |
| `age` | +0.607 |
| `chronic_disease_count` | +0.606 |
| `systolic_blood_pressure` | +0.601 |

---

## Fase CRISP-DM

```mermaid
graph TD
    A["1. Business Understanding"] --> B["2. Data Understanding"]
    B --> C["3. Data Preparation"]
    C --> D["4. Modeling"]
    D --> E["5. Evaluation"]
    E --> F["6. Deployment"]
    E -->|"Iterasi"| C
```

---

## Fase 1: Business Understanding

### Tujuan Bisnis
- Mengembangkan sistem prediksi **skor Triage** pasien IGD (Instalasi Gawat Darurat) berdasarkan parameter vital dan riwayat pasien
- Mempercepat proses triase dan meningkatkan akurasi penentuan prioritas perawatan

### Tujuan Data Mining
- Membangun model klasifikasi multi-kelas (4 level triage: 0-3) menggunakan XGBoost
- Mencapai performa prediksi yang tinggi (target: Accuracy ≥ 85%, F1-Score ≥ 0.80)
- Menyediakan penjelasan model menggunakan SHAP untuk transparansi keputusan

### Kriteria Keberhasilan
| Kriteria | Target |
|---|---|
| Accuracy | ≥ 85% |
| Macro F1-Score | ≥ 0.80 |
| Interpretabilitas | SHAP values tersedia untuk setiap prediksi |

---

## Fase 2: Data Understanding

### 2.1 Pengumpulan Data
- Load dataset dari `dataset.csv`
- Verifikasi integritas dan format data

### 2.2 Eksplorasi Data (EDA)
Visualisasi dan analisis yang akan dilakukan:

1. **Distribusi setiap fitur** — Histogram + KDE plot
2. **Distribusi target** — Bar chart `triage_level`
3. **Korelasi antar fitur** — Heatmap Correlation Matrix
4. **Box plot per triage level** — Untuk setiap fitur numerik
5. **Count plot arrival_mode vs triage_level** — Hubungan cara datang dengan level triage
6. **Pair plot** — Untuk fitur-fitur dengan korelasi tertinggi

### 2.3 Verifikasi Kualitas Data
- Missing values check ✅ (Sudah terkonfirmasi: 0 missing)
- Deteksi outlier menggunakan IQR/Z-Score
- Duplikasi data check
- Konsistensi range data check

### Output Fase 2
- Jupyter Notebook EDA lengkap dengan visualisasi
- Ringkasan temuan statistik deskriptif

---

## Fase 3: Data Preparation

### 3.1 Encoding Fitur Kategorikal
- `arrival_mode`: **Label Encoding** atau **One-Hot Encoding**
  - walk_in → 0, wheelchair → 1, ambulance → 2 (Label Encoding)
  - Atau 3 kolom binary (One-Hot Encoding)

> [!IMPORTANT]
> **Keputusan yang diperlukan**: Pilih Label Encoding (mengasumsikan ada ordinalitas: walk_in < wheelchair < ambulance dari sisi urgensi) atau One-Hot Encoding (tidak ada asumsi ordinalitas). Rekomendasi: **Label Encoding** dengan urutan ordinal karena mode kedatangan memiliki hubungan logis dengan urgensi.

### 3.2 Feature Scaling
- **StandardScaler** atau **MinMaxScaler** untuk fitur numerik
- XGBoost secara teori tidak memerlukan scaling, tapi akan disiapkan untuk perbandingan

### 3.3 Penanganan Class Imbalance
Strategi yang akan diuji:

| Strategi | Deskripsi |
|---|---|
| **SMOTE** | Synthetic Minority Over-sampling Technique |
| **Class Weights** | `scale_pos_weight` / `sample_weight` pada XGBoost |
| **SMOTE + Tomek Links** | Kombinasi oversampling dan cleaning |

> [!IMPORTANT]
> **Keputusan yang diperlukan**: Pilih strategi penanganan imbalance. Rekomendasi: mulai dengan **SMOTE** karena memberikan keseimbangan tanpa menghilangkan data asli, lalu bandingkan dengan Class Weights pada XGBoost.

### 3.4 Split Data
- **Training set**: 80%
- **Testing set**: 20%
- Menggunakan **Stratified Split** untuk menjaga proporsi kelas
- Random state: 42 (untuk reproducibility)

### 3.5 Feature Engineering (Opsional)
Fitur turunan yang berpotensi meningkatkan performa:
- `vital_score` = gabungan normalisasi heart_rate, systolic_bp, oxygen_saturation, body_temperature
- `risk_score` = kombinasi age, chronic_disease_count, previous_er_visits
- Binning age ke kelompok usia (anak, dewasa, lansia)

### Output Fase 3
- Dataset yang siap untuk modeling (cleaned, encoded, balanced)
- Pipeline preprocessing yang reproducible

---

## Fase 4: Modeling

### 4.1 Baseline Model
- Model sederhana (e.g., Logistic Regression, Random Forest) sebagai pembanding baseline

### 4.2 XGBoost Classifier

```python
# Arsitektur Model
from xgboost import XGBClassifier

model = XGBClassifier(
    objective='multi:softprob',    # Multi-class classification
    num_class=4,                   # 4 triage levels
    eval_metric='mlogloss',        # Multi-class log loss
    use_label_encoder=False,
    random_state=42
)
```

### 4.3 Hyperparameter Tuning
Menggunakan **GridSearchCV** atau **RandomizedSearchCV** dengan **Stratified K-Fold CV (k=5)**:

| Hyperparameter | Range |
|---|---|
| `n_estimators` | [100, 200, 300, 500] |
| `max_depth` | [3, 5, 7, 9] |
| `learning_rate` | [0.01, 0.05, 0.1, 0.2] |
| `subsample` | [0.7, 0.8, 0.9, 1.0] |
| `colsample_bytree` | [0.7, 0.8, 0.9, 1.0] |
| `min_child_weight` | [1, 3, 5] |
| `gamma` | [0, 0.1, 0.2] |
| `reg_alpha` | [0, 0.01, 0.1] |
| `reg_lambda` | [1, 1.5, 2] |

### 4.4 Cross-Validation
- **Stratified K-Fold** (k=5 atau k=10)
- Evaluasi konsistensi performa di setiap fold

### Output Fase 4
- Model XGBoost terlatih dengan hyperparameter optimal
- Hasil cross-validation
- Feature importance dari XGBoost (built-in)

---

## Fase 5: Evaluation

### 5.1 Metrik Evaluasi

| Metrik | Deskripsi |
|---|---|
| **Accuracy** | Ketepatan keseluruhan |
| **Precision** (per kelas) | Ketepatan prediksi positif |
| **Recall** (per kelas) | Kemampuan mendeteksi kelas positif |
| **F1-Score** (macro/weighted) | Harmonic mean precision & recall |
| **Confusion Matrix** | Visualisasi klasifikasi per kelas |
| **Classification Report** | Lengkap per kelas |
| **ROC-AUC** (One-vs-Rest) | Area Under Curve per kelas |

### 5.2 Explainable AI — SHAP Analysis

```python
import shap

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
```

Visualisasi SHAP yang akan dihasilkan:

1. **SHAP Summary Plot (Bar)** — Global feature importance
2. **SHAP Summary Plot (Beeswarm)** — Distribusi dampak fitur per kelas
3. **SHAP Dependence Plot** — Interaksi antar fitur
4. **SHAP Waterfall Plot** — Penjelasan prediksi individual (per pasien)
5. **SHAP Force Plot** — Visualisasi kontribusi fitur untuk satu prediksi
6. **SHAP Decision Plot** — Alur keputusan model

### 5.3 Perbandingan dengan Baseline
- Tabel perbandingan performa XGBoost vs baseline model(s)
- Analisis apakah kompleksitas XGBoost terjustifikasi

### Output Fase 5
- Report evaluasi lengkap dengan semua metrik
- Visualisasi SHAP (global dan lokal)
- Analisis interpretabilitas model

---

## Fase 6: Deployment

### 6.1 Penyimpanan Model
```python
import joblib
joblib.dump(model, 'xgboost_triage_model.pkl')
joblib.dump(scaler, 'scaler.pkl')  # jika menggunakan scaler
```

### 6.2 Aplikasi Web Prediksi (Opsional)
- Dashboard berbasis **Streamlit** atau **Flask**
- Input: parameter vital pasien
- Output: prediksi triage level + penjelasan SHAP

### 6.3 Dokumentasi
- Laporan akhir lengkap
- Panduan penggunaan model
- Catatan limitasi dan rekomendasi

---

## Struktur File Proyek

```
d:\skripsi\
├── dataset.csv                          # Dataset asli
├── Salinan DIagram CRISP DM.png         # Diagram CRISP-DM
│
├── notebooks/
│   ├── 01_business_understanding.ipynb   # Fase 1
│   ├── 02_data_understanding_eda.ipynb   # Fase 2: EDA
│   ├── 03_data_preparation.ipynb         # Fase 3: Preprocessing
│   ├── 04_modeling_xgboost.ipynb         # Fase 4: Training & Tuning
│   ├── 05_evaluation_shap.ipynb          # Fase 5: Evaluasi & SHAP
│   └── 06_deployment.ipynb               # Fase 6: Deployment
│
├── src/
│   ├── preprocessing.py                  # Pipeline preprocessing
│   ├── model.py                          # Model training functions
│   ├── evaluation.py                     # Metrik evaluasi
│   └── shap_analysis.py                  # SHAP visualizations
│
├── models/
│   └── xgboost_triage_model.pkl          # Model tersimpan
│
├── outputs/
│   ├── figures/                          # Visualisasi EDA & SHAP
│   └── reports/                          # Laporan evaluasi
│
├── app/                                  # [Opsional] Web app
│   └── app.py                            # Streamlit app
│
└── requirements.txt                      # Dependencies
```

---

## Dependencies (requirements.txt)

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
shap>=0.43
matplotlib>=3.7
seaborn>=0.12
imbalanced-learn>=0.11
joblib>=1.3
jupyter>=1.0
streamlit>=1.28           # [Opsional] untuk deployment
```

---

## Alur Kerja Eksekusi

```mermaid
graph LR
    A["Load Data<br/>dataset.csv"] --> B["EDA<br/>Visualisasi & Statistik"]
    B --> C["Preprocessing<br/>Encoding, Scaling, SMOTE"]
    C --> D["Split Data<br/>80/20 Stratified"]
    D --> E["Train XGBoost<br/>+ Hyperparameter Tuning"]
    E --> F["Evaluate<br/>Accuracy, F1, Confusion Matrix"]
    F --> G["SHAP Analysis<br/>Global & Local Explanation"]
    G --> H["Save Model<br/>+ Deploy"]
```

---

## Open Questions

> [!IMPORTANT]
> **Pertanyaan untuk diputuskan sebelum eksekusi:**
>
> 1. **Encoding `arrival_mode`**: Gunakan **Label Encoding** (ordinal: walk_in=0, wheelchair=1, ambulance=2) atau **One-Hot Encoding**?
>
> 2. **Strategi Imbalance**: Mulai dengan **SMOTE**, **Class Weights pada XGBoost**, atau keduanya untuk perbandingan?
>
> 3. **Feature Engineering**: Apakah ingin menambah fitur turunan (vital_score, risk_score, age_group) atau cukup fitur asli saja?
>
> 4. **Deployment**: Apakah diperlukan web app (Streamlit) untuk demo, atau cukup notebook + model tersimpan?
>
> 5. **Baseline model**: Apakah perlu membandingkan dengan model lain (Logistic Regression, Random Forest, SVM) atau langsung fokus XGBoost saja?

---

## Verification Plan

### Automated Tests
- Menjalankan seluruh notebook secara berurutan tanpa error
- Memastikan metrik evaluasi memenuhi target (Accuracy ≥ 85%, F1 ≥ 0.80)
- Memastikan SHAP visualisasi berhasil di-generate

### Manual Verification
- Review kualitas visualisasi EDA
- Verifikasi interpretasi SHAP sesuai domain knowledge (e.g., pain_level tinggi → triage level tinggi)
- Cek konsistensi prediksi pada edge cases
