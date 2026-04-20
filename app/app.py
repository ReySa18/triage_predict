"""
Streamlit Web App — Prediksi Skor Triage
==========================================
Jalankan dengan: streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os
import sys

# Setup path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="Triage Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
    }
    .stAlert {font-size: 1.1rem;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# Load Model
# ============================================================
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'xgboost_triage_model.pkl')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

# ============================================================
# Header
# ============================================================
st.markdown('<p class="main-header">🏥 Sistem Prediksi Skor Triage</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Prediksi level triase pasien IGD menggunakan XGBoost & SHAP</p>', unsafe_allow_html=True)

st.divider()

if model is None:
    st.error("⚠️ Model belum tersedia. Jalankan notebook 04_modeling_xgboost.ipynb terlebih dahulu.")
    st.stop()

# ============================================================
# Sidebar — Input Parameters
# ============================================================
st.sidebar.header("📋 Parameter Pasien")
st.sidebar.markdown("Masukkan data vital pasien:")

age = st.sidebar.slider("Usia (tahun)", 0.0, 95.0, 45.0, 0.1)
heart_rate = st.sidebar.slider("Heart Rate (bpm)", 30.0, 160.0, 80.0, 0.1)
systolic_bp = st.sidebar.slider("Tekanan Darah Sistolik (mmHg)", 60.0, 220.0, 120.0, 0.1)
oxygen_sat = st.sidebar.slider("Saturasi Oksigen (%)", 79.0, 100.0, 97.0, 0.1)
body_temp = st.sidebar.slider("Suhu Tubuh (°C)", 34.0, 42.0, 36.8, 0.01)
pain_level = st.sidebar.slider("Tingkat Nyeri (1-10)", 1, 10, 3)
chronic_diseases = st.sidebar.slider("Jumlah Penyakit Kronis", 0, 10, 0)
previous_er = st.sidebar.slider("Kunjungan ER Sebelumnya", 0, 11, 0)
arrival_mode = st.sidebar.selectbox("Cara Kedatangan", ["walk_in", "wheelchair", "ambulance"])

# Encode arrival mode
mode_map = {'walk_in': 0, 'wheelchair': 1, 'ambulance': 2}
arrival_encoded = mode_map[arrival_mode]

# ============================================================
# Prediction
# ============================================================
features = np.array([[age, heart_rate, systolic_bp, oxygen_sat, body_temp,
                      pain_level, chronic_diseases, previous_er, arrival_encoded]])
feature_names = ['age', 'heart_rate', 'systolic_blood_pressure', 'oxygen_saturation',
                 'body_temperature', 'pain_level', 'chronic_disease_count',
                 'previous_er_visits', 'arrival_mode']
input_df = pd.DataFrame(features, columns=feature_names)

prediction = model.predict(input_df)[0]
probabilities = model.predict_proba(input_df)[0]

level_info = {
    0: {"name": "Non-Urgent", "color": "#2196F3", "emoji": "🟢", "desc": "Tidak memerlukan penanganan segera"},
    1: {"name": "Less Urgent", "color": "#4CAF50", "emoji": "🟡", "desc": "Memerlukan penanganan dalam waktu tertentu"},
    2: {"name": "Urgent", "color": "#FF9800", "emoji": "🟠", "desc": "Memerlukan penanganan segera"},
    3: {"name": "Emergency", "color": "#F44336", "emoji": "🔴", "desc": "Memerlukan penanganan darurat segera"},
}

# ============================================================
# Results Display
# ============================================================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🎯 Hasil Prediksi")
    info = level_info[prediction]
    
    st.markdown(f"""
    ### {info['emoji']} Triage Level: **{prediction}** — {info['name']}
    
    _{info['desc']}_
    """)
    
    st.subheader("📊 Probabilitas per Kelas")
    for i in range(4):
        li = level_info[i]
        pct = probabilities[i] * 100
        st.write(f"{li['emoji']} **Level {i} ({li['name']})**: {pct:.1f}%")
        st.progress(probabilities[i])

with col2:
    st.subheader("📈 Distribusi Probabilitas")
    
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [level_info[i]['color'] for i in range(4)]
    bars = ax.bar(
        [f"Level {i}\n{level_info[i]['name']}" for i in range(4)],
        probabilities * 100,
        color=colors,
        edgecolor='white',
        linewidth=2
    )
    
    for bar, prob in zip(bars, probabilities):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{prob*100:.1f}%', ha='center', fontweight='bold', fontsize=12)
    
    ax.set_ylabel('Probabilitas (%)', fontsize=12)
    ax.set_title('Prediksi Probabilitas per Triage Level', fontweight='bold', fontsize=14)
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ============================================================
# SHAP Explanation
# ============================================================
st.divider()
st.subheader("🔍 SHAP — Penjelasan Prediksi")
st.write("Kontribusi setiap fitur terhadap prediksi:")

try:
    explainer = shap.TreeExplainer(model)
    shap_values_single = explainer(input_df)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    shap.waterfall_plot(shap_values_single[0, :, prediction], max_display=10, show=False)
    plt.title(f'SHAP Waterfall — Predicted Level {prediction} ({info["name"]})', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    
except Exception as e:
    st.warning(f"SHAP visualization error: {e}")

# ============================================================
# Input Summary
# ============================================================
st.divider()
st.subheader("📋 Ringkasan Input")
st.dataframe(input_df.T.rename(columns={0: 'Nilai'}), use_container_width=True)

# ============================================================
# Footer
# ============================================================
st.divider()
st.markdown("""
<div style="text-align: center; color: #999; font-size: 0.9rem;">
    <p>⚠️ <strong>Disclaimer</strong>: Sistem ini hanya untuk tujuan penelitian dan edukasi. 
    Tidak menggantikan penilaian klinis dokter/perawat.</p>
    <p>© 2026 — Prediksi Triage dengan XGBoost & SHAP | Skripsi</p>
</div>
""", unsafe_allow_html=True)
