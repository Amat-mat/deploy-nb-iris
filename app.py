
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Prediksi Bunga Iris",
    page_icon="🌸",
    layout="centered"
)

# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("model_nb_iris.joblib")

nb = load_model()

# ==========================================
# TAMPILAN APLIKASI
# ==========================================

st.title("🌸 Klasifikasi Bunga Iris")

st.write(
    "Aplikasi prediksi jenis bunga Iris menggunakan "
    "algoritma Gaussian Naive Bayes."
)

st.divider()

# ==========================================
# INPUT DATA MENGGUNAKAN SLIDER
# ==========================================

st.subheader("Masukkan Data Bunga Iris")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider(
        "Sepal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=5.01,
        step=0.01,
        format="%.2f"
    )

    sepal_width = st.slider(
        "Sepal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=3.05,
        step=0.01,
        format="%.2f"
    )

with col2:
    petal_length = st.slider(
        "Petal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=1.04,
        step=0.01,
        format="%.2f"
    )

    petal_width = st.slider(
        "Petal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=0.02,
        step=0.01,
        format="%.2f"
    )

st.divider()

# ==========================================
# TOMBOL PREDIKSI
# ==========================================

if st.button(
    "🔍 Prediksi Jenis Bunga",
    use_container_width=True
):

    # Membuat DataFrame input
    data_baru = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=[
            "SepalLengthCm",
            "SepalWidthCm",
            "PetalLengthCm",
            "PetalWidthCm"
        ]
    )

    # Melakukan prediksi
    prediksi = nb.predict(data_baru)

    # Menghitung probabilitas
    probabilitas = nb.predict_proba(data_baru)

    # ======================================
    # HASIL PREDIKSI
    # ======================================

    st.subheader("Hasil Prediksi")

    st.success(
        f"🌸 Jenis bunga yang diprediksi: **{prediksi[0]}**"
    )

    # ======================================
    # PROBABILITAS KLASIFIKASI
    # ======================================

    st.subheader("Probabilitas Klasifikasi")

    hasil = pd.DataFrame({
        "Jenis Bunga": nb.classes_,
        "Probabilitas": probabilitas[0]
    })

    hasil["Persentase"] = hasil["Probabilitas"] * 100

    # Grafik probabilitas
    st.bar_chart(
        hasil.set_index("Jenis Bunga")["Persentase"]
    )

    # Tabel probabilitas
    st.dataframe(
        hasil[["Jenis Bunga", "Persentase"]].style.format({
            "Persentase": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    # ======================================
    # DATA INPUT
    # ======================================

    with st.expander("Lihat Data yang Dimasukkan"):
        st.dataframe(
            data_baru,
            use_container_width=True,
            hide_index=True
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Metode: Gaussian Naive Bayes | Dataset: Iris"
)
st.caption("Dibuat menggunakan Python dan Streamlit.")
