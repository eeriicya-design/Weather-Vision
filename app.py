
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="WeatherVision",
    page_icon="🌦️",
    layout="wide"
)

classes = ["cloudy", "foggy", "rainy", "shine", "sunrise"]


@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 5)
    )

    checkpoint = torch.load(
        "weather_model.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_weather(image):
    image = image.convert("RGB")
    input_image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(input_image)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = torch.max(probabilities, 1)

    return classes[prediction.item()], confidence.item() * 100


def get_weather_recommendation(weather):

    recommendations = {
        "cloudy": {
            "indoor": ["Membaca buku", "Menonton film", "Belajar"],
            "outdoor": ["Jalan santai", "Berfoto", "Mengunjungi taman"],
            "tip": "Langit mendung. Periksa kemungkinan hujan."
        },

        "foggy": {
            "indoor": ["Membaca buku", "Memasak", "Menonton film"],
            "outdoor": ["Mengunjungi museum", "Berjalan di area aman"],
            "tip": "Kabut dapat mengurangi jarak pandang."
        },

        "rainy": {
            "indoor": ["Menonton film", "Membaca buku", "Belajar"],
            "outdoor": ["Mengunjungi kafe", "Ke pusat perbelanjaan"],
            "tip": "Cuaca hujan. Periksa kondisi jalan."
        },

        "shine": {
            "indoor": ["Menonton film", "Membaca buku", "Bermain game"],
            "outdoor": ["Berjalan santai", "Bersepeda", "Mengunjungi taman"],
            "tip": "Cuaca cerah. Gunakan pelindung matahari."
        },

        "sunrise": {
            "indoor": ["Menyiapkan sarapan", "Membaca buku"],
            "outdoor": ["Jalan pagi", "Fotografi", "Menikmati suasana pagi"],
            "tip": "Suasana matahari terbit cocok untuk aktivitas pagi."
        }
    }

    return recommendations[weather]


def show_recommendation(weather):

    recommendation = get_weather_recommendation(weather)

    st.subheader("🎯 Rekomendasi Aktivitas")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🏠 Indoor Activities")
        for activity in recommendation["indoor"]:
            st.write("•", activity)

    with col2:
        st.markdown("### 🌳 Outdoor Activities")
        for activity in recommendation["outdoor"]:
            st.write("•", activity)

    st.info("💡 Weather Tips: " + recommendation["tip"])


def show_activity_chart(weather):

    scores = {
        "cloudy": [80, 75],
        "foggy": [85, 50],
        "rainy": [95, 30],
        "shine": [65, 95],
        "sunrise": [70, 90]
    }

    indoor_score, outdoor_score = scores[weather]

    st.subheader("📊 Activity Suitability Comparison")

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        ["Indoor", "Outdoor"],
        [indoor_score, outdoor_score]
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Suitability Score (%)")
    ax.set_title("Indoor vs Outdoor Activities")

    for i, value in enumerate([indoor_score, outdoor_score]):
        ax.text(i, value + 2, f"{value}%", ha="center")

    st.pyplot(fig)
    plt.close(fig)


def show_result(image, source):

    weather, confidence = predict_weather(image)

    st.image(
        image,
        caption=f"Foto dari {source}",
        width=500
    )

    st.success("Deteksi berhasil!")

    st.subheader("🌦️ Hasil Deteksi")
    st.write("Kondisi cuaca:", weather.capitalize())
    st.write("Tingkat Keyakinan Model:", f"{confidence:.2f}%")

    st.divider()

    show_recommendation(weather)

    st.divider()

    show_activity_chart(weather)


@st.cache_data
def load_weather_data():

    data = pd.read_csv("weather_bandung_final.csv")

    data["time"] = pd.to_datetime(data["time"])
    data["year"] = data["time"].dt.year
    data["month"] = data["time"].dt.month

    return data


def show_analytics():

    st.header("📊 Weather Analytics")
    st.write("Analisis Data Historis Cuaca Kota Bandung 2021–2025")

    try:
        data = load_weather_data()
    except Exception as e:
        st.error("Dataset tidak dapat dibaca.")
        st.write("Pastikan weather_bandung_final.csv tersedia di GitHub.")
        st.code(str(e))
        return

    years = ["Semua"] + sorted(data["year"].unique().tolist())
    months = ["Semua"] + list(range(1, 13))

    col1, col2 = st.columns(2)

    with col1:
        selected_year = st.selectbox(
            "Pilih Tahun",
            years
        )

    with col2:
        selected_month = st.selectbox(
            "Pilih Bulan",
            months
        )

    filtered = data.copy()

    if selected_year != "Semua":
        filtered = filtered[
            filtered["year"] == selected_year
        ]

    if selected_month != "Semua":
        filtered = filtered[
            filtered["month"] == selected_month
        ]

    if filtered.empty:
        st.warning("Tidak ada data untuk pilihan tersebut.")
        return

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Rata-rata Suhu",
            f"{filtered['temperature_2m'].mean():.2f} °C"
        )

    with col2:
        st.metric(
            "Rata-rata Kelembapan",
            f"{filtered['relative_humidity_2m'].mean():.2f} %"
        )

    with col3:
        st.metric(
            "Total Curah Hujan",
            f"{filtered['precipitation'].sum():.2f} mm"
        )

    st.divider()

    if selected_year != "Semua" and selected_month != "Semua":
        period = "D"
    else:
        period = "MS"

    trend = (
        filtered
        .set_index("time")
        .resample(period)
        .agg({
            "temperature_2m": "mean",
            "relative_humidity_2m": "mean",
            "precipitation": "sum"
        })
        .dropna()
    )

    st.subheader("🌡️ Tren Suhu")

    st.line_chart(
        trend["temperature_2m"],
        x_label="Waktu",
        y_label="Suhu (°C)"
    )

    st.subheader("🌧️ Tren Curah Hujan")

    st.bar_chart(
        trend["precipitation"],
        x_label="Waktu",
        y_label="Curah Hujan (mm)"
    )

    st.subheader("💧 Tren Kelembapan")

    st.line_chart(
        trend["relative_humidity_2m"],
        x_label="Waktu",
        y_label="Kelembapan (%)"
    )

    st.divider()

    st.subheader("🌤️ Distribusi Kondisi Cuaca")

    if "weather_category" in filtered.columns:

        distribution = filtered["weather_category"].value_counts()

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            distribution.index,
            distribution.values
        )

        ax.set_xlabel("Kategori Cuaca")
        ax.set_ylabel("Jumlah Pengamatan")
        ax.set_title("Distribusi Kondisi Cuaca Bandung")

        plt.xticks(rotation=25)

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("📋 Tabel Data Cuaca")

    st.write("Jumlah pengamatan:", len(filtered))

    st.dataframe(
        filtered,
        use_container_width=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Data CSV",
        data=csv,
        file_name="weather_bandung_filtered.csv",
        mime="text/csv"
    )


st.title("🌦️ WeatherVision")

st.write(
    "Smart Weather Detection & Weather Analytics"
)

tab1, tab2 = st.tabs([
    "📸 Weather Detection",
    "📊 Weather Analytics"
])


with tab1:

    st.subheader("Deteksi Kondisi Cuaca")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 📁 Upload dari Galeri")

        uploaded_file = st.file_uploader(
            "Pilih foto cuaca",
            type=["jpg", "jpeg", "png"],
            key="gallery"
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            show_result(image, "galeri")

    with col2:

        st.markdown("### 📷 Gunakan Kamera")

        camera_file = st.camera_input(
            "Ambil foto kondisi cuaca",
            key="camera"
        )

        if camera_file is not None:

            image = Image.open(camera_file).convert("RGB")

            show_result(image, "kamera")


with tab2:

    show_analytics()
