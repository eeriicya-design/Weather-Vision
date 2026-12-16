
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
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
        use_container_width=True
    )

    st.success("Deteksi berhasil!")

    st.subheader("🌦️ Hasil Deteksi")
    st.write("Kondisi cuaca:", weather.capitalize())

    st.write("Tingkat Keyakinan Model:", f"{confidence:.2f}%")

    st.divider()

    show_recommendation(weather)

    st.divider()

    show_activity_chart(weather)


st.title("🌦️ WeatherVision")

st.subheader(
    "Smart Weather Detection & Activity Recommendation"
)

st.write(
    "Deteksi kondisi cuaca melalui foto dan dapatkan "
    "rekomendasi aktivitas yang sesuai."
)

st.divider()

st.header("📸 Deteksi Cuaca dari Galeri")

uploaded_file = st.file_uploader(
    "Pilih foto cuaca",
    type=["jpg", "jpeg", "png"],
    key="gallery"
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    show_result(image, "galeri")


st.divider()

st.header("📷 Deteksi Cuaca dari Kamera")

camera_file = st.camera_input(
    "Ambil foto kondisi cuaca",
    key="camera"
)

if camera_file is not None:
    image = Image.open(camera_file).convert("RGB")
    show_result(image, "kamera")
