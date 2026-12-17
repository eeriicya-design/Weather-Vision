
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="WeatherVision",
    page_icon="🌤️",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #F2F8FF 0%, #FFFFFF 55%);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg, #123B70, #2679C9);
    padding: 35px;
    border-radius: 24px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 10px 25px rgba(25, 90, 155, 0.16);
}

.hero h1 {
    color: white;
    font-size: 42px;
    font-weight: 900;
    margin-bottom: 5px;
}

.hero p {
    color: #E1F0FF;
    font-size: 16px;
}

.section-title {
    color: #173D68;
    font-size: 25px;
    font-weight: 900;
    margin-top: 20px;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #71849B;
    font-size: 14px;
    margin-bottom: 18px;
}

.result-card {
    background: white;
    border: 1px solid #E1ECF7;
    border-radius: 20px;
    padding: 22px;
    box-shadow: 0 5px 18px rgba(30, 80, 130, 0.06);
    margin-top: 12px;
}

.weather-name {
    font-size: 29px;
    font-weight: 900;
    color: #1B568E;
}

.confidence {
    color: #647D99;
    font-size: 14px;
}

.info-card {
    background: #F3F8FF;
    border: 1px solid #E1ECF7;
    padding: 18px;
    border-radius: 17px;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #1C568D;
    margin-bottom: 8px;
}

.info-card p {
    color: #526B84;
    margin-bottom: 5px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 17px;
    border-radius: 16px;
    border: 1px solid #E1ECF7;
    box-shadow: 0 4px 14px rgba(30, 80, 130, 0.05);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
}

.stTabs [data-baseweb="tab"] {
    background: #EAF3FC;
    border-radius: 12px;
    padding: 10px 22px;
    color: #28577F;
    font-weight: 800;
}

.stTabs [aria-selected="true"] {
    background: #246EB2 !important;
    color: white !important;
}

div.stButton > button {
    border-radius: 12px;
    font-weight: 800;
}

</style>
""", unsafe_allow_html=True)


class_names = ["cloudy", "foggy", "rainy", "shine", "sunrise"]

weather_info = {
    "shine": {
        "icon": "☀️",
        "name": "Shine",
        "description": "Cuaca cerah! Saat yang pas untuk menikmati suasana luar ruangan.",
        "activities": [
            "Piknik santai bersama teman",
            "Bersepeda menikmati suasana",
            "Fotografi pemandangan",
            "Mengunjungi taman atau tempat wisata",
            "Olahraga ringan di luar ruangan"
        ],
        "outfit": [
            "Gunakan pakaian berbahan ringan dan nyaman.",
            "Topi atau kacamata hitam bisa jadi pelengkap.",
            "Pilih alas kaki yang nyaman untuk beraktivitas."
        ]
    },
    "cloudy": {
        "icon": "☁️",
        "name": "Cloudy",
        "description": "Langit berawan dengan suasana yang cocok untuk kegiatan santai.",
        "activities": [
            "Jalan santai menikmati suasana",
            "Wisata kuliner",
            "Mengunjungi kafe",
            "Fotografi pemandangan",
            "Menjelajahi tempat wisata"
        ],
        "outfit": [
            "Pilih pakaian kasual yang nyaman.",
            "Cardigan atau jaket tipis bisa menjadi pilihan.",
            "Gunakan sepatu yang nyaman untuk berjalan."
        ]
    },
    "rainy": {
        "icon": "🌧️",
        "name": "Rainy",
        "description": "Sedang hujan? Tidak masalah, masih banyak kegiatan seru yang bisa dilakukan.",
        "activities": [
            "Menonton film atau serial favorit",
            "Mencoba resep masakan baru",
            "Membuat camilan atau baking",
            "Bermain board game",
            "Membaca buku sambil menikmati minuman hangat"
        ],
        "outfit": [
            "Gunakan jaket yang tahan air.",
            "Siapkan payung atau jas hujan.",
            "Pilih alas kaki yang tidak licin.",
            "Gunakan pakaian yang nyaman dan mudah kering."
        ]
    },
    "foggy": {
        "icon": "🌫️",
        "name": "Foggy",
        "description": "Suasana berkabut dengan udara yang mungkin terasa lebih sejuk.",
        "activities": [
            "Membaca buku di rumah",
            "Menonton film favorit",
            "Menikmati makanan hangat",
            "Bermain game",
            "Belajar atau mengerjakan hobi"
        ],
        "outfit": [
            "Gunakan sweater atau jaket hangat.",
            "Pilih pakaian berlapis agar lebih nyaman.",
            "Gunakan celana dan sepatu yang nyaman."
        ]
    },
    "sunrise": {
        "icon": "🌅",
        "name": "Sunrise",
        "description": "Pemandangan matahari terbit! Waktu yang menyenangkan untuk memulai hari.",
        "activities": [
            "Menikmati pemandangan matahari terbit",
            "Fotografi sunrise",
            "Jalan pagi",
            "Jogging ringan",
            "Sarapan setelah beraktivitas"
        ],
        "outfit": [
            "Gunakan hoodie atau jaket tipis untuk udara pagi.",
            "Pilih pakaian yang nyaman untuk bergerak.",
            "Gunakan sepatu yang cocok untuk jalan pagi."
        ]
    }
}


activity_scores = {
    "shine": {"Indoor": 35, "Outdoor": 95},
    "cloudy": {"Indoor": 70, "Outdoor": 75},
    "rainy": {"Indoor": 95, "Outdoor": 20},
    "foggy": {"Indoor": 90, "Outdoor": 30},
    "sunrise": {"Indoor": 45, "Outdoor": 90}
}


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


transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_weather(image):
    model = load_model()

    image = image.convert("RGB")
    input_image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(input_image)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    weather = class_names[predicted.item()]
    confidence = confidence.item() * 100

    return weather, confidence


def show_activity_chart(weather):
    scores = activity_scores[weather]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    categories = ["Indoor", "Outdoor"]
    values = [scores["Indoor"], scores["Outdoor"]]
    bar_colors = ["#4B9BE8", "#FFC857"]

    positions = [0, 1]

    for position, value, color in zip(positions, values, bar_colors):
        bar = patches.FancyBboxPatch(
            (position - 0.23, 0),
            0.46,
            value,
            boxstyle="round,pad=0.015,rounding_size=5",
            linewidth=0,
            facecolor=color
        )
        ax.add_patch(bar)

        ax.text(
            position,
            value + 4,
            f"{value}%",
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color="#23466B"
        )

    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 115)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        categories,
        fontsize=12,
        fontweight="bold",
        color="#315777"
    )

    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(
        ["0", "20", "40", "60", "80", "100"],
        fontsize=9,
        color="#8296AA"
    )

    ax.set_ylabel(
        "Suitability score (%)",
        fontsize=10,
        color="#607D98"
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.22
    )

    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(axis="both", length=0)
    plt.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def show_result(weather, confidence):
    info = weather_info[weather]

    st.markdown(f"""
    <div class="result-card">
        <div style="font-size:38px;">{info['icon']}</div>
        <div class="weather-name">{info['name']}</div>
        <div class="confidence">
            Model confidence: <b>{confidence:.2f}%</b>
        </div>
        <br>
        <div style="color:#526B84;">{info['description']}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">✨ Ide Kegiatan</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-subtitle">Beberapa ide yang bisa kamu coba berdasarkan hasil deteksi.</div>',
        unsafe_allow_html=True
    )

    for activity in info["activities"]:
        st.markdown(
            f'<div class="info-card"><p>✦ {activity}</p></div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">👕 Outfit Recommendation</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-subtitle">Tips berpakaian agar tetap nyaman saat beraktivitas.</div>',
        unsafe_allow_html=True
    )

    for outfit in info["outfit"]:
        st.markdown(
            f'<div class="info-card"><p>✦ {outfit}</p></div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">📊 Where Should You Spend Your Day?</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-subtitle">Lihat tingkat kesesuaian aktivitas indoor dan outdoor berdasarkan kategori hasil deteksi.</div>',
        unsafe_allow_html=True
    )

    show_activity_chart(weather)

    st.caption(
        "Catatan: Persentase merupakan skor rekomendasi ilustratif, "
        "bukan probabilitas cuaca atau hasil pengukuran langsung."
    )


def show_detection():
    st.markdown(
        '<div class="section-title">🌤️ Weather Detection</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-subtitle">Yuk, cek kondisi cuaca dari sebuah gambar. Kamu bisa upload foto atau langsung menggunakan kamera.</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🖼️ Upload Your Photo")
        uploaded_file = st.file_uploader(
            "Pilih gambar dari galeri",
            type=["jpg", "jpeg", "png"],
            key="gallery_upload"
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(
                image,
                caption="Gambar yang dipilih",
                use_container_width=True
            )

            if st.button(
                "Deteksi Gambar",
                key="detect_gallery",
                use_container_width=True
            ):
                with st.spinner("Sedang membaca gambar..."):
                    weather, confidence = predict_weather(image)

                st.session_state["gallery_result"] = (
                    weather,
                    confidence
                )

        if "gallery_result" in st.session_state:
            st.markdown("---")
            st.markdown("### Hasil Deteksi Galeri")
            weather, confidence = st.session_state["gallery_result"]
            show_result(weather, confidence)

    with col2:
        st.markdown("### 📷 Use Your Camera")
        camera_image = st.camera_input(
            "Ambil foto menggunakan kamera",
            key="camera_capture"
        )

        if camera_image is not None:
            image = Image.open(camera_image).convert("RGB")

            if st.button(
                "Deteksi Kamera",
                key="detect_camera",
                use_container_width=True
            ):
                with st.spinner("Sedang membaca gambar..."):
                    weather, confidence = predict_weather(image)

                st.session_state["camera_result"] = (
                    weather,
                    confidence
                )

        if "camera_result" in st.session_state:
            st.markdown("---")
            st.markdown("### Hasil Deteksi Kamera")
            weather, confidence = st.session_state["camera_result"]
            show_result(weather, confidence)


@st.cache_data
def load_weather_data():
    data = pd.read_csv("weather_bandung_final.csv")
    data["time"] = pd.to_datetime(data["time"])
    data["year"] = data["time"].dt.year
    data["month"] = data["time"].dt.month
    return data


def show_analytics():
    st.markdown(
        '<div class="section-title">📈 Weather Analytics</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-subtitle">Jelajahi pola dan perubahan kondisi cuaca di Bandung berdasarkan data historis.</div>',
        unsafe_allow_html=True
    )

    try:
        data = load_weather_data()
    except FileNotFoundError:
        st.error(
            "File weather_bandung_final.csv tidak ditemukan. "
            "Pastikan file sudah ada di folder utama repository GitHub."
        )
        return
    except Exception as error:
        st.error(f"Data tidak dapat dibaca: {error}")
        return

    years = sorted(data["year"].dropna().unique().tolist())

    selected_year = st.selectbox(
        "Pilih tahun",
        years,
        index=len(years) - 1
    )

    filtered = data[data["year"] == selected_year].copy()

    month_names = {
        1: "Januari",
        2: "Februari",
        3: "Maret",
        4: "April",
        5: "Mei",
        6: "Juni",
        7: "Juli",
        8: "Agustus",
        9: "September",
        10: "Oktober",
        11: "November",
        12: "Desember"
    }

    month_options = {
        "Semua Bulan": None,
        **{month_names[i]: i for i in range(1, 13)}
    }

    selected_month_name = st.selectbox(
        "Pilih bulan",
        list(month_options.keys())
    )

    selected_month = month_options[selected_month_name]

    if selected_month is not None:
        filtered = filtered[
            filtered["month"] == selected_month
        ]

    if filtered.empty:
        st.warning("Tidak ada data untuk pilihan tersebut.")
        return

    temperature = filtered["temperature_2m"].mean()
    humidity = filtered["relative_humidity_2m"].mean()
    precipitation = filtered["precipitation"].sum()

    st.markdown("### Ringkasan Kondisi Cuaca")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "🌡️ Rata-rata Suhu",
        f"{temperature:.1f} °C"
    )

    metric2.metric(
        "💧 Rata-rata Kelembapan",
        f"{humidity:.1f}%"
    )

    metric3.metric(
        "🌧️ Total Curah Hujan",
        f"{precipitation:.1f} mm"
    )

    st.markdown("---")
    st.markdown("### 🌡️ Temperature Trend")

    temperature_trend = (
        filtered.set_index("time")["temperature_2m"]
        .resample("ME")
        .mean()
        .dropna()
    )

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(
        temperature_trend.index,
        temperature_trend.values,
        marker="o",
        linewidth=2.5,
        markersize=6
    )
    ax.set_ylabel("Temperature (°C)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("### 🌧️ Precipitation Trend")

    precipitation_trend = (
        filtered.set_index("time")["precipitation"]
        .resample("ME")
        .sum()
        .dropna()
    )

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(
        precipitation_trend.index.strftime("%b"),
        precipitation_trend.values
    )
    ax.set_ylabel("Precipitation (mm)")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("### 💧 Humidity Trend")

    humidity_trend = (
        filtered.set_index("time")["relative_humidity_2m"]
        .resample("ME")
        .mean()
        .dropna()
    )

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(
        humidity_trend.index.strftime("%b"),
        humidity_trend.values,
        marker="o",
        linewidth=2.5,
        markersize=6
    )
    ax.set_ylabel("Humidity (%)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    if "weather_category" in filtered.columns:
        st.markdown("### ☁️ Weather Category Distribution")

        category_counts = (
            filtered["weather_category"]
            .fillna("Unknown")
            .value_counts()
        )

        fig, ax = plt.subplots(figsize=(9, 4))
        bars = ax.bar(
            category_counts.index.astype(str),
            category_counts.values
        )

        ax.set_ylabel("Number of records")
        ax.grid(axis="y", alpha=0.2)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{int(height):,}",
                ha="center",
                va="bottom",
                fontsize=9
            )

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("---")
    st.markdown("### 📋 Weather Data")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Data CSV",
        data=csv,
        file_name="weather_bandung_filtered.csv",
        mime="text/csv",
        use_container_width=True
    )


st.markdown("""
<div class="hero">
    <h1>🌤️ WeatherVision</h1>
    <p>Your weather companion. Kenali kondisi cuaca, temukan ide kegiatan,
    dan jelajahi pola cuaca Bandung dalam satu tempat.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs([
    "🌤️ Weather Detection",
    "📊 Weather Analytics"
])

with tab1:
    show_detection()

with tab2:
    show_analytics()
