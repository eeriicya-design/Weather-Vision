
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

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(145deg, #edf5ff 0%, #f8fbff 55%, #eaf3fc 100%);
    color: #183653;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

h1, h2, h3 {
    color: #173b60;
    font-weight: 800;
}

.hero {
    background: linear-gradient(120deg, #102c4b, #205b8c, #3988bd);
    padding: 38px;
    border-radius: 25px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 12px 30px rgba(22, 65, 105, .16);
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 5px;
}

.hero p {
    color: #d8eaff;
    font-size: 15px;
}

.eyebrow {
    color: #a9d5ff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.section-card {
    background: white;
    padding: 22px;
    border-radius: 19px;
    border: 1px solid #dce9f6;
    box-shadow: 0 5px 18px rgba(30, 70, 110, .06);
    margin-bottom: 14px;
}

.feature-card {
    background: white;
    padding: 20px;
    border-radius: 18px;
    border: 1px solid #dce9f6;
    height: 100%;
}

.feature-icon {
    font-size: 30px;
}

.weather-note {
    background: #e4f1ff;
    padding: 17px;
    border-radius: 15px;
    border-left: 4px solid #3988bd;
    color: #234d73;
    margin: 12px 0;
}

.result-card {
    background: linear-gradient(130deg, #e1f0ff, #ffffff);
    border: 1px solid #cfe2f5;
    border-radius: 20px;
    padding: 23px;
    margin: 15px 0;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: #dceafa;
    padding: 7px;
    border-radius: 15px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 11px;
    padding: 12px 22px;
    color: #244c70;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    background: #245d91;
    color: white;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #2463a5, #398acb);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    padding: 10px 18px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #dce9f6;
    border-radius: 16px;
    padding: 17px;
    box-shadow: 0 4px 14px rgba(30, 70, 110, .05);
}

[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {
    background: white;
    border: 1px solid #dce9f6;
    border-radius: 15px;
    padding: 13px;
}

[data-testid="stDataFrame"] {
    border-radius: 15px;
}

div[data-testid="stProgressBar"] > div > div {
    background: #3988bd;
}

hr {
    border-color: #d6e5f3;
}

.footer {
    text-align: center;
    color: #66819b;
    font-size: 12px;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)


classes = [
    "cloudy",
    "foggy",
    "rainy",
    "shine",
    "sunrise"
]


weather_info = {
    "shine": {
        "name": "Shine",
        "icon": "☀️",
        "description": "Langit cerah dengan suasana yang terang.",
        "message": "Wah, cuacanya terlihat cerah! Hari yang pas untuk menikmati suasana di luar. Jangan lupa tetap nyaman dan gunakan pelindung matahari."
    },
    "cloudy": {
        "name": "Cloudy",
        "icon": "☁️",
        "description": "Langit terlihat berawan.",
        "message": "Sepertinya langit sedang cukup mendung. Kamu masih bisa menikmati kegiatan santai di luar, tetapi tetap perhatikan perubahan cuacanya, ya."
    },
    "rainy": {
        "name": "Rainy",
        "icon": "🌧️",
        "description": "Kondisi langit menunjukkan suasana hujan.",
        "message": "Looks like a rainy day! Nggak perlu khawatir, masih banyak kegiatan seru yang bisa kamu lakukan dari rumah."
    },
    "foggy": {
        "name": "Foggy",
        "icon": "🌫️",
        "description": "Pemandangan terlihat berkabut.",
        "message": "Langit tampak berkabut. Yuk, nikmati waktu dengan kegiatan santai di rumah dan tetap berhati-hati jika harus bepergian."
    },
    "sunrise": {
        "name": "Sunrise",
        "icon": "🌅",
        "description": "Gambar menunjukkan pemandangan matahari terbit.",
        "message": "What a beautiful morning! Suasana matahari terbit bisa jadi awal yang menyenangkan untuk memulai harimu."
    }
}


activities = {
    "shine": [
        "🧺 Piknik santai bersama teman",
        "🚲 Bersepeda menikmati suasana sekitar",
        "📸 Berburu foto pemandangan",
        "🌳 Mengunjungi taman",
        "🏸 Mencoba olahraga ringan"
    ],
    "cloudy": [
        "☕ Nongkrong santai di kafe",
        "🍜 Mencoba tempat wisata kuliner",
        "🚶 Jalan santai di sekitar taman",
        "📸 Fotografi pemandangan",
        "🛍️ Mengunjungi tempat wisata"
    ],
    "rainy": [
        "🎬 Marathon film atau serial favorit",
        "🍳 Memasak makanan kesukaan",
        "🧁 Mencoba resep baking baru",
        "🎮 Bermain game",
        "📖 Membaca buku sambil menikmati minuman hangat"
    ],
    "foggy": [
        "📚 Membaca buku",
        "🎬 Menonton film favorit",
        "🍜 Membuat makanan hangat",
        "🎮 Bermain game",
        "📝 Belajar atau menyelesaikan tugas"
    ],
    "sunrise": [
        "🌅 Menikmati pemandangan matahari terbit",
        "📸 Berburu foto sunrise",
        "🚶 Jalan pagi",
        "🏃 Jogging ringan",
        "🥐 Menikmati sarapan pagi"
    ]
}


outfits = {
    "shine": [
        "👕 Pilih kaos atau kemeja berbahan ringan.",
        "🧢 Topi bisa membantu melindungi kepala dari sinar matahari.",
        "🕶️ Kacamata hitam bisa menjadi pelengkap.",
        "👟 Gunakan alas kaki yang nyaman untuk beraktivitas."
    ],
    "cloudy": [
        "👔 Kaos atau kemeja kasual bisa jadi pilihan.",
        "🧥 Siapkan cardigan atau jaket tipis jika udara terasa sejuk.",
        "👖 Gunakan celana yang nyaman untuk bergerak.",
        "👟 Pilih alas kaki yang nyaman."
    ],
    "rainy": [
        "🧥 Gunakan jaket atau outer tahan air.",
        "☂️ Jangan lupa membawa payung atau jas hujan.",
        "👖 Pilih pakaian yang nyaman dan mudah kering.",
        "👟 Gunakan alas kaki dengan sol yang tidak licin."
    ],
    "foggy": [
        "🧶 Sweater atau jaket bisa membantu menjaga kehangatan.",
        "🧥 Gunakan pakaian berlapis agar mudah disesuaikan.",
        "👖 Pilih celana panjang yang nyaman.",
        "👟 Gunakan alas kaki yang nyaman dan tidak licin."
    ],
    "sunrise": [
        "🧥 Gunakan hoodie atau jaket ringan untuk menghadapi udara pagi.",
        "👕 Pilih pakaian yang nyaman untuk bergerak.",
        "👖 Celana panjang kasual bisa jadi pilihan.",
        "👟 Gunakan sepatu yang nyaman untuk jalan pagi."
    ]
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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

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
        confidence, prediction = torch.max(
            probabilities,
            1
        )

    weather = classes[prediction.item()]
    confidence = confidence.item() * 100

    return weather, confidence


def show_recommendation(weather):

    st.markdown("### 💡 What can you do today?")

    st.write(
        "Bingung mau melakukan apa? Ini beberapa ide "
        "kegiatan yang bisa kamu coba sesuai kategori gambar cuaca."
    )

    for activity in activities[weather]:
        st.markdown(f"- {activity}")


def show_outfit(weather):

    st.markdown("### 👕 Let's Pick Your Outfit!")

    st.write(
        "Biar tetap nyaman sepanjang hari, berikut beberapa "
        "tips berpakaian yang bisa kamu pertimbangkan."
    )

    for outfit in outfits[weather]:
        st.markdown(f"- {outfit}")


def show_result(image, source):

    weather, confidence = predict_weather(image)

    info = weather_info[weather]

    st.markdown("---")

    st.markdown("### ✨ Your Weather Result")

    st.image(
        image,
        caption=f"Gambar dari {source}",
        use_container_width=True
    )

    st.markdown(
        f"""
        <div class="result-card">
            <div style="font-size:14px;color:#52718e;">
                WE'VE DETECTED
            </div>
            <div style="font-size:32px;font-weight:800;color:#173b60;">
                {info['icon']} {info['name']}
            </div>
            <div style="color:#52718e;">
                {info['description']}
            </div>
            <br>
            <div style="color:#234d73;">
                {info['message']}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("**Model Confidence**")

    st.progress(
        int(confidence)
    )

    st.write(
        f"Model confidence: **{confidence:.2f}%**"
    )

    st.caption(
        "Confidence merupakan tingkat keyakinan model terhadap "
        "kategori yang diprediksi, bukan jaminan bahwa prediksi selalu benar."
    )

    st.divider()

    col1, col2 = st.columns(2, gap="large")

    with col1:
        show_recommendation(weather)

    with col2:
        show_outfit(weather)


@st.cache_data
def load_weather_data():

    data = pd.read_csv(
        "weather_bandung_final.csv"
    )

    data["time"] = pd.to_datetime(
        data["time"]
    )

    data = data.dropna(
        subset=["time"]
    )

    data["year"] = data["time"].dt.year
    data["month"] = data["time"].dt.month

    return data


def show_analytics():

    st.markdown(
        """
        <div class="section-card">
            <div style="font-size:12px;color:#3988bd;font-weight:800;">
                WEATHER DATA INSIGHTS
            </div>
            <h2>📊 Explore Bandung's Weather</h2>
            <p style="color:#58748f;">
                Penasaran bagaimana perubahan cuaca Bandung dari waktu ke waktu?
                Yuk, eksplorasi data historisnya di sini!
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    try:
        data = load_weather_data()

    except Exception as e:
        st.error(
            "Dataset belum bisa dibaca. Pastikan file "
            "weather_bandung_final.csv sudah ada di repository."
        )
        st.code(str(e))
        return

    years = sorted(
        data["year"].dropna().unique().tolist()
    )

    months = list(range(1, 13))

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

    col1, col2 = st.columns(2)

    with col1:
        selected_year = st.selectbox(
            "📅 Pilih tahun",
            ["Semua"] + years
        )

    with col2:
        selected_month = st.selectbox(
            "🗓️ Pilih bulan",
            ["Semua"] + months,
            format_func=lambda x: (
                x if x == "Semua" else month_names[x]
            )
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
        st.warning(
            "Belum ada data untuk periode yang kamu pilih."
        )
        return

    st.divider()

    st.markdown("### 🌤️ Weather at a Glance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "🌡️ Average Temperature",
            f"{filtered['temperature_2m'].mean():.1f} °C"
        )

    with col2:
        st.metric(
            "💧 Average Humidity",
            f"{filtered['relative_humidity_2m'].mean():.1f}%"
        )

    with col3:
        st.metric(
            "🌧️ Total Rainfall",
            f"{filtered['precipitation'].sum():.1f} mm"
        )

    with col4:
        st.metric(
            "📁 Total Records",
            f"{len(filtered):,}"
        )

    st.caption(
        "Ringkasan dihitung dari data historis pada periode yang dipilih."
    )

    st.divider()

    if (
        selected_year != "Semua"
        and selected_month != "Semua"
    ):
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

    st.markdown("### 🌡️ Temperature Trend")

    st.write(
        "Lihat bagaimana rata-rata suhu berubah "
        "selama periode yang dipilih."
    )

    st.line_chart(
        trend["temperature_2m"]
    )

    st.markdown("### 🌧️ Rainfall Trend")

    st.write(
        "Grafik ini menunjukkan total curah hujan "
        "pada setiap periode."
    )

    st.bar_chart(
        trend["precipitation"]
    )

    st.markdown("### 💧 Humidity Trend")

    st.write(
        "Amati perubahan rata-rata kelembapan udara."
    )

    st.line_chart(
        trend["relative_humidity_2m"]
    )

    st.divider()

    st.markdown("### 🌈 Weather Distribution")

    if "weather_category" in filtered.columns:

        distribution = (
            filtered["weather_category"]
            .value_counts()
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            distribution.index,
            distribution.values
        )

        ax.set_title(
            "Weather Category Distribution"
        )

        ax.set_xlabel("Weather Category")
        ax.set_ylabel("Number of Records")

        plt.xticks(rotation=25)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.markdown("### 📋 Explore the Dataset")

    st.write(
        f"Menampilkan **{len(filtered):,}** baris data "
        "sesuai filter yang kamu pilih."
    )

    st.dataframe(
        filtered,
        use_container_width=True
    )

    csv = filtered.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Weather Data",
        data=csv,
        file_name="weather_bandung_filtered.csv",
        mime="text/csv"
    )

    st.caption(
        "Data historis diperoleh dari Open-Meteo Archive API. "
        "Data ini berbasis pemodelan/reanalisis dan bukan "
        "pengukuran langsung dari satu stasiun cuaca."
    )


st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">YOUR DAILY WEATHER COMPANION</div>
        <h1>WeatherVision 🌦️</h1>
        <h3 style="color:#dceeff;font-weight:600;">
            Hey there! Ready to explore today's sky?
        </h3>
        <p>
            Yuk, kenali kondisi langit dan cari tahu apa yang
            bisa kamu lakukan untuk menikmati harimu.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">🌤️</div>
            <b>5 Weather Categories</b>
            <p style="color:#66819b;font-size:13px;">
                Kenali lima kategori gambar cuaca.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">🤖</div>
            <b>AI Image Detection</b>
            <p style="color:#66819b;font-size:13px;">
                Deteksi gambar menggunakan model CNN.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <b>Weather Analytics</b>
            <p style="color:#66819b;font-size:13px;">
                Eksplorasi data historis Bandung.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


st.write("")

tab1, tab2 = st.tabs([
    "🌦️ Weather Detection",
    "📊 Weather Analytics"
])


with tab1:

    st.markdown(
        """
        <div class="section-card">
            <h2>Let's Check the Weather!</h2>
            <p style="color:#66819b;">
                Upload foto langit atau gunakan kamera.
                Biar WeatherVision bantu mengenali kategori gambarnya!
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="weather-note">
            <b>🌈 What can WeatherVision recognize?</b><br>
            Shine ☀️ · Cloudy ☁️ · Rainy 🌧️ · Foggy 🌫️ · Sunrise 🌅
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown(
            """
            <div class="section-card">
                <h3>📁 Gallery Upload</h3>
                <p style="color:#66819b;">
                    Sudah punya foto langit? Yuk, upload dari perangkatmu.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Pilih foto dari galeri",
            type=["jpg", "jpeg", "png"],
            key="gallery"
        )

        if uploaded_file is not None:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            show_result(
                image,
                "galeri"
            )

    with col2:

        st.markdown(
            """
            <div class="section-card">
                <h3>📷 Live Camera</h3>
                <p style="color:#66819b;">
                    Mau langsung mencoba? Ambil foto langitmu sekarang!
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        camera_file = st.camera_input(
            "Ambil foto menggunakan kamera",
            key="camera"
        )

        if camera_file is not None:

            image = Image.open(
                camera_file
            ).convert("RGB")

            show_result(
                image,
                "kamera"
            )


with tab2:

    show_analytics()


st.markdown(
    """
    <div class="footer">
        🌦️ WeatherVision · CNN-Based Weather Classification
        & Historical Weather Analytics · Bandung
        <br>
        Made to help you understand the sky and enjoy your day.
    </div>
    """,
    unsafe_allow_html=True
)
