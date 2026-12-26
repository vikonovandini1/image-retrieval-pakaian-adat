
import os
import zipfile
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Image Retrieval Pakaian Adat Indonesia",
    page_icon="👘",
    layout="wide"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(APP_DIR, "data_final_app.csv")
FEATURE_PATH = os.path.join(APP_DIR, "resnet50_normalized.npy")
ZIP_PATH = os.path.join(APP_DIR, "images_thumbnails.zip")


@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    features = np.load(FEATURE_PATH)

    image_dir = os.path.join(tempfile.gettempdir(), "pakaian_adat_images")

    if not os.path.exists(image_dir) or not os.listdir(image_dir):
        os.makedirs(image_dir, exist_ok=True)

        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(image_dir)

    return df, features, image_dir


@st.cache_resource
def load_resnet_model():
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input

    model = ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )

    return model


def get_image_path(row, image_dir):
    return os.path.join(
        image_dir,
        str(row["thumbnail_file"]).replace("/", os.sep)
    )


def extract_uploaded_feature(image, model):
    from tensorflow.keras.applications.resnet50 import preprocess_input

    image = image.convert("RGB").resize((224, 224))
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    image_array = preprocess_input(image_array)

    feature = model.predict(image_array, verbose=0)[0]

    norm = np.linalg.norm(feature)

    if norm > 0:
        feature = feature / norm

    return feature


def search_similar(query_feature, features, top_k=5, exclude_index=None):
    similarities = np.dot(features, query_feature)

    if exclude_index is not None:
        similarities[exclude_index] = -1

    indices = np.argsort(similarities)[::-1][:top_k]

    return indices, similarities[indices]


def display_results(df, indices, similarities, image_dir):
    columns = st.columns(len(indices))

    for rank, (idx, similarity) in enumerate(
        zip(indices, similarities), start=1
    ):
        row = df.iloc[int(idx)]
        image_path = get_image_path(row, image_dir)

        with columns[rank - 1]:
            st.image(image_path, use_container_width=True)

            st.markdown(f"**Peringkat {rank}**")
            st.write(row["label_eval"].replace("_", " ").title())
            st.caption(f"Kemiripan: {similarity * 100:.2f}%")


st.title("👘 Image Retrieval Pakaian Adat Indonesia")

st.write(
    "Aplikasi pencarian gambar pakaian adat Indonesia "
    "menggunakan ekstraksi fitur ResNet50 dan cosine similarity."
)

try:
    df, features, image_dir = load_data()

except Exception as error:
    st.error(f"Gagal memuat dataset: {error}")
    st.stop()


if len(df) != len(features):
    st.error("Jumlah data gambar dan fitur tidak sama.")
    st.stop()


st.success(
    f"Dataset berhasil dimuat: {len(df):,} gambar "
    f"dari {df['label_eval'].nunique()} kategori."
)

st.divider()

search_mode = st.radio(
    "Pilih metode pencarian:",
    [
        "Pilih gambar dari dataset",
        "Upload gambar sendiri"
    ],
    horizontal=True
)

top_k = st.slider(
    "Jumlah hasil gambar yang ditampilkan:",
    min_value=1,
    max_value=10,
    value=5
)

query_feature = None
query_image = None
exclude_index = None

if search_mode == "Pilih gambar dari dataset":

    categories = sorted(df["label_eval"].unique())

    selected_category = st.selectbox(
        "Pilih kategori pakaian adat:",
        categories,
        format_func=lambda x: x.replace("_", " ").title()
    )

    category_df = df[df["label_eval"] == selected_category]

    selected_index = st.selectbox(
        "Pilih gambar:",
        category_df.index.tolist(),
        format_func=lambda x: (
            f"Gambar {x + 1} - "
            f"{df.loc[x, 'label_eval'].replace('_', ' ').title()}"
        )
    )

    selected_index = int(selected_index)
    query_image = get_image_path(df.iloc[selected_index], image_dir)
    query_feature = features[selected_index]
    exclude_index = selected_index

    st.subheader("Gambar acuan")
    st.image(query_image, width=300)

else:

    uploaded_file = st.file_uploader(
        "Upload gambar pakaian adat:",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:
        query_image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Gambar yang diunggah")
        st.image(query_image, width=300)

        if st.button("Cari gambar serupa", type="primary"):
            with st.spinner("Memproses gambar menggunakan ResNet50..."):
                try:
                    model = load_resnet_model()
                    query_feature = extract_uploaded_feature(
                        query_image, model
                    )

                    st.session_state["uploaded_feature"] = query_feature

                except Exception as error:
                    st.error(f"Gagal memproses gambar: {error}")

        query_feature = st.session_state.get("uploaded_feature")

if query_feature is not None:

    st.divider()
    st.subheader("Hasil pencarian gambar serupa")

    indices, similarities = search_similar(
        query_feature,
        features,
        top_k=top_k,
        exclude_index=exclude_index
    )

    display_results(df, indices, similarities, image_dir)

st.divider()

with st.expander("Tentang aplikasi"):
    st.write("""
    **Metode yang digunakan:**

    - ResNet50 untuk ekstraksi fitur gambar.
    - Cosine Similarity untuk menghitung kemiripan.
    - Dataset terdiri dari 3.655 gambar pakaian adat.
    - Terdapat 37 kategori pakaian adat Indonesia.

    Aplikasi ini merupakan implementasi Image Retrieval,
    bukan klasifikasi otomatis pakaian adat.
    """)
