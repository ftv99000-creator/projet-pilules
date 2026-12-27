"""Application Streamlit interactive pour démontrer la détection et la classification."""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import classifier, segmentation
from src.counter import process_image


st.set_page_config(
    page_title="Détection de pilules",
    page_icon="pilule",
    layout="wide",
)


@st.cache_resource
def load_model(path):
    if path == "Règles (sans MLP)":
        return None
    return classifier.load(path)


def to_rgb(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_upload(upload):
    data = np.frombuffer(upload.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


st.title("Détection, comptage et classification de pilules")
st.caption("Démonstration interactive du pipeline classique + MLP")

with st.sidebar:
    st.header("Paramètres")
    model_choice = st.selectbox(
        "Modèle de classification",
        [
            "models/mlp.joblib",
            "models/multi_object_mlp.joblib",
            "Règles (sans MLP)",
        ],
    )
    method = st.selectbox(
        "Méthode de seuillage",
        ["auto", "global", "otsu", "adaptatif", "saturation"],
    )
    min_area_pct = st.slider(
        "Aire minimale (% de l'image)",
        min_value=0.05,
        max_value=2.0,
        value=0.20,
        step=0.05,
    )
    use_polarity = st.checkbox("Filtrer la polarité", value=True)
    remove_shadows = st.checkbox("Supprimer les ombres", value=True)
    use_convex_hull = st.checkbox("Enveloppe convexe", value=True)

tab_upload, tab_webcam = st.tabs(["Image", "Webcam"])

with tab_upload:
    uploaded = st.file_uploader(
        "Choisir une photo",
        type=["jpg", "jpeg", "png"],
    )
    source_name = "image_upload"
    image = read_upload(uploaded) if uploaded is not None else None

with tab_webcam:
    webcam = st.camera_input("Prendre une photo avec la webcam")
    if webcam is not None:
        source_name = "webcam"
        image = read_upload(webcam)
    else:
        if "image" not in locals():
            image = None

if image is None:
    st.info("Chargez une image ou prenez une photo avec la webcam.")
    st.stop()

model = load_model(model_choice)
min_area = min_area_pct / 100 * image.shape[0] * image.shape[1]

mask, steps = segmentation.segment(
    image,
    method=method,
    use_polarity=use_polarity,
    remove_shadows=remove_shadows,
    use_convex_hull=use_convex_hull,
)

with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temporary:
    cv2.imwrite(temporary.name, image)
    temporary_path = Path(temporary.name)

try:
    objects, counts, annotated = process_image(
        temporary_path,
        model=model,
        method=method,
        min_area=min_area,
        use_polarity=use_polarity,
        remove_shadows=remove_shadows,
        use_convex_hull=use_convex_hull,
    )
finally:
    temporary_path.unlink(missing_ok=True)

st.subheader("Résultat")
metric_columns = st.columns(4)
metric_columns[0].metric("Total", counts["total"])
metric_columns[1].metric("Rondes", counts["ronde"])
metric_columns[2].metric("Ovales", counts["ovale"])
metric_columns[3].metric("Capsules", counts["capsule"])

result_columns = st.columns([1, 1])
with result_columns[0]:
    st.caption("Image originale")
    st.image(to_rgb(image), channels="RGB", use_container_width=True)
with result_columns[1]:
    st.caption("Objets détectés et classés")
    st.image(to_rgb(annotated), channels="RGB", use_container_width=True)

st.subheader("Étapes du traitement")
step_columns = st.columns(3)
step_items = list(steps.items())
for index, (name, step) in enumerate(step_items):
    with step_columns[index % 3]:
        st.caption(name)
        st.image(to_rgb(step), channels="RGB", use_container_width=True)

if len(objects):
    st.subheader("Mesures des objets")
    display_columns = [
        column for column in [
            "id", "label", "proba", "area", "perimeter",
            "circularity", "aspect", "extent",
        ]
        if column in objects.columns
    ]
    display = objects[display_columns].copy()
    if "proba" in display:
        display["proba"] = display["proba"].map(
            lambda value: "" if pd.isna(value) else f"{100 * value:.1f} %",
        )
    st.dataframe(display, use_container_width=True)
    st.download_button(
        "Télécharger les mesures CSV",
        data=objects.to_csv(index=False).encode("utf-8"),
        file_name="mesures_pilules.csv",
        mime="text/csv",
    )
else:
    st.warning("Aucun objet détecté avec les paramètres actuels.")
