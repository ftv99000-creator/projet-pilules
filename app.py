"""Application Streamlit interactive pour démontrer la détection et la classification."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import classifier, review, shapes
from src.counter import process_array


st.set_page_config(
    page_title="Détection de pilules",
    page_icon="💊",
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
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


st.title("Détection, comptage et classification de pilules")
st.caption("Démonstration interactive du pipeline classique + MLP")

with st.sidebar:
    st.header("Paramètres")
    model_choices = [path for path in ("models/mlp.joblib", "models/multi_object_mlp.joblib")
                     if Path(path).is_file()]
    model_choice = st.selectbox("Modèle de classification", model_choices + ["Règles (sans MLP)"])
    method = st.selectbox(
        "Méthode de détection",
        ["separation", "multiseuil", "auto", "global", "otsu", "adaptatif", "saturation"],
    )
    min_area_pct = st.slider(
        "Aire minimale (% de l'image)",
        min_value=0.05,
        max_value=2.0,
        value=0.30,
        step=0.05,
    )
    use_polarity = st.checkbox("Filtrer la polarité", value=True, disabled=method in ("multiseuil", "separation"))
    remove_shadows = st.checkbox("Supprimer les ombres", value=True, disabled=method in ("multiseuil", "separation"))
    use_convex_hull = st.checkbox("Enveloppe convexe", value=True, disabled=method in ("multiseuil", "separation"))
    if method == "multiseuil":
        st.caption("Contours par gradients à plusieurs seuils, évalués sur les photos multi-pilules.")
    if method == "separation":
        st.caption("Séparation expérimentale de certains contours fusionnés. Le modèle utilise les annotations du projet.")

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

if image is None and (uploaded is not None or webcam is not None):
    st.error("Impossible de lire cette image. Choisissez un fichier JPG ou PNG valide.")
    st.stop()

if image is None:
    st.info("Chargez une image ou prenez une photo avec la webcam.")
    st.stop()

if method == "separation" and not Path("models/contours_separation.joblib").is_file():
    st.error("Le modèle de séparation est absent. Choisissez la méthode multiseuil.")
    st.stop()

model = load_model(model_choice)
min_area = min_area_pct / 100 * image.shape[0] * image.shape[1]

objects, counts, annotated, steps = process_array(
    image, model=model,
    method=method,
    min_area=min_area,
    use_polarity=use_polarity,
    remove_shadows=remove_shadows,
    use_convex_hull=use_convex_hull,
)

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

st.subheader("Vérification des détections")
if st.checkbox("Vérifier et corriger les boîtes", value=False):
    height, width = image.shape[:2]
    st.caption(
        "Ajoutez une ligne pour une pilule manquée ou supprimez une ligne erronée. "
        "Les coordonnées x et y partent du coin supérieur gauche, en pixels."
    )
    show_grid = st.checkbox("Afficher la grille de coordonnées", value=True)
    table = review.initial_table(objects)
    if show_grid:
        st.image(to_rgb(review.draw(image, table, grid=True)), channels="RGB",
                 use_container_width=True, caption="Détections initiales et coordonnées")
    settings = repr((image.shape, method, model_choice, min_area_pct, use_polarity,
                     remove_shadows, use_convex_hull)).encode()
    key = hashlib.blake2b(image.tobytes() + settings, digest_size=12).hexdigest()
    edited = st.data_editor(
        table, key=f"review_{key}", num_rows="dynamic", hide_index=True,
        use_container_width=True,
        column_config={
            "label": st.column_config.SelectboxColumn("Forme", options=shapes.CLASSES, required=True),
            "x": st.column_config.NumberColumn("x", min_value=0, max_value=width - 1, step=1, required=True),
            "y": st.column_config.NumberColumn("y", min_value=0, max_value=height - 1, step=1, required=True),
            "width": st.column_config.NumberColumn("Largeur", min_value=1, max_value=width, step=1, required=True),
            "height": st.column_config.NumberColumn("Hauteur", min_value=1, max_value=height, step=1, required=True),
        },
    )
    corrected, invalid = review.validate(edited, width, height)
    if invalid:
        st.warning("Complétez les lignes invalides ou placez leurs boîtes dans l'image : "
                   + ", ".join(map(str, invalid)))
    else:
        corrected_counts = review.counts(corrected)
        st.caption("Comptage après vérification manuelle")
        cols = st.columns(4)
        for col, label in zip(cols, ("total", "ronde", "ovale", "capsule")):
            col.metric(label.capitalize(), corrected_counts[label])
        corrected_image = review.draw(image, corrected)
        st.image(to_rgb(corrected_image), channels="RGB", use_container_width=True,
                 caption="Boîtes corrigées")
        st.download_button("Télécharger les boîtes corrigées", corrected.to_csv(index=False).encode("utf-8"),
                           file_name="boites_corrigees.csv", mime="text/csv")
        ok, encoded = cv2.imencode(".png", corrected_image)
        if ok:
            st.download_button("Télécharger l'image corrigée", encoded.tobytes(),
                               file_name="image_corrigee.png", mime="image/png")
