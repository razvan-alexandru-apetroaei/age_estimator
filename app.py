"""
Streamlit web app for age estimation.
Usage: streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

WEIGHTS_PATH = "weights/best_model.pth"

st.set_page_config(page_title="Age Estimator", page_icon="🧑", layout="centered")
st.title("Age Estimator")
st.write("Upload a photo — the model detects all faces and estimates each person's age.")


@st.cache_resource
def load_predictor():
    from predictor import AgePredictor
    return AgePredictor(WEIGHTS_PATH)


def annotate_pil(image: Image.Image, results) -> Image.Image:
    draw = ImageDraw.Draw(image)
    for face, age, group in results:
        x1, y1, x2, y2 = face.bbox
        draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 100), width=3)
        label = f"{age:.0f} yrs ({group})"
        draw.text((x1, max(y1 - 20, 0)), label, fill=(0, 200, 100))
    return image


if not Path(WEIGHTS_PATH).exists():
    st.warning(
        "No trained model found at `weights/best_model.pth`. "
        "Train the model first with `python src/train.py`."
    )
else:
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        predictor = load_predictor()

        with st.spinner("Detecting faces and estimating ages..."):
            results = predictor.predict_pil(image)

        if not results:
            st.warning("No faces detected. Try a clearer, front-facing photo.")
        else:
            annotated = annotate_pil(image.copy(), results)
            st.image(annotated, use_container_width=True)

            st.subheader(f"Found {len(results)} face(s)")
            for i, (face, age, group) in enumerate(results, 1):
                st.write(f"**Face {i}:** ~{age:.0f} years old — age group *{group}*")
