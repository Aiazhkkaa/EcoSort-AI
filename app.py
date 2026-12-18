import json
import os
from pathlib import Path
import warnings

from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.common import KEYS, NAMES, ROOT
from src.dataset import rgb_image
from src.inference import load_checkpoint, predict

st.set_page_config(page_title="EcoSort AI", page_icon="♻", layout="centered")
st.title("EcoSort AI")
st.write("Identify a waste material from a photo and check what your local recycling program may accept.")
upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "heic", "heif", "webp"])
checkpoint = Path(os.environ.get("ECOSORT_CHECKPOINT", ROOT / "checkpoints/selected.pt"))


@st.cache_resource
def load(path, modified):
    return load_checkpoint(Path(path))


image = None
if upload is not None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(upload) as original:
                image = rgb_image(original)
                preview = image.copy()
                preview.thumbnail((1200, 1200))
        st.image(preview, caption="Your photo", width="stretch")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError,
            Image.DecompressionBombWarning):
        st.error("This image could not be opened. Try a smaller JPEG, PNG, HEIC, or WebP file.")

if not checkpoint.is_file():
    st.info("The model has not been trained yet. You can preview a photo now.")
elif image is not None:
    try:
        model, metadata = load(str(checkpoint), checkpoint.stat().st_mtime_ns)
        probabilities = predict(model, image)
    except (OSError, ValueError, RuntimeError, KeyError):
        st.error("The model checkpoint could not be loaded.")
    else:
        label = max(range(4), key=lambda i: probabilities[i])
        confidence = probabilities[label]
        st.metric("Predicted material", NAMES[label], f"{confidence:.1%} confidence", delta_color="off")
        for name, probability in zip(NAMES, probabilities):
            st.progress(probability, text=f"{name} · {probability:.1%}")
        if confidence < metadata["threshold"]:
            st.warning("The model is uncertain. Please take another photo or check the waste category manually.")
        else:
            recommendations = json.loads((ROOT / "configs/recommendations.json").read_text())
            st.write(recommendations[KEYS[label]])

with st.expander("Supported materials and limitations"):
    st.write(", ".join(NAMES))
    st.write("Use one clearly visible item. The model was designed for four materials and can be confident about a wrong answer. "
             "It cannot identify hazardous waste or decide whether an item is accepted locally. Uploaded photos are kept in memory.")
