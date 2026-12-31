import streamlit as st
from PIL import Image
st.title("Handwritten digit Recognition")
uploaded = st.file_uploader(
    "Upload a photo of one digit",
    type=["png","jpg","jpeg"]
)

if uploaded is not None:
    image =Image.open(uploaded).convert("RGB")
    st.image(image,caption="Your photo")