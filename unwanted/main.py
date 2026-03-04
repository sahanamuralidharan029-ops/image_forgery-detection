import streamlit as st
from model import load_trained_model
from utils import preprocess_image
import numpy as np

st.title("Digital Image Forgery Detection using Deep Learning")

# Upload image
uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)
    st.write("Analyzing...")

    # Load model
    model = load_trained_model()

    # Preprocess and predict
    image = preprocess_image(uploaded_file)
    prediction = model.predict(image)

    # Show result
    if prediction[0][0] > 0.5:
        st.error("Forgery Detected!")
    else:
        st.success("No Forgery Detected.")