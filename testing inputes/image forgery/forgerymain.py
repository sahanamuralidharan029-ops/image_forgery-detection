import streamlit as st
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models

# Load Pretrained Model (Example: ResNet for Feature Extraction)
model = models.resnet50(pretrained=True)
model.fc = torch.nn.Linear(model.fc.in_features, 2)  # Binary Classification: Genuine or Forged
model.load_state_dict(torch.load("forgery_detection_model.pth", map_location=torch.device('cpu')))
model.eval()

# Image Preprocessing Function
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image).unsqueeze(0)

# Function for Prediction
def predict_forgery(image):
    image_tensor = preprocess_image(image)
    with torch.no_grad():
        output = model(image_tensor)
        _, predicted = torch.max(output, 1)
    return "Genuine" if predicted.item() == 1 else "Forged"

# Streamlit UI
st.title("Digital Image Forgery Detection")
st.write("Upload an image to detect forgery.")

# Upload Image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    st.write("Processing...")
    
    # Perform Prediction
    result = predict_forgery(image)
    st.write(f"Result: **{result}**")
