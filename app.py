import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(page_title="Fruit Ripeness Classifier", layout="wide")
st.title("🍎 Fruit Ripeness Classifier")

MODEL_PATH = r"fruit_ripeness_cnn.pth"

# -------------------------------------------------
# CNN Architecture (MUST MATCH TRAINING MODEL)
# -------------------------------------------------
class FruitRipeCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(FruitRipeCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        # 🔥 NO AdaptiveAvgPool
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(9216, 128),   # 64 * 12 * 12
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)   # direct flatten
        x = self.classifier(x)
        return x


# -------------------------------------------------
# Load Model
# -------------------------------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found: {MODEL_PATH}")
        return None

    try:
        model = FruitRipeCNN(num_classes=3)
        checkpoint = torch.load(MODEL_PATH, map_location="cpu")

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        model.eval()
        st.success("✅ Model loaded successfully!")
        return model

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# -------------------------------------------------
# Image Preprocessing
# -------------------------------------------------
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image).unsqueeze(0)

# -------------------------------------------------
# Prediction Function
# -------------------------------------------------
def predict(model, image):
    with torch.no_grad():
        image_tensor = preprocess_image(image)
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    return predicted.item(), confidence.item(), probabilities

# -------------------------------------------------
# App Execution
# -------------------------------------------------
model = load_model()

if model:

    st.subheader("Upload an Image")
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file is not None:

        col1, col2 = st.columns(2)

        with col1:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_column_width=True)

        with col2:
            st.subheader("Prediction Results")

            predicted_class, confidence, probabilities = predict(model, image)

            class_names = {
                0: "Unripe",
                1: "Ripe",
                2: "Overripe"
            }

            predicted_label = class_names.get(predicted_class, "Unknown")

            st.metric("Predicted Class", predicted_label)
            st.metric("Confidence", f"{confidence * 100:.2f}%")

            st.subheader("Class Probabilities")

            for idx, class_name in class_names.items():
                if idx < len(probabilities[0]):
                    st.write(
                        f"{class_name}: {probabilities[0][idx] * 100:.2f}%"
                    )

else:
    st.error("❌ Failed to load the model. Check model file path.")