import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import json
import os

# Paths
MODEL_PATH = "efficientnet_b0.pt"
LABELS_PATH = "labels.json"

# ImageNet preprocessing
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@st.cache_resource
def load_model(model_path, num_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval().to(device)

    return model, device


@st.cache_resource
def load_class_labels(labels_path):
    with open(labels_path, "r") as f:
        return json.load(f)


def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    return transform(image.convert("RGB")).unsqueeze(0)


def predict(model, image_tensor, device, class_labels, top_k=3):
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        probs = F.softmax(model(image_tensor), dim=1)
        top_probs, top_indices = torch.topk(probs, top_k)

    top_probs = top_probs.cpu().numpy()[0]
    top_indices = top_indices.cpu().numpy()[0]

    predictions = [
        (class_labels[str(i)], float(p))
        for i, p in zip(top_indices, top_probs)
    ]

    return predictions[0][0], predictions[0][1], predictions


def main():
    st.set_page_config(
        page_title="Crop Disease Classifier",
        page_icon="🌿",
        layout="centered"
    )

    st.title("🌿 Crop Disease Classification")
    st.write(
        "Upload a plant leaf image to identify potential diseases "
        "using an EfficientNet-B0 model."
    )

    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found: `{MODEL_PATH}`")
        return

    if not os.path.exists(LABELS_PATH):
        st.error(f"Labels file not found: `{LABELS_PATH}`")
        return

    with st.spinner("Loading model..."):
        class_labels = load_class_labels(LABELS_PATH)
        model, device = load_model(MODEL_PATH, len(class_labels))

    st.success(f"Model loaded on {device.type.upper()}")

    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with col2:
            with st.spinner("Analyzing..."):
                image_tensor = preprocess_image(image)
                top_class, top_conf, top_preds = predict(
                    model, image_tensor, device, class_labels
                )

            st.subheader("Prediction")
            st.success(top_class)
            st.metric("Confidence", f"{top_conf * 100:.2f}%")

            st.subheader("Top 3 Predictions")
            for name, conf in top_preds:
                st.write(f"**{name}** — {conf * 100:.2f}%")
                st.progress(conf)


if __name__ == "__main__":
    main()
