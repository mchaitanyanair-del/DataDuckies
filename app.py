import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageChops, ImageEnhance
import streamlit as st

# 1. Custom ELA Transform Function
def generate_ela(img, quality=90):
    temp_filename = 'temp_ela_app.jpg'
    img = img.convert('RGB')
    img.save(temp_filename, 'JPEG', quality=quality)
    temp_img = Image.open(temp_filename)
    
    ela_img = ImageChops.difference(img, temp_img)
    extrema = ela_img.getextrema()
    max_diff = max([ex[1] for ex in extrema]) or 1
    scale = 255.0 / max_diff
    ela_img = ImageEnhance.Brightness(ela_img).enhance(scale)
    
    if os.path.exists(temp_filename):
        os.remove(temp_filename)
        
    return ela_img

# 2. Load PyTorch Model
@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 2)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'dharani_forgery_model.pth')
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    return model, device

# 3. Streamlit UI Design
st.set_page_config(page_title="Document Forgery Detector", layout="wide")

st.title("📜 Document Forgery Detector")
st.write("Upload a scanned document (Pattadar Passbook, ROR-1B, or EC) to verify its authenticity.")

uploaded_file = st.file_uploader("Choose an image document...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open uploaded image
    raw_image = Image.open(uploaded_file).convert('RGB')
    ela_image = generate_ela(raw_image)

    # UI Columns for Input vs ELA Heatmap
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Uploaded Document")
        st.image(raw_image, use_container_width=True)

    with col2:
        st.subheader("Error Level Analysis (ELA)")
        st.image(ela_image, use_container_width=True, caption="Highlights visual noise & re-compression artifacts")

    # Perform Inference
    model, device = load_model()
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(ela_image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)

    result = "AUTHENTIC" if predicted_class.item() == 0 else "FORGED"
    score = confidence.item() * 100

    st.markdown("---")
    st.subheader("Verification Analysis Result")
    
    if result == "AUTHENTIC":
        st.success(f"**Result:** {result} (Confidence: {score:.2f}%)")
    else:
        st.error(f"**Result:** {result} (Confidence: {score:.2f}%)")
        st.warning("⚠️ Pixel artifacts and compression anomalies detected. Possible document tampering present.")
