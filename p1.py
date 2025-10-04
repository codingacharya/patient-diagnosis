import streamlit as st
import pandas as pd
import json
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# Load Pretrained Model (DenseNet-121 as CheXNet demo)
# ------------------------------
@st.cache_resource
def load_model():
    model = models.densenet121(weights="IMAGENET1K_V1")
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, 14)
    model.eval()
    return model

model = load_model()

# Chest X-ray disease labels
disease_classes = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
]

# ------------------------------
# Image Preprocessing
# ------------------------------
def preprocess_image(img):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return transform(img).unsqueeze(0)

# ------------------------------
# Run AI on medical image
# ------------------------------
def analyze_image(img):
    input_tensor = preprocess_image(img)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.sigmoid(outputs)[0].numpy()

    findings = []
    for i, prob in enumerate(probs):
        if prob > 0.5:
            findings.append(f"{disease_classes[i]} (p={prob:.2f})")

    if not findings:
        findings = ["No major abnormality detected (low confidence)"]

    return findings

# ------------------------------
# Multimodal Diagnosis
# ------------------------------
def multimodal_diagnosis(history, labs, findings):
    if any("Pneumonia" in f or "Consolidation" in f for f in findings):
        diagnosis = "Likely Pneumonia"
        recommendation = "Order sputum culture, start antibiotics."
    elif "chest pain" in history.lower() and labs.get("Troponin", 0) > 0.5:
        diagnosis = "Possible Myocardial Infarction"
        recommendation = "Urgent cardiology consult, ECG monitoring."
    elif any("Mass" in f for f in findings):
        diagnosis = "Possible Lung Mass"
        recommendation = "Recommend CT chest + biopsy."
    else:
        diagnosis = "Unclear – further tests needed"
        recommendation = "Consult specialist."

    explanation = f"AI detected findings {findings} + history/labs suggest {diagnosis}."
    return diagnosis, recommendation, explanation

# ------------------------------
# Visualization functions
# ------------------------------
def show_statistics(df):
    st.subheader("📊 Patient Statistics & Visualizations")

    # Age distribution
    if "age" in df.columns:
        st.markdown("**Age Distribution**")
        fig, ax = plt.subplots()
        df["age"].hist(bins=10, ax=ax, color="skyblue", edgecolor="black")
        ax.set_xlabel("Age")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    # Lab values summary
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    if len(numeric_cols) > 0:
        st.markdown("**Summary of Numeric Lab Values**")
        st.dataframe(df[numeric_cols].describe())

        st.markdown("**Correlation Heatmap (Labs)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    # Diagnosis counts if available
    if "diagnosis" in df.columns:
        st.markdown("**Diagnosis Distribution**")
        fig, ax = plt.subplots()
        df["diagnosis"].value_counts().plot(kind="bar", color="orange", ax=ax)
        st.pyplot(fig)

# ------------------------------
# Streamlit UI
# ------------------------------
st.title("🩺 Multimodal Medical Diagnosis System")
st.markdown("Upload patient data (CSV/JSON) and medical images for AI-assisted diagnosis with statistics.")

uploaded_file = st.file_uploader("Upload Patient Data (CSV/JSON)", type=["csv", "json"])
patient_data = None

if uploaded_file:
    try:
        if uploaded_file.name.endswith(".csv"):
            patient_data = pd.read_csv(uploaded_file)
            st.dataframe(patient_data.head())
            show_statistics(patient_data)

        elif uploaded_file.name.endswith(".json"):
            patient_data = json.load(uploaded_file)
            st.json(patient_data)

            # Convert to DataFrame for visualization
            if isinstance(patient_data, list):
                df = pd.DataFrame(patient_data)
                show_statistics(df)

    except Exception as e:
        st.error(f"Error reading patient file: {e}")

uploaded_image = st.file_uploader("Upload Medical Image (X-ray/CT)", type=["png", "jpg", "jpeg"])
findings = []
if uploaded_image:
    try:
        img = Image.open(uploaded_image).convert("RGB")
        st.image(img, caption="Uploaded Medical Image", use_column_width=True)
        findings = analyze_image(img)
        st.markdown("### 🔍 AI Image Findings")
        for f in findings:
            st.markdown(f"- {f}")
    except Exception as e:
        st.error(f"Error processing image: {e}")

if st.button("Run Diagnosis"):
    if patient_data is not None:
        if isinstance(patient_data, list):  # JSON list
            for patient in patient_data:
                st.subheader(f"Patient {patient['patient_id']}")
                history = patient["history"]
                labs = patient.get("labs", {})
                diagnosis, recommendation, explanation = multimodal_diagnosis(history, labs, findings)

                st.markdown(f"**History:** {history}")
                st.markdown(f"**Labs:** {labs}")
                st.markdown(f"**Diagnosis:** 🧾 {diagnosis}")
                st.markdown(f"**Recommendation:** 💡 {recommendation}")
                st.markdown(f"**Explanation:** {explanation}")

        elif isinstance(patient_data, pd.DataFrame):  # CSV file
            for i, row in patient_data.iterrows():
                st.subheader(f"Patient {row['patient_id']}")
                history = row["history"]
                labs = row.to_dict()
                diagnosis, recommendation, explanation = multimodal_diagnosis(history, labs, findings)

                st.markdown(f"**History:** {history}")
                st.markdown(f"**Labs:** {labs}")
                st.markdown(f"**Diagnosis:** 🧾 {diagnosis}")
                st.markdown(f"**Recommendation:** 💡 {recommendation}")
                st.markdown(f"**Explanation:** {explanation}")
    else:
        st.warning("Please upload patient data first.")
