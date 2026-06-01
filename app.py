import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from models.classifier import BrainTumorModel
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from datetime import datetime

# -----------------------------
# PAGE SETUP
# -----------------------------
st.set_page_config(page_title="Brain Tumor Detection", layout="centered")

st.markdown(
    "<h1 style='text-align:center; color:#4CAF50;'>🧠 Brain Tumor Detection System</h1>",
    unsafe_allow_html=True
)

# -----------------------------
# LOAD MODEL
# -----------------------------
model = BrainTumorModel()
model.load_state_dict(torch.load("models/model.pth", map_location="cpu"))
model.eval()

# -----------------------------
# CLASS LABELS
# -----------------------------
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

# -----------------------------
# TRANSFORM
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# UPLOAD IMAGE
# -----------------------------
uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI Image", width=350)

    # Save image
    temp_path = "temp_image.jpg"
    image.save(temp_path)

    img = transform(image).unsqueeze(0)

    # -----------------------------
    # PREDICTION
    # -----------------------------
    with torch.no_grad():
        outputs = model(img)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]

    idx_notumor = classes.index("notumor")
    prob_notumor = probs[idx_notumor].item()

    tumor_probs = []
    tumor_labels = []

    for i, c in enumerate(classes):
        if c != "notumor":
            tumor_probs.append(probs[i].item())
            tumor_labels.append(c)

    max_tumor_prob = max(tumor_probs)
    tumor_pred = tumor_labels[tumor_probs.index(max_tumor_prob)]

    # Fix wrong "No Tumor"
    if prob_notumor > (max_tumor_prob + 0.30) and prob_notumor > 0.90:
        result = "No Tumor"
        confidence = prob_notumor * 100
    else:
        result = tumor_pred
        confidence = max_tumor_prob * 100

    # -----------------------------
    # DISPLAY
    # -----------------------------
    st.markdown("---")
    st.success(f"🧠 Prediction: {result}")
    st.info(f"📊 Confidence: {confidence:.2f}%")

    # -----------------------------
    # PDF REPORT
    # -----------------------------
    def generate_pdf():
        doc = SimpleDocTemplate("Brain_Tumor_Report.pdf")
        styles = getSampleStyleSheet()
        content = []

        # Title
        content.append(Paragraph(
            "<font size=20 color='darkblue'><b>🧠 AI Brain Tumor Analysis Report</b></font>",
            styles['Title']
        ))
        content.append(Spacer(1, 15))

        # Date Table
        date = datetime.now().strftime("%d-%m-%Y %H:%M")
        table = Table([["📅 Date & Time", date]], colWidths=[150, 250])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.whitesmoke),
            ('BOX', (0, 0), (-1, -1), 1, colors.black),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        content.append(table)
        content.append(Spacer(1, 15))

        # Image
        content.append(Paragraph("<font color='darkgreen'><b>🧾 MRI Scan</b></font>", styles['Heading2']))
        content.append(Spacer(1, 5))
        content.append(RLImage(temp_path, width=260, height=260))
        content.append(Spacer(1, 15))

        # Result Table
        result_table = Table([
            ["🧠 Prediction Result", result],
            ["📊 Confidence Level", f"{confidence:.2f}%"]
        ], colWidths=[180, 220])

        result_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('BACKGROUND', (0, 1), (-1, 1), colors.whitesmoke),
            ('BOX', (0, 0), (-1, -1), 1.5, colors.black),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ]))

        content.append(result_table)
        content.append(Spacer(1, 15))

        # Interpretation
        content.append(Paragraph("<font color='purple'><b>📄 Interpretation</b></font>", styles['Heading2']))
        if result == "No Tumor":
            interp = "No abnormal tumor patterns detected in the MRI scan."
        else:
            interp = f"The MRI scan shows features consistent with {result} tumor."
        content.append(Paragraph(interp, styles['Normal']))
        content.append(Spacer(1, 12))

        # Recommendation
        content.append(Paragraph("<font color='green'><b>💡 Recommendation</b></font>", styles['Heading2']))
        content.append(Paragraph(
            "Consult a neurologist or radiologist for further clinical evaluation.",
            styles['Normal']
        ))
        content.append(Spacer(1, 12))

        # -----------------------------
        # CLEAN DISCLAIMER
        # -----------------------------
        content.append(Paragraph(
            "<font color='red'><b>⚠️ Disclaimer</b></font>",
            styles['Heading2']
        ))
        content.append(Spacer(1, 5))
        content.append(Paragraph(
            "<font color='darkred'>"
            "This report is generated using Artificial Intelligence and is intended for informational purposes only. "
            "It should not be considered as a final medical diagnosis. "
            "Please consult a qualified medical professional for accurate diagnosis and treatment."
            "</font>",
            styles['Normal']
        ))

        doc.build(content)

    if st.button("📄 Generate Report"):
        generate_pdf()
        with open("Brain_Tumor_Report.pdf", "rb") as f:
            st.download_button("⬇️ Download Report", f, file_name="Brain_Tumor_Report.pdf")

    st.markdown(
        "<p style='color:gray;'>⚠️ AI-based system. Not a replacement for medical professionals.</p>",
        unsafe_allow_html=True
    )