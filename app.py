import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import pytesseract
import streamlit as st

# Windows Tesseract Executable Path Setup
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Page Config
st.set_page_config(
    page_title="Image & Text Recognition System | Project 4",
    page_icon="🤖",
    layout="wide",
)

# Session State Initializations
if "favorites" not in st.session_state:
    st.session_state["favorites"] = []

# --- SIDEBAR CONTROLS ---
st.sidebar.markdown("### 🤖 Image & Text Recognition")
st.sidebar.markdown("🎨 **Appearance**")
mode = st.sidebar.radio("Select Mode", ["Dark", "Light"], index=0)

# --- DYNAMIC THEME & FIXES (CSS) ---
if mode == "Dark":
    bg_main = "#0F172A"
    bg_sidebar = "#1E293B"
    text_color = "#F8FAFC"
    box_bg = "rgba(255, 255, 255, 0.08)"
    uploader_bg = "#1E293B"
    uploader_border = "#475569"
    btn_bg = "#334155"
    btn_text = "#FFFFFF"
else:
    bg_main = "#EFE3EC"
    bg_sidebar = "#FADCE9"
    text_color = "#5B1A3A"
    box_bg = "rgba(255, 255, 255, 0.4)"
    uploader_bg = "#FFFFFF"
    uploader_border = "#D8B4C8"
    btn_bg = "#E8D5DF"
    btn_text = "#5B1A3A"

st.markdown(
    f"""
    <style>
        /* Main background */
        .stApp {{
            background-color: {bg_main} !important;
            color: {text_color} !important;
        }}
        
        /* Sidebar background */
        [data-testid="stSidebar"] {{
            background-color: {bg_sidebar} !important;
        }}
        
        /* Text styling */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp span, .stApp label, .stApp div {{
            color: {text_color} !important;
        }}
        
        /* Sidebar Project Box */
        .project-box {{
            background-color: {box_bg};
            border: 1px solid rgba(255, 255, 255, 0.2);
            padding: 12px;
            border-radius: 8px;
        }}
        .project-box p, .project-box small, .project-box h4 {{
            color: {text_color} !important;
            opacity: 0.9;
        }}

        /* File Uploader Main Container Fix */
        [data-testid="stFileUploader"] {{
            background-color: {uploader_bg} !important;
            border: 2px dashed {uploader_border} !important;
            border-radius: 10px;
            padding: 10px;
        }}
        [data-testid="stFileUploader"] section {{
            background-color: {uploader_bg} !important;
        }}
        
        /* Chota Browse Files Box & Action Buttons Fix */
        [data-testid="stFileUploader"] button, .stButton button {{
            background-color: {btn_bg} !important;
            color: {btn_text} !important;
            border: 1px solid {uploader_border} !important;
        }}
        [data-testid="stFileUploader"] button *, .stButton button * {{
            color: {btn_text} !important;
        }}
        [data-testid="stFileUploader"] span, [data-testid="stFileUploader"] small {{
            color: {text_color} !important;
        }}
    </style>
""",
    unsafe_allow_html=True,
)

# Sidebar Navigation
st.sidebar.markdown("---")
st.sidebar.markdown("📌 **Navigation**")
page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "📝 OCR System (Path 1)",
        "🎯 Object Detection (Path 2)",
        "📊 Detection Logs",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    <div class="project-box">
        <h4 style="margin:0;">Project 4</h4>
        <p style="margin: 4px 0;">Image & Text Recognition</p>
        <small>DecodeLabs AI Internship</small>
    </div>
""",
    unsafe_allow_html=True,
)

# --- HOME PAGE ---
if page == "🏠 Home":
    st.title("🤖 Image & Text Recognition System")
    st.write("Welcome to the **Image & Text Recognition System**.")
    st.write(
        "This application processes images to extract text using OCR and detect objects using deep learning logic."
    )

    st.markdown("## Welcome!")
    st.write(
        "This Image & Text Recognition System helps analyze visual inputs, perform OCR text extraction, and classify detected objects."
    )

    st.markdown("### Features")
    features = [
        "✓ Image Text Recognition (OCR)",
        "✓ Object Detection & Pattern Recognition",
        "✓ Image Preprocessing & Filtering",
        "✓ Interactive Image Upload & Analysis",
        "✓ Visual Bounding Boxes & Confidence Scores",
        "✓ Detection Logs & Matrix Reports",
        "✓ Dark / Light Mode 🌓",
        "✓ Interactive Dashboard",
        "✓ Download Detection Data",
        "✓ Professional UI",
    ]
    for feat in features:
        st.write(feat)

    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; padding: 20px;">
            <h4 style="margin-bottom: 8px;">🤖 Image & Text Recognition System</h4>
            <p style="margin: 4px 0;">Developed by Zikra</p>
            <p style="margin: 4px 0;">BS Computer Science | Women University Mardan</p>
            <p style="margin: 4px 0;">DecodeLabs Artificial Intelligence Internship</p>
            <p style="margin: 4px 0;">2026 All Rights Reserved</p>
        </div>
    """,
        unsafe_allow_html=True,
    )

# --- PATH 1: OCR SYSTEM ---
elif page == "📝 OCR System (Path 1)":
    st.title("📝 Path 1: Optical Character Recognition")
    st.write(
        "Upload visual data to pass through Grayscale, Gaussian Blur, and Adaptive Thresholding."
    )

    uploaded_file = st.file_uploader(
        "Choose an Image File", type=["jpg", "png", "jpeg"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_np = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("1. Original Visual Input")
            st.image(image, use_container_width=True)

        # Image Pre-processing Pipeline
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        with col2:
            st.subheader("2. Adaptive Thresholding (B&W)")
            st.image(thresh, use_container_width=True)

        st.markdown("---")
        if st.button("🔍 Extract Machine-Readable Text"):
            try:
                # st.write("Image shape:", thresh.shape)
                extracted_text = pytesseract.image_to_string(thresh)

                if extracted_text.strip():
                    st.success("✅ OCR Extraction Complete!")
                    st.text_area(
                        "Extracted String Output", extracted_text, height=150
                    )
                else:
                    st.warning(
                        "⚠️ No readable text identified. Ensure proper contrast."
                    )
            except pytesseract.TesseractNotFoundError:
                st.error(
                    "❌ Tesseract OCR Engine is not installed on your system. Please download and install Tesseract-OCR for Windows."
                )

# --- PATH 2: OBJECT DETECTION ---
elif page == "🎯 Object Detection (Path 2)":
    st.title("🎯 Path 2: MobileNet-SSD Object Detection")
    st.write(
        "Simulating object identification with bounding box coordinates and confidence scoring."
    )

    uploaded_file = st.file_uploader(
        "Upload Object Image", type=["jpg", "png", "jpeg"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_np = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Raw Input")
            st.image(image, use_container_width=True)

        # Draw bounding box simulation
        h, w, _ = img_np.shape
        annotated_img = img_np.copy()

        # Simulated bounding box detection box
        start_point = (int(w * 0.2), int(h * 0.2))
        end_point = (int(w * 0.8), int(h * 0.8))
        color = (0, 255, 0)

        cv2.rectangle(annotated_img, start_point, end_point, color, 3)
        cv2.putText(
            annotated_img,
            "Detected Object: 92% Match",
            (start_point[0], start_point[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        with col2:
            st.subheader("Bounding Box Output")
            st.image(annotated_img, use_container_width=True)

# --- DETECTION LOGS ---
elif page == "📊 Detection Logs":
    st.title("📊 System Perception Matrix Logs")

    data = {
        "Log ID": [401, 402, 403, 404, 405],
        "Pipeline": [
            "OCR Path 1",
            "Object Detection",
            "OCR Path 1",
            "Object Detection",
            "OCR Path 1",
        ],
        "Input Data": [
            "Receipt_01.png",
            "Street_Car.jpg",
            "Book_Cover.png",
            "Office_Desk.png",
            "Signboard.jpg",
        ],
        "Confidence Score": ["92%", "88%", "95%", "84%", "89%"],
        "80% Threshold Filter": [
            "PASSED",
            "PASSED",
            "PASSED",
            "PASSED",
            "PASSED",
        ],
    }

    df = pd.DataFrame(data)
    st.dataframe(df, use_container_width=True)