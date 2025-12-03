# app.py
import streamlit as st
from PIL import Image
import os

from rag_engine import embed_query, retrieve_similar_cases, generate_report

import base64

def set_background(image_file):
    with open(image_file, "rb") as f:
        base64_image = base64.b64encode(f.read()).decode()

    css = f"""
    <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{base64_image}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# call background function
set_background("src/assets/wallpaper.jpg")


IMAGE_FOLDER = os.path.join("data", "images")

st.set_page_config(page_title="Medical AI RAG Demo", layout="wide")
st.title("Medical AI Assistant - RAG Demo")

# ------------------------------
# Sidebar / User Inputs
# ------------------------------
st.sidebar.header("Patient Details")
uploaded_file = st.sidebar.file_uploader("Upload Chest X-ray Image", type=["png", "jpg", "jpeg"])
age = st.sidebar.text_input("Age", "")
gender = st.sidebar.selectbox("Gender", ["unknown", "M", "F", "Other"])
symptoms = st.sidebar.text_area("Symptoms (comma-separated)")
query = st.sidebar.text_input("Medical Question", "")

generate_btn = st.sidebar.button("Generate Report")

# ------------------------------
# Main Logic
# ------------------------------
if generate_btn:
    if uploaded_file is None:
        st.warning("Please upload an X-ray image to proceed.")
    elif query.strip() == "":
        st.warning("Please enter your medical question.")
    else:
        # Show uploaded image
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded X-ray Image", use_column_width=True)

        # Default values
        age_val = age if age.strip() != "" else "unknown"
        gender_val = gender if gender.strip() != "" else "unknown"
        symptoms_val = symptoms if symptoms.strip() != "" else "none"

        # Embed query
        with st.spinner("Embedding query and searching similar cases..."):
            query_vec = embed_query(
                text=query,
                age=age_val,
                gender=gender_val,
                symptoms=symptoms_val,
                image_path=uploaded_file
            )

            # Retrieve similar cases
            results = retrieve_similar_cases(query_vec, k=5)

        # Display top retrieved cases
        st.subheader("Top Retrieved Cases")
        for r in results:
            st.markdown(
                f"**Labels:** {r['labels']}  |  **Age:** {r['age']}  |  **Gender:** {r['gender']}  |  **Similarity:** {r['similarity']:.4f}"
            )
            
            # Construct proper path: data/images/<filename>
            full_path = os.path.join(IMAGE_FOLDER, r["image"])

            if os.path.exists(full_path):
                try:
                    case_image = Image.open(full_path).convert("RGB")
                    st.image(case_image, width=300)
                except:
                    st.warning(f"❗ Could not load image file (corrupted): {full_path}")
            else:
                st.warning(f"❗ Image file not found: {full_path}")

        # Generate final report
        user_details = {
            "query": query,
            "age": age_val,
            "gender": gender_val,
            "symptoms": symptoms_val
        }

        with st.spinner("Generating medical report..."):
            report = generate_report(user_details, results)

        st.subheader("Medical Report")
        st.markdown(report, unsafe_allow_html=True)

