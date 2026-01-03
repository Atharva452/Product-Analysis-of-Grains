import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

# ---------------------------
# Load corrected models
# ---------------------------
# Matured = detection model
mature_model = YOLO(r"A:\Grain App best.pt files\toor_daal_marturity_best.pt")

# Immatured = segmentation model
immature_model = YOLO(r"A:\runs\segment\train\weights\best.pt")

st.title("Grain Maturity Detection (Matured + Immatured)")

uploaded = st.file_uploader("Upload Image", type=['jpg', 'png', 'jpeg'])

if uploaded:
    img_pil = Image.open(uploaded)
    img_np = np.array(img_pil)

    # -----------------------------
    # 1️⃣ Detect Matured (Detection)
    # -----------------------------
    matured_results = mature_model.predict(img_np, conf=0.40)
    matured_boxes = []

    if matured_results[0].boxes is not None:
        matured_boxes = matured_results[0].boxes.xyxy.cpu().numpy()

    matured_count = len(matured_boxes)

    # -----------------------------
    # 2️⃣ Detect Immatured (Segmentation)
    # -----------------------------
    immature_results = immature_model.predict(img_np, conf=0.40)
    immature_boxes = []
    immature_masks = []

    if immature_results[0].masks is not None:
        immature_masks = immature_results[0].masks.data.cpu().numpy()
        immature_boxes = immature_results[0].boxes.xyxy.cpu().numpy()

    immature_count = len(immature_boxes)

    # -----------------------------
    # 3️⃣ Draw results
    # -----------------------------
    output = img_np.copy()

    # Draw matured (RED bounding boxes)
    for box in matured_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green for matured

    # Draw immatured segmentation masks (RED)
    for mask in immature_masks:
        colored_mask = np.zeros_like(output)
        colored_mask[mask.astype(bool)] = (255, 0, 0)  # Red mask
        output = cv2.addWeighted(output, 1, colored_mask, 0.45, 0)

    # Draw immatured bounding boxes (optional)
    for box in immature_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # -----------------------------
    # 4️⃣ Display counts
    # -----------------------------
    total = matured_count + immature_count

    col1, col2 = st.columns(2)

    with col1:
        st.image(output, caption="Detected Matured & Immatured Grains", use_column_width=True)

    with col2:
        st.subheader("Detection Summary")
        st.write(f"🟩 **Matured grains detected:** {matured_count}")
        st.write(f"🟥 **Immatured grains detected:** {immature_count}")
        st.write("---")
        st.write(f"🔢 **Total grains:** {total}")

        if total > 0:
            matured_percent = (matured_count / total) * 100
            immature_percent = (immature_count / total) * 100
            st.write(f"🟩 Matured Percentage: **{matured_percent:.2f}%**")
            st.write(f"🟥 Immatured Percentage: **{immature_percent:.2f}%**")
