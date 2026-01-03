import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import tempfile
import os

st.title("🌾 Grain Segmentation and Counting (YOLOv8)")

# Load YOLOv8 segmentation model
model_path = r"A:\toor_dal\8s(85_epochs)\8s(85_epochs)\weights\best.pt"  # 🔹 change this to your model path
model = YOLO(model_path)

# Upload image
uploaded_file = st.file_uploader("📤 Upload a grain image (JPG or PNG):", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save uploaded file using mkstemp (Windows safe)
    suffix = os.path.splitext(uploaded_file.name)[1]
    fd, temp_path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, 'wb') as tmp:
        tmp.write(uploaded_file.read())

    # Read and display original image
    image = cv2.imread(temp_path)
    if image is None:
        st.error("⚠️ Unable to read the uploaded image. Please try another JPG/PNG file.")
    else:
        st.image(image[:, :, ::-1], caption="Uploaded Image", use_column_width=True)

        # Run YOLOv8 segmentation
        results = model.predict(source=temp_path, conf=0.8)

        # Create a white background
        white_bg = np.ones_like(image) * 255
        grain_count = 0

        for r in results:
            if r.masks is not None:
                for mask in r.masks.data:
                    grain_count += 1
                    m = mask.cpu().numpy()
                    m = cv2.resize(m, (image.shape[1], image.shape[0]))
                    m = (m > 0.5).astype(np.uint8)
                    color = (255, 0, 0)  # blue
                    white_bg[m == 1] = color

        # Add text for grain count
        cv2.putText(white_bg, f"Total Grains: {grain_count}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)

        # Convert BGR → RGB
        white_bg_rgb = cv2.cvtColor(white_bg, cv2.COLOR_BGR2RGB)

        # Display result
        st.image(white_bg_rgb, caption=f"Detected Grains (Total: {grain_count})", use_column_width=True)

        # Download button
        _, buffer = cv2.imencode(".jpg", white_bg)
        st.download_button("⬇️ Download Result", buffer.tobytes(), "grains_segmented.jpg", "image/jpeg")

        # Clean up
        os.remove(temp_path)
