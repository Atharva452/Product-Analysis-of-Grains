""" Grain Diameter (YOLO + SAM) """

import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
import math

# ---------------------- Constants ----------------------
# mm per pixel (based on your calibration)
MM_PER_PIXEL = 0.05  
MM_PER_PIXEL_SQUARED = MM_PER_PIXEL * MM_PER_PIXEL

# ---------------------- Load Models ----------------------
yolo_model = YOLO(r"A:\best 80 .pt")

sam_checkpoint = r"A:\toor_daal_total_count_best (1).pt"
sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
sam.to(device="cuda" if torch.cuda.is_available() else "cpu")
predictor = SamPredictor(sam)

# ---------------------- Streamlit UI ----------------------
st.title("🟡 YOLO + SAM Grain Diameter Measurement (Toor Daal)")

image_file = st.file_uploader("UPLOAD IMAGE", type=['png', 'jpg', 'jpeg'])

if image_file:
    image = Image.open(image_file).convert("RGB")
    image_np = np.array(image)

    conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.85, 0.01)

    # ---------------------- YOLO Detection ----------------------
    results = yolo_model.predict(source=image_np, conf=conf_threshold, save=False)
    detections = results[0]
    boxes = detections.boxes.xyxy.cpu().numpy().astype(int)

    st.write(f"🔹 YOLO Detected Grains: {len(boxes)}")

    # ---------------------- SAM Segmentation ----------------------
    predictor.set_image(image_np)
    mask_overlay = image_np.copy()

    grain_diameters_mm = []  # store diameters (mm)

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box

        masks, scores, _ = predictor.predict(
            box=np.array([x1, y1, x2, y2]),
            multimask_output=False
        )

        mask = masks[0]
        mask_area_px = np.sum(mask)

        # Skip invalid masks
        if mask_area_px < 200 or mask_area_px > 0.5 * (image_np.shape[0] * image_np.shape[1]):
            continue

        # ---------------------- Diameter Calculation ----------------------
        diameter_px = math.sqrt((4 * mask_area_px) / math.pi)
        diameter_mm = diameter_px * MM_PER_PIXEL

        grain_diameters_mm.append(diameter_mm)

        # ---------------------- Visualization ----------------------
        color = np.random.randint(0, 255, size=3).tolist()
        mask_overlay[mask] = cv2.addWeighted(
            mask_overlay[mask], 0.5, np.full_like(mask_overlay[mask], color), 0.5, 0
        )

    # ---------------------- Display Results ----------------------
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded Image")
    with col2:
        st.image(mask_overlay, caption="YOLO + SAM Segmentation Output")

    # ---------------------- Diameter Reporting ----------------------
    if len(grain_diameters_mm) > 0:

        st.success(f"✅ Valid Segmented Grains: {len(grain_diameters_mm)}")

        # Average diameter
        avg_diameter = np.mean(grain_diameters_mm)
        st.write(f"📐 *Average Grain Diameter:* {avg_diameter:.2f} mm")

        # ---------------------- Category Classification ----------------------
        total = len(grain_diameters_mm)

        less_2 = sum(d < 2 for d in grain_diameters_mm)
        between_2_3 = sum(2 <= d < 3 for d in grain_diameters_mm)
        between_3_5 = sum(3 <= d <= 5 for d in grain_diameters_mm)
        greater_5 = sum(d > 5 for d in grain_diameters_mm)

        pct_less_2 = (less_2 / total) * 100
        pct_2_3 = (between_2_3 / total) * 100
        pct_3_5 = (between_3_5 / total) * 100
        pct_greater_5 = (greater_5 / total) * 100

        st.subheader("📊 Grain Diameter Distribution")

        st.write(f"🔸 *< 2 mm:* {pct_less_2:.2f}%  ({less_2} grains)")
        st.write(f"🔹 *2 - 3 mm:* {pct_2_3:.2f}%  ({between_2_3} grains)")
        st.write(f"🔸 *3 - 5 mm:* {pct_3_5:.2f}%  ({between_3_5} grains)")
        st.write(f"🔹 *> 5 mm:* {pct_greater_5:.2f}%  ({greater_5} grains)")

    else:
        st.warning("No valid grain masks found. Try adjusting confidence or mask filter size.")

    # ---------------------- Save Output ----------------------
    save_option = st.checkbox("Save Segmentation Output")
    if save_option:
        output_path = "grain_diameter_segmentation.png"
        cv2.imwrite(output_path, cv2.cvtColor(mask_overlay, cv2.COLOR_RGB2BGR))
        st.success(f"💾 Saved as {output_path}")