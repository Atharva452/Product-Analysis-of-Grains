import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor

# ---------------------- Load Models ----------------------
# Load YOLO segmentation model
yolo_model = YOLO(r"A:\toor_dal\8n(30_epochs)\weights\best.pt")

# Load SAM (Segment Anything) model from local path
sam_checkpoint = r"C:\Users\HP\Downloads\sam_vit_b_01ec64.pth"
sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
sam.to(device="cuda" if torch.cuda.is_available() else "cpu")
predictor = SamPredictor(sam)

# ---------------------- Streamlit UI ----------------------
st.title("🟣 YOLO + SAM Grain Segmentation and Count")

# Image upload
image_file = st.file_uploader("UPLOAD", type=['png', 'jpg', 'jpeg'])

if image_file:
    # Read and convert image
    image = Image.open(image_file).convert("RGB")
    image_np = np.array(image)

    # Confidence threshold slider
    conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.85, 0.01)

    # Run YOLO
    results = yolo_model.predict(source=image_np, conf=conf_threshold, save=False)
    detections = results[0]

    # Extract YOLO bounding boxes
    boxes = detections.boxes.xyxy.cpu().numpy().astype(int)
    st.write(f"🔹 Detected grains: {len(boxes)}")

    # Prepare SAM
    predictor.set_image(image_np)

    # Copy original image for mask overlay
    mask_overlay = image_np.copy()

    # ---------------------- SAM Segmentation Loop ----------------------
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box

        # Predict mask for each YOLO box
        masks, scores, _ = predictor.predict(
            box=np.array([x1, y1, x2, y2]),
            multimask_output=False
        )

        mask = masks[0]

        # Filter out too small or too large masks (background or noise)
        mask_area = np.sum(mask)
        if mask_area < 200 or mask_area > 0.5 * image_np.shape[0] * image_np.shape[1]:
            continue

        # Assign random color for each grain
        color = np.random.randint(0, 255, size=3).tolist()

        # Blend mask with color
        mask_overlay[mask] = cv2.addWeighted(
            mask_overlay[mask], 0.5, np.full_like(mask_overlay[mask], color), 0.5, 0
        )

    # Convert to RGB for Streamlit display
    mask_overlay_rgb = cv2.cvtColor(mask_overlay, cv2.COLOR_BGR2RGB)

    # ---------------------- Display Results ----------------------
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded Image")
    with col2:
        st.image(mask_overlay_rgb, caption="YOLO + SAM Segmentation Output")

    # Final grain count display
    st.success(f"✅ Total Grain Count: {len(boxes)}")

    # Optionally save the mask output
    save_option = st.checkbox("Save segmentation output")
    if save_option:
        output_path = "segmented_output.png"
        cv2.imwrite(output_path, cv2.cvtColor(mask_overlay_rgb, cv2.COLOR_RGB2BGR))
        st.success(f"💾 Segmentation saved as {output_path}")
