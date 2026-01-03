import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import io
import csv
import pandas as pd
import torch

# ---------------------------------------------------------
# SAHI + YOLO Imports
# ---------------------------------------------------------
# 'UltralyticsDetectionModel' is the unified wrapper for YOLOv8/v11
try:
    from sahi import AutoDetectionModel
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.predict import get_sliced_prediction, get_prediction
    from sahi.utils.cv import visualize_object_predictions
except ImportError as e:
    st.error(f"Import Error: {e}")
    st.error("Please ensure you have installed the required packages: pip install -U sahi ultralytics")
    st.stop()

# ---------------------------------------------------------
# App Setup & Configuration
# ---------------------------------------------------------
st.set_page_config(page_title="Grain Counter (YOLOv8 + SAHI)", layout="wide")

# Auto-detect device
if torch.cuda.is_available():
    DEFAULT_DEVICE = "cuda:0"
    DEVICE_OPTIONS = ["cuda:0", "cpu"]
else:
    DEFAULT_DEVICE = "cpu"
    DEVICE_OPTIONS = ["cpu"]

st.title("Grain Counter — YOLOv8 + SAHI")
st.markdown(" Optimized for **small grain detection** using tiled inference.")

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.header("Model Configuration")
    
    # Fixed syntax from original snippet
    default_path = r"A:\Grain App best.pt files\toor_daal_total_count_best (1).pt"
    model_path = st.text_input("Path to YOLOv8 .pt model", value=default_path)
    
    device_choice = st.selectbox("Device", options=DEVICE_OPTIONS, index=0)

    st.markdown("---")
    st.markdown("### SAHI Slicing Parameters")
    st.caption("Smaller slices = better detection for tiny grains, but slower.")
    
    slice_size = st.number_input("Slice size (px)", min_value=128, max_value=2048, value=256, step=64)
    overlap_ratio = st.slider("Overlap ratio (%)", min_value=0, max_value=80, value=25, step=5) / 100.0
    
    st.markdown("---")
    st.markdown("### Thresholds")
    confidence_threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.01)
    postprocess_match_threshold = st.slider("NMS match threshold", 0.0, 1.0, 0.50, 0.01)
    
    mode = st.radio("Preset Mode", options=["Manual", "High Recall (Count everything)", "High Precision (Avoid errors)"])

    # Presets logic
    if mode == "High Recall (Count everything)":
        confidence_threshold = 0.15
        postprocess_match_threshold = 0.50
    elif mode == "High Precision (Avoid errors)":
        confidence_threshold = 0.45
        postprocess_match_threshold = 0.30

    show_raw_predictions = st.checkbox("Show raw prediction data", value=False)

st.markdown(f"**Status:** Running on `{device_choice}`")

# ---------------------------------------------------------
# Image Upload
# ---------------------------------------------------------
uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg", "bmp", "tiff"])

if not uploaded_file:
    st.info("👋 Upload an image to start counting.")
    st.stop()

# Save uploaded file to temp path for SAHI
with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
    img_pil = Image.open(uploaded_file).convert("RGB")
    img_pil.save(tmp.name)
    input_image_path = tmp.name

# Display Original
c1, c2 = st.columns(2)
with c1:
    st.image(img_pil, caption="Original Image", use_container_width=True)

# ---------------------------------------------------------
# Model Loading
# ---------------------------------------------------------
with st.spinner(f"Loading model from {os.path.basename(model_path)}..."):
    if not os.path.exists(model_path):
        st.error(f"❌ Model file not found at: {model_path}")
        os.unlink(input_image_path)
        st.stop()

    try:
        # Load model using SAHI wrapper
        detection_model = UltralyticsDetectionModel(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            device=device_choice,
            load_at_init=True 
        )
        
        # --- DIAGNOSTIC: Check Model Task ---
        # Ultralytics models store their task type (detect, segment, classify, obb)
        try:
            model_task = detection_model.model.task
            st.sidebar.success(f"Model Task Detected: `{model_task}`")
            
            # Validation
            if model_task not in ['detect', 'segment']:
                st.error(f"❌ Invalid Model Type: `{model_task}`")
                st.warning("""
                **Critical Issue:**
                This app uses SAHI for Object Detection, but your model appears to be a **Classifier** or **OBB** model.
                
                - If task is `classify`: This model cannot detect grain locations, only guess what the whole image is.
                - If task is `obb`: SAHI standard slicing currently supports standard boxes ('detect').
                
                **Please load a standard YOLOv8 Object Detection (.pt) model.**
                """)
                st.stop()
        except AttributeError:
            # Older versions might not have .task accessible immediately
            pass

    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

# ---------------------------------------------------------
# Inference (Sliced)
# ---------------------------------------------------------
status_text = st.empty()
status_text.info(f"⏳ Slicing image into {slice_size}x{slice_size} tiles and detecting...")

try:
    # Convert PIL to Numpy array explicitly for SAHI
    image_numpy = np.array(img_pil)

    result = get_sliced_prediction(
        image_numpy,
        detection_model,
        slice_height=slice_size,
        slice_width=slice_size,
        overlap_height_ratio=overlap_ratio,
        overlap_width_ratio=overlap_ratio,
        postprocess_type="NMS",
        postprocess_match_threshold=postprocess_match_threshold
    )
    status_text.success("✅ Detection Complete!")

except Exception as e:
    error_msg = str(e)
    # Detailed Error Handling
    if "'NoneType' object has no attribute 'data'" in error_msg:
        status_text.error("❌ Inference Error: Empty Result Structure")
        st.error(f"""
        **The model failed to return bounding boxes for a slice.**
        
        **Diagnosis:**
        1. **Model Mismatch:** You are likely using an OBB (Oriented Bounding Box) or Classification model. SAHI expects standard boxes.
           *Detected Task:* `{getattr(detection_model.model, 'task', 'unknown')}`
        2. **Version Bug:** Specific combinations of `sahi` and `ultralytics` can cause this when no objects are found in a slice.
        
        **Workaround:** Try standard inference below to verify the model works at all.
        """)
    else:
        status_text.error(f"Inference failed: {error_msg}")
    
    # FALLBACK: STANDARD INFERENCE
    st.markdown("### 🛠️ Troubleshooting")
    if st.button("Attempt Standard Inference (No Slicing)"):
        try:
            st.info("Running standard YOLOv8 inference on full image...")
            # Use SAHI's get_prediction for consistency
            result = get_prediction(image_numpy, detection_model)
            st.success("Standard inference worked! The issue is strictly with slicing logic or model type compatibility.")
        except Exception as standard_e:
            st.error(f"Standard inference also failed: {standard_e}")
            st.stop()
    else:
        st.stop()

# ---------------------------------------------------------
# Result Processing
# ---------------------------------------------------------
object_prediction_list = result.object_prediction_list
total_count = len(object_prediction_list)

# Data Extraction Helper
def process_predictions(predictions):
    data = []
    class_counts = {}
    
    for pred in predictions:
        # Extract Label
        label = pred.category.name if pred.category else "unknown"
        
        # Extract Score
        score = pred.score.value if hasattr(pred.score, "value") else pred.score
        
        # Extract BBox
        bbox = pred.bbox.to_xyxy() if hasattr(pred.bbox, "to_xyxy") else pred.bbox
        
        # Count
        class_counts[label] = class_counts.get(label, 0) + 1
        
        data.append({
            "Label": label,
            "Confidence": float(score),
            "x1": int(bbox[0]), "y1": int(bbox[1]), 
            "x2": int(bbox[2]), "y2": int(bbox[3])
        })
    return data, class_counts

data_rows, class_counts = process_predictions(object_prediction_list)

# ---------------------------------------------------------
# Visualization
# ---------------------------------------------------------
# Use SAHI's built-in visualizer
try:
    # visualize_object_predictions returns a Dictionary in newer versions ["image"] or numpy array in older
    vis_result = visualize_object_predictions(
        np.array(img_pil),
        object_prediction_list=object_prediction_list,
        rect_th=2,
        text_th=1,
        text_size=0.3
    )
    
    # Handle different SAHI version return types
    if isinstance(vis_result, dict) and "image" in vis_result:
        annotated_numpy = vis_result["image"]
    else:
        annotated_numpy = vis_result
        
except Exception as e:
    st.warning(f"SAHI Visualizer failed ({e}). Attempting manual fallback...")
    annotated_numpy = np.array(img_pil)
    for r in data_rows:
        cv2.rectangle(annotated_numpy, (r['x1'], r['y1']), (r['x2'], r['y2']), (0, 255, 0), 2)

# Display Result
with c2:
    st.image(annotated_numpy, caption=f"Detected: {total_count} Grains", use_container_width=True)

# ---------------------------------------------------------
# Metrics & Download
# ---------------------------------------------------------
st.divider()
m1, m2 = st.columns([1, 2])

with m1:
    st.metric("Total Count", total_count)
    if class_counts:
        st.markdown("### Class Breakdown")
        df_counts = pd.DataFrame(list(class_counts.items()), columns=["Class", "Count"])
        st.dataframe(df_counts, hide_index=True)

with m2:
    st.markdown("### Export Data")
    
    # CSV Download
    if data_rows:
        df = pd.DataFrame(data_rows)
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download CSV Report",
            csv,
            "grain_counts.csv",
            "text/csv",
            key='download-csv'
        )
        
        # Image Download
        # Convert RGB (Streamlit/PIL) back to BGR for OpenCV encoding if needed, 
        # but st.download_button handles bytes. simpler to save via PIL.
        result_img_pil = Image.fromarray(annotated_numpy)
        buf = io.BytesIO()
        result_img_pil.save(buf, format="JPEG")
        byte_im = buf.getvalue()
        
        st.download_button(
            "🖼️ Download Annotated Image",
            data=byte_im,
            file_name="annotated_grains.jpg",
            mime="image/jpeg"
        )

# Raw Data View
if show_raw_predictions and data_rows:
    st.subheader("Raw Prediction Data")
    st.dataframe(df)

# Cleanup
if os.path.exists(input_image_path):
    os.unlink(input_image_path)