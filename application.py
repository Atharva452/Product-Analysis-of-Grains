import streamlit as st
import os
import tempfile
import json
from PIL import Image

# --- IMPORT DETECTION LOGIC ---
try:
    from detection_stage import run_detection
    Image.MAX_IMAGE_PIXELS = None
except ImportError:
    st.error("Could not find 'detection_stage.py'. Ensure it is in the same folder.")
    st.stop()

# --- ACCURACY METRICS FUNCTIONS ---
def calculate_iou(boxA, boxB):
    # Determine the coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # Compute the area of intersection
    interArea = max(0, xB - xA) * max(0, yB - yA)

    # Compute the area of both rectangles
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    # Compute IoU
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def calculate_f1(predictions, ground_truths, iou_threshold=0.5):
    """
    Compares detected boxes against ground truth boxes.
    """
    if not ground_truths:
        return 0.0, 0.0, 0.0 # No GT provided for this file

    true_positives = 0
    false_positives = 0
    matched_gt_indices = set()

    # Loop through all predicted boxes
    for pred in predictions:
        pred_box = pred['bbox']
        best_iou = 0
        best_gt_idx = -1

        # Find the best matching ground truth box
        for i, gt in enumerate(ground_truths):
            gt_box = gt['bbox']
            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = i

        # If overlap is good enough (> 0.5) and this GT hasn't been matched yet
        if best_iou >= iou_threshold and best_gt_idx not in matched_gt_indices:
            true_positives += 1
            matched_gt_indices.add(best_gt_idx)
        else:
            false_positives += 1

    # False Negatives = GT boxes we missed completely
    false_negatives = len(ground_truths) - len(matched_gt_indices)

    # Calculate Metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    
    f1 = 0
    if (precision + recall) > 0:
        f1 = 2 * (precision * recall) / (precision + recall)

    return precision, recall, f1

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Layout Analysis Test Bench", layout="wide")
st.title("📰 Newspaper Layout Analysis Testing + Accuracy")
st.markdown("Upload multiple **PDFs** or **Images** to batch test logic and calculate F1 scores.")

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("⚙️ Model Settings")
    upsample_val = st.slider("Upsample (Zoom)", 1, 4, 1, help="1 for Images, 3 for PDFs.")
    min_conf = st.slider("Min Confidence Threshold", 0.0, 1.0, 0.3)
    
    st.markdown("---")
    st.header("📝 Ground Truth (For Accuracy)")
    st.info("To see F1/Accuracy scores, upload a JSON file containing the 'Correct' boxes.")
    gt_file = st.file_uploader("Upload Ground Truth JSON", type=['json'])

# --- FILE UPLOADER ---
uploaded_files = st.file_uploader("Drag and drop images/PDFs here", type=['pdf', 'jpg', 'jpeg', 'png'], accept_multiple_files=True)

# --- LOAD GROUND TRUTH ---
gt_data = {}
if gt_file:
    try:
        raw_gt = json.load(gt_file)
        # Assuming the JSON might be a list of results or a dict
        # We try to organize it by filename for easy lookup
        if isinstance(raw_gt, list):
            # If it's a list (like from batch processing), map by 'source_pdf' or filename
            for item in raw_gt:
                fname = os.path.basename(item.get("source_pdf", ""))
                gt_data[fname] = item.get("detections", [])
        elif isinstance(raw_gt, dict):
             # If it's a direct mapping
             gt_data = raw_gt
        st.sidebar.success(f"✅ Loaded GT for {len(gt_data)} files")
    except Exception as e:
        st.sidebar.error(f"Error loading JSON: {e}")

# --- MAIN PROCESSING LOOP ---
if uploaded_files:
    temp_output_dir = "./streamlit_temp_output"
    os.makedirs(temp_output_dir, exist_ok=True)
    tabs = st.tabs([f.name for f in uploaded_files])

    for i, uploaded_file in enumerate(uploaded_files):
        with tabs[i]:
            col1, col2 = st.columns([1, 1])
            
            # Save Temp File
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_file.getbuffer())
                temp_file_path = tmp_file.name

            try:
                # 1. RUN DETECTION
                with st.spinner(f"Analyzing {uploaded_file.name}..."):
                    payload, visual_img_path = run_detection(
                        pdf_path=temp_file_path,
                        page_no=0,
                        upsample=upsample_val,
                        min_confidence=min_conf,
                        output_dir=temp_output_dir
                    )
                
                # 2. CALCULATE ACCURACY (If GT exists)
                predictions = payload.get("detections", [])
                filename_key = uploaded_file.name
                
                # Try to find matching GT
                current_gt = gt_data.get(filename_key, [])
                
                has_gt = len(current_gt) > 0
                precision, recall, f1 = 0, 0, 0
                
                if has_gt:
                    precision, recall, f1 = calculate_f1(predictions, current_gt)

                # 3. DISPLAY VISUALS
                with col1:
                    st.subheader("Visual Output")
                    st.image(visual_img_path, caption=f"Result: {uploaded_file.name}", use_container_width=True)

                # 4. DISPLAY METRICS & DATA
                with col2:
                    st.subheader("📊 Accuracy Metrics")
                    if has_gt:
                        m1, m2, m3 = st.columns(3)
                        m1.metric("F1 Score", f"{f1:.2%}", help="Harmonic mean of Precision and Recall")
                        m2.metric("Precision", f"{precision:.2%}", help="How many detected boxes were actually correct?")
                        m3.metric("Recall", f"{recall:.2%}", help="How many correct boxes did we find?")
                        
                        if f1 < 0.5:
                            st.warning("Low accuracy detected. Check if the ad filters are too aggressive.")
                        else:
                            st.success("Good accuracy!")
                    else:
                        st.warning("⚠️ No Ground Truth found for this file. Upload a JSON to see accuracy scores.")

                    st.markdown("---")
                    st.subheader("Detection Details")
                    st.text(f"Detected {len(predictions)} boxes")
                    
                    with st.expander("📂 View Raw JSON"):
                        st.json(payload)

            except Exception as e:
                st.error(f"Error: {str(e)}")
            finally:
                if os.path.exists(temp_file_path):
                    os.remove(temp_file_path)