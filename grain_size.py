import cv2
import numpy as np
from ultralytics import YOLO  # <--- This import is essential

def process_grain_image(image_path, model_path='best.pt'):
    # --- FIX FOR YOUR ERROR IS HERE ---
    # We must wrap the string in YOLO() to create the object
    print(f"Loading model from: {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print("Model loaded. Starting prediction...")

    # --- INFERENCE ---
    # conf=0.25: Filter out weak detections
    # iou=0.5:   Non-Maximum Suppression (prevents overlapping boxes)
    results = model.predict(source=image_path, conf=0.25, iou=0.5)

    # Load original image for drawing
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image {image_path}")
        return

    h_img, w_img, _ = img.shape
    
    # Counters
    count_red = 0    # < 2 mm
    count_yellow = 0 # 2-4 mm
    count_green = 0  # > 4 mm

    # --- CALIBRATION ---
    # IMPORTANT: Change this value! 
    # How many pixels represent 1 mm in your image?
    pixels_per_mm = 12.0 

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Get integer coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # --- FILTER 1: REMOVE EDGE ARTIFACTS ---
            # Remove boxes touching the image border
            margin = 5
            if x1 < margin or y1 < margin or x2 > w_img - margin or y2 > h_img - margin:
                continue

            # --- FILTER 2: REMOVE EMPTY BOXES (Brightness Check) ---
            # Extract the specific grain area (ROI)
            roi = img[y1:y2, x1:x2]
            if roi.size == 0: continue

            # Convert to grayscale to measure brightness
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray_roi)

            # Threshold: Grains are bright (>90), Background is dark (<90)
            # If the box is too dark, assume it is empty and skip it
            if mean_brightness < 90:
                continue

            # --- SIZE CALCULATION ---
            w_box = x2 - x1
            h_box = y2 - y1
            # Using max dimension to be safe, or average (w+h)/2
            size_in_pixels = max(w_box, h_box) 
            size_mm = size_in_pixels / pixels_per_mm

            # --- CLASSIFICATION LOGIC ---
            if size_mm < 2.0:
                color = (0, 0, 255) # Red (BGR)
                label_text = f"{size_mm:.1f}mm"
                count_red += 1
            elif 2.0 <= size_mm <= 4.0:
                color = (0, 255, 255) # Yellow
                label_text = f"{size_mm:.1f}mm"
                count_yellow += 1
            else: # > 4.0 mm
                color = (0, 255, 0) # Green
                label_text = f"{size_mm:.1f}mm"
                count_green += 1

            # Draw Box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            # Draw Label (slightly above the box)
            cv2.putText(img, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # --- FINAL OUTPUT ---
    # Display statistics on the top left
    info_text = f"Red (<2): {count_red} | Yellow (2-4): {count_yellow} | Green (>4): {count_green}"
    cv2.putText(img, info_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    total_grains = count_red + count_yellow + count_green
    print(f"Processing Complete.")
    print(f"Total Grains: {total_grains}")
    print(f"Red: {count_red}, Yellow: {count_yellow}, Green: {count_green}")

    # Save result
    output_file = "processed_grain_result.jpg"
    cv2.imwrite(output_file, img)
    print(f"Saved output image to: {output_file}")

# --- EXECUTION ---
if __name__ == "__main__":
    # Ensure 'best.pt' is in the same folder or provide full path
    # Ensure 'image_731c9e.jpg' is in the same folder
    process_grain_image("image_731c9e.jpg", "best.pt")