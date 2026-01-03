import cv2
import numpy as np
import os
import glob

# --- CONFIGURATION ---
IMG_DIR = r"A:\New folder\new_aug_output"
LBL_DIR = r"A:\New folder\new_labels_output"

def verify_dataset():
    # 1. Look for PNG and JPG images
    # We use a list to find multiple extensions
    img_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        img_files.extend(glob.glob(os.path.join(IMG_DIR, ext)))
    
    if not img_files:
        print(f"No images found in {IMG_DIR}")
        print("Please check if the path is correct and contains .png files.")
        return

    print(f"Found {len(img_files)} images. Press 'n' for Next, 'q' to Quit.")

    for img_path in img_files:
        # Load Image
        image = cv2.imread(img_path)
        if image is None:
            print(f"Could not load: {img_path}")
            continue
            
        h, w = image.shape[:2]

        # Construct Label Path (works for .png, .jpg, etc.)
        basename = os.path.basename(img_path)
        name_no_ext = os.path.splitext(basename)[0]
        label_path = os.path.join(LBL_DIR, name_no_ext + ".txt")

        polygons = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 3: continue
                
                # Parse coordinates
                coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
                
                # Denormalize
                coords[:, 0] *= w
                coords[:, 1] *= h
                polygons.append(coords.astype(np.int32))
        
        # Draw Green Polygons
        cv2.polylines(image, polygons, isClosed=True, color=(0, 255, 0), thickness=2)
        
        # Display Info
        info_text = f"{basename} | Sticks: {len(polygons)}"
        cv2.rectangle(image, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.putText(image, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Resize for viewing if image is huge
        if h > 800:
            scale = 800 / h
            image = cv2.resize(image, (int(w * scale), 800))

        cv2.imshow("Stick Verification", image)

        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'): break
        elif key == ord('n'): continue

    cv2.destroyAllWindows()

if __name__ == "__main__":
    verify_dataset()