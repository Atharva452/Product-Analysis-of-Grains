import albumentations as A
import cv2
import os
import numpy as np

# --- CONFIGURATION ---
INPUT_IMG_DIR = r"A:\mullan_dataset\no_mullan_img"
INPUT_LBL_DIR = r"A:\mullan_dataset\no_mullan_labels"
OUTPUT_IMG_DIR = r"A:\mullan_dataset\no_mullan_img_aug"
OUTPUT_LBL_DIR = r"A:\mullan_dataset\no_mullan_labels_aug"
DESIRED_TOTAL_IMAGES = 400

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_LBL_DIR, exist_ok=True)

# --- FIX 1: Removed 'value=0' to prevent crash ---
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.RandomRotate90(p=0.5),
    A.Rotate(limit=45, p=0.7, border_mode=cv2.BORDER_CONSTANT), 
    A.RandomBrightnessContrast(p=0.2),
    A.HueSaturationValue(p=0.2),
    A.Blur(blur_limit=3, p=0.1),
], keypoint_params=A.KeypointParams(format='xy', remove_invisible=True))

def load_yolo_polygons(label_path, img_w, img_h):
    polygons = []
    # If label file doesn't exist or is empty, return empty list (Valid for background images)
    if not os.path.exists(label_path):
        return polygons
        
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) < 3: continue
            cls = parts[0]
            coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= img_w
            coords[:, 1] *= img_h
            polygons.append({'cls': cls, 'points': coords.tolist()})
    return polygons

image_files = [f for f in os.listdir(INPUT_IMG_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]

if not image_files:
    print("ERROR: No images found! Check your INPUT_IMG_DIR path.")
    exit()

current_count = 0
print(f"Starting augmentation on {len(image_files)} images...")

while current_count < DESIRED_TOTAL_IMAGES:
    for img_name in image_files:
        if current_count >= DESIRED_TOTAL_IMAGES: break
        
        # 1. Load Image
        img_path = os.path.join(INPUT_IMG_DIR, img_name)
        image = cv2.imread(img_path)
        if image is None: continue
        
        h, w = image.shape[:2]
        
        # 2. Load Labels
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(INPUT_LBL_DIR, label_name)
        
        # Note: polygons will be [] if this is a background image
        polygons = load_yolo_polygons(label_path, w, h)
        
        all_points = []
        point_groups = []
        for poly in polygons:
            start_idx = len(all_points)
            all_points.extend(poly['points'])
            point_groups.append({'cls': poly['cls'], 'range': (start_idx, len(all_points))})
            
        # 3. Apply Augmentation
        try:
            augmented = transform(image=image, keypoints=all_points)
        except Exception as e:
            print(f"Augmentation failed on {img_name}: {e}")
            continue

        aug_img = augmented['image']
        aug_points = augmented['keypoints']
        
        # --- FIX 2: Get NEW dimensions for normalization ---
        aug_h, aug_w = aug_img.shape[:2]
        
        # 4. Reconstruct and Save
        new_label_name = f"aug_{current_count}_{label_name}"
        new_label_path = os.path.join(OUTPUT_LBL_DIR, new_label_name)
        
        with open(new_label_path, 'w') as f:
            for group in point_groups:
                cls = group['cls']
                pts = np.array(aug_points[group['range'][0] : group['range'][1]])
                
                # Check if polygon still has enough points
                if len(pts) < 3: continue 

                # Clip points to be safe
                pts[:, 0] = np.clip(pts[:, 0], 0, aug_w)
                pts[:, 1] = np.clip(pts[:, 1], 0, aug_h)
                
                line = f"{cls}"
                for p in pts:
                    # Use aug_w and aug_h here!
                    line += f" {p[0]/aug_w:.6f} {p[1]/aug_h:.6f}"
                f.write(line + "\n")
        
        # 5. Save Image
        cv2.imwrite(os.path.join(OUTPUT_IMG_DIR, f"aug_{current_count}_{img_name}"), aug_img)
        
        current_count += 1
        if current_count % 10 == 0: print(f"Generated {current_count}...")

print("Done! Use the verification script on the NEW folders.")