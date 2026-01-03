import albumentations as A
import cv2
import os
import numpy as np

# --- CONFIGURATION ---
INPUT_IMG_DIR = r"A:\toor_dal_hole\50_img"
INPUT_LBL_DIR = r"A:\toor_dal_hole\50_labels"
OUTPUT_IMG_DIR = r"A:\toor_dal_hole\50_img_aug"
OUTPUT_LBL_DIR = r"A:\toor_dal_hole\50_labels_aug"
DESIRED_TOTAL_IMAGES = 200

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_LBL_DIR, exist_ok=True)

# --- THE FIX ---
# 1. Removed 'value=0' to fix the UserWarning
# 2. 'remove_invisible=False' keeps points even if they go out of frame
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.RandomRotate90(p=0.5),
    # Fixed line below:
    A.Rotate(limit=45, p=0.7, border_mode=cv2.BORDER_CONSTANT), 
    A.RandomBrightnessContrast(p=0.2),
    A.Blur(blur_limit=3, p=0.1),
], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False)) 

def load_yolo_polygons(label_path, img_w, img_h):
    polygons = []
    if not os.path.exists(label_path):
        # DEBUG: Print if file missing
        print(f"DEBUG: Label file missing -> {label_path}")
        return polygons
    with open(label_path, 'r') as f:
        lines = f.readlines()
        if not lines:
            print(f"DEBUG: Label file empty -> {label_path}")
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3: continue
            cls = parts[0]
            coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= img_w
            coords[:, 1] *= img_h
            polygons.append({'cls': cls, 'points': coords.tolist()})
    return polygons

image_files = [f for f in os.listdir(INPUT_IMG_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]

# --- CRITICAL CHECK ---
if not image_files:
    print(f"ERROR: No images found in {INPUT_IMG_DIR}")
    print("Check your path!")
    exit()

current_count = 0
print(f"Found {len(image_files)} source images. Starting augmentation...")

while current_count < DESIRED_TOTAL_IMAGES:
    for img_name in image_files:
        if current_count >= DESIRED_TOTAL_IMAGES: break
        
        img_path = os.path.join(INPUT_IMG_DIR, img_name)
        image = cv2.imread(img_path)
        
        if image is None:
            print(f"Could not read image: {img_name}")
            continue

        h, w = image.shape[:2]
        
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(INPUT_LBL_DIR, label_name)
        polygons = load_yolo_polygons(label_path, w, h)
        
        if not polygons:
            # Check the console to see which files are failing
            continue 

        all_points = []
        point_groups = []
        for poly in polygons:
            start_idx = len(all_points)
            all_points.extend(poly['points'])
            point_groups.append({'cls': poly['cls'], 'range': (start_idx, len(all_points))})
            
        try:
            augmented = transform(image=image, keypoints=all_points)
        except Exception as e:
            print(f"Augmentation error on {img_name}: {e}")
            continue

        aug_img = augmented['image']
        aug_points = augmented['keypoints']
        aug_h, aug_w = aug_img.shape[:2]
        
        new_label_name = f"aug_{current_count}_{label_name}"
        new_label_path = os.path.join(OUTPUT_LBL_DIR, new_label_name)
        
        labels_to_save = []
        
        for group in point_groups:
            cls = group['cls']
            pts = np.array(aug_points[group['range'][0] : group['range'][1]])
            
            # CLIP
            pts[:, 0] = np.clip(pts[:, 0], 0, aug_w)
            pts[:, 1] = np.clip(pts[:, 1], 0, aug_h)

            width = pts[:, 0].max() - pts[:, 0].min()
            height = pts[:, 1].max() - pts[:, 1].min()
            
            # Keep if valid size
            if width > 1 and height > 1:
                line_parts = [cls]
                for p in pts:
                    line_parts.append(f"{p[0]/aug_w:.6f}")
                    line_parts.append(f"{p[1]/aug_h:.6f}")
                labels_to_save.append(" ".join(line_parts))
        
        if labels_to_save:
            with open(new_label_path, 'w') as f:
                f.write("\n".join(labels_to_save))
            
            cv2.imwrite(os.path.join(OUTPUT_IMG_DIR, f"aug_{current_count}_{img_name}"), aug_img)
            current_count += 1
            if current_count % 5 == 0: print(f"Generated {current_count}...")
        else:
            # DEBUG: Why was it skipped after augmentation?
            # print(f"Skipped {img_name} - Resulting polygons were too small/invalid.")
            pass

print("Done!")