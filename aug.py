import albumentations as A
import cv2
import os

# Define transformation pipeline
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussianBlur(p=0.2),
])

input_dir = r"A:\Images\mullan images"
output_dir = r"A:\Images\mullan output"
os.makedirs(output_dir, exist_ok=True)

# Supported image extensions
valid_ext = [".png", ".jpg", ".jpeg", ".tif"]

for filename in os.listdir(input_dir):
    if not any(filename.lower().endswith(ext) for ext in valid_ext):
        continue  # Skip non-image files

    img_path = os.path.join(input_dir, filename)
    image = cv2.imread(img_path)

    if image is None:
        print(f"Failed to load image: {filename}")
        continue

    for i in range(3):  # Generate 3 augmented versions
        augmented = transform(image=image)['image']
        new_name = f"{os.path.splitext(filename)[0]}_aug{i}.png"
        cv2.imwrite(os.path.join(output_dir, new_name), augmented)

