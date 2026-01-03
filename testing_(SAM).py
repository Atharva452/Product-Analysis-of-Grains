import cv2
import numpy as np
from ultralytics import YOLO
import os

input_folder = r"C:\Users\Admin\Desktop\Implementation\Testing\testing_images" 
output_test_folder = r"C:\Users\Admin\Desktop\Implementation\Testing\8s\8s_Testing_output(1)"

if not os.path.exists(output_test_folder):
    os.makedirs(output_test_folder)

model = YOLO(r"C:\Users\Admin\Desktop\Implementation\Testing\8s\best.pt")

image_files = [f for f in os.listdir(input_folder) if os.path.isfile(os.path.join(input_folder, f))]

for image_file in image_files:
    
    input_image_path = os.path.join(input_folder, image_file)
    image = cv2.imread(input_image_path)

    if image is None:
        print(f"Warning: Could not read image {image_file}. Skipping.")
        continue

    result = model.predict(source=image, conf=0.45, save=False) 
    annotated_image = result[0].plot()
    output_image_name = f"annotated_{image_file}"
    output_image_path = os.path.join(output_test_folder, output_image_name)

    cv2.imwrite(output_image_path, annotated_image)
    print(f"Processed and saved: {output_image_path}")
























# """SAM IMPLEMENTATION"""

# import cv2
# import numpy as np
# from ultralytics import YOLO, SAM
# import os

# input_folder = r"C:\Users\Admin\Desktop\Implementation\Testing\SAM\images_to_test" 
# output_test_folder = r"C:\Users\Admin\Desktop\Implementation\Testing\SAM\test_results\SAM_output"

# if not os.path.exists(output_test_folder):
#     os.makedirs(output_test_folder)

# yolo_model = YOLO(r"C:\Users\Admin\Desktop\Implementation\Testing\9s\9s_best.pt")

# sam_model = SAM("sam_b.pt")

# image_files = [f for f in os.listdir(input_folder) if os.path.isfile(os.path.join(input_folder, f))]

# for image_file in image_files:
    
#     input_image_path = os.path.join(input_folder, image_file)
#     image = cv2.imread(input_image_path)

#     if image is None:
#         print(f"Warning: Could not read image {image_file}. Skipping.")
#         continue
    
#     yolo_results = yolo_model.predict(source=image, conf=0.45, save=False) 
    
#     # Extract the bounding box coordinates
#     boxes = yolo_results[0].boxes.xyxy.cpu().numpy()

#     # If no blooms are detected, just save the original image
#     if boxes.size == 0:
#         print(f"No algal blooms detected in {image_file}. Skipping SAM inference.")
#         output_image_path = os.path.join(output_test_folder, f"annotated_{image_file}")
#         cv2.imwrite(output_image_path, image)
#         continue

#     # 2. Use SAM to get pixel-level masks
#     # The SAM model takes the image and the YOLO bounding boxes as prompts
#     sam_results = sam_model.predict(source=image, bboxes=boxes, save=False)
    
#     # The plot() method of the SAM result object will draw the segmentation masks
#     annotated_image = sam_results[0].plot()
    
#     output_image_name = f"segmented_{image_file}"
#     output_image_path = os.path.join(output_test_folder, output_image_name)

#     cv2.imwrite(output_image_path, annotated_image)
#     print(f"Processed and saved: {output_image_path}")















