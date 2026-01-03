"""YOLO Classification"""
from ultralytics import YOLO

model = YOLO("yolov8s-cls.pt") 

# This is the ONLY path you need to provide!
dataset_root_dir = r"A:\Data_folder"

results = model.train(
    data=dataset_root_dir, # MUST be the root directory, not the .yaml file
    epochs=5, 
    imgsz=720, 
batch=8
)