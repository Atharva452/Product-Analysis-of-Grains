from ultralytics import YOLO

# Load your custom trained model
model = YOLO(r"C:\Users\HP\Downloads\best (6).pt")

# Export the model to ONNX format
model.export(format='onnx')