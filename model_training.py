from ultralytics import YOLO

# Load a model
model = YOLO("yolov8s.pt")  # build a new model from scratch

# Use the model
results = model.train(data = 'data.yaml',epochs = 5)# train the model;