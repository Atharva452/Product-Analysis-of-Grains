from ultralytics import YOLO

model1 = YOLO("yolov8s-seg.pt")

results = model1.train(data= 'data_grain.yaml', epochs=5, imgsz=720, batch=4)