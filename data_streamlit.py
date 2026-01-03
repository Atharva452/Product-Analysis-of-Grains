import streamlit as st 
import cv2 
import numpy as np 
from ultralytics import YOLO 
from PIL import Image

model = YOLO(r"A:\runs\detect\train21\weights\best.pt")
st.title("Total :red[Stick Count]")  
image = st.file_uploader("UPLOAD",type = ['png','jpeg','jpg'])

if image:

    img = Image.open(image)
    # confidence_threshold = st.slider("confidence",0.0,1.0,0.85,0.005)
    result = model.predict(source = img, save = False, conf = 0.4)
    count = len(result[0]) 
    annotated_image = result[0].plot()

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Uploaded Image")
    with col2:
        image_rgb1 = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        st.image(image_rgb1, caption= f"Stick count -> {count}")
    
    st.write("Stick Count -> ", count)





















































































