import streamlit as st 
import cv2 
import numpy as np 
from ultralytics import YOLO 
from PIL import Image

model = YOLO(r"C:\Users\HP\Downloads\best (7).pt")
st.title("TOTAL :violet[ Total mullan count]")
image = st.file_uploader("UPLOAD", type=['png','jpeg','jpg'])

if image:
    img = Image.open(image)
    confidence_threshold = st.slider("confidence", 0.0, 1.0, 0.85, 0.005)
    result = model.predict(source=img, conf=confidence_threshold)
    count = len(result[0]) 

    # --- CHANGE IS HERE ---
    # conf=False: Hides the confidence score (e.g., 0.95)
    # labels=False: Hides the class name (e.g., 'grain')
    # line_width=2: Optional, makes boxes thinner so they don't cover small grains
    annotated_image = result[0].plot(conf=False, labels=False, line_width=2) 
    # ----------------------

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Uploaded Image")
    with col2:
        # plot() returns BGR, convert to RGB for Streamlit
        image_rgb1 = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        st.image(image_rgb1, caption="Result")

    st.write(" total mullan count -> ", count)