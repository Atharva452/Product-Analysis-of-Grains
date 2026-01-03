import streamlit as st
import pandas as pd

st.title("Uploading files")
st.markdown("---")
images=st.file_uploader("Please upload an image", type=["png", "jpg"], accept_multiple_files=True)
if images is not None:
    for image in images:
        st.image(image)
val=st.slider("This is a alider")
print(val)

   

