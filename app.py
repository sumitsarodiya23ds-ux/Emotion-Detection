import streamlit as st
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model

#Load trained model
model=load_model("resnet50_model.h5")

#Class labels
emotion_labels=['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

#Prediction function
def predict_emotion(image:Image.Image):
    image=image.convert("RGB")
    image=image.resize((150,150))
    img_array=np.array(image).astype("float32")/255.0
    img_array=np.expand_dims(img_array,axis=0)

    predictions=model.predict(img_array,verbose=0)
    class_index=np.argmax(predictions)

    return emotion_labels[class_index]

#Streamlit UI
st.set_page_config(page_title="Emotion Detection",layout="centered")
st.title("😊 Emotion Detection")
st.write("Upload a face image and click **Predict Emotion**")

uploaded_file=st.file_uploader("Upload an image",type=["jpg","jpeg","png"])

#Show image after upload
if uploaded_file is not None:
    image=Image.open(uploaded_file)
    st.image(image,caption="Uploaded Image",use_container_width=True)

    #Predict button
    if st.button("🔍 Predict Emotion"):
        emotion=predict_emotion(image)
        st.success(f"Detected Emotion: **{emotion}**")
