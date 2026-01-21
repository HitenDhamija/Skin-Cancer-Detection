# app.py
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# 1️⃣ Load the trained model
MODEL_PATH = "Skin Cancer Detection/skin_cancer_model.h5"  # or .keras if you used that
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# 2️⃣ Define class labels
class_labels = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
class_names = {
    'akiec': "Actinic Keratoses / Bowen’s Disease",
    'bcc': "Basal Cell Carcinoma",
    'bkl': "Benign Keratosis-like Lesions",
    'df': "Dermatofibroma",
    'mel': "Melanoma",
    'nv': "Melanocytic Nevus (Mole)",
    'vasc': "Vascular Lesion"
}

# 3️⃣ Streamlit UI
st.title("🩺 Skin Cancer Detection App")
st.markdown("Upload a skin lesion image and let the model predict its class.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Preprocess image
    img = image.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    pred = model.predict(img_array)
    predicted_class = class_labels[np.argmax(pred)]
    confidence = np.max(pred) * 100

    # Display results
    st.subheader("Prediction Results")
    st.write(f"**Predicted Class:** {predicted_class}")
    st.write(f"**Condition:** {class_names[predicted_class]}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    # Highlight warning if it's melanoma
    if predicted_class == 'mel':
        st.error("⚠️ High risk: This lesion may be **Melanoma**. Please consult a dermatologist.")
    else:
        st.success("✅ This lesion is likely benign or low risk.")
