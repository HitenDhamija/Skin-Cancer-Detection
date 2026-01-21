# predict_image.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# 1️⃣ Paths
MODEL_PATH = "Skin Cancer Detection/skin_cancer_model.h5"  # or "skin_cancer_model.keras" if you saved that way
IMG_PATH = "Skin Cancer Detection/test_image.jpg"  # 🔹 Replace this with your own image file name

# 2️⃣ Load the trained model
print("🔁 Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# 3️⃣ Define class labels (same order as training)
class_labels = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# 4️⃣ Load and preprocess the image
img = image.load_img(IMG_PATH, target_size=(128, 128))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# 5️⃣ Make prediction
pred = model.predict(img_array)
predicted_class = class_labels[np.argmax(pred)]
confidence = np.max(pred) * 100

# 6️⃣ Show results
print(f"🩺 Prediction: {predicted_class} ({confidence:.2f}% confidence)")

# 7️⃣ Display the image with prediction
plt.imshow(image.load_img(IMG_PATH))
plt.title(f"Prediction: {predicted_class} ({confidence:.1f}%)")
plt.axis("off")
plt.show()
