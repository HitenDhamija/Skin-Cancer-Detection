# train_model.py

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1️⃣ Paths (✅ absolute paths for your system)
BASE_DIR = r"C:\Users\Hp\OneDrive\Desktop\ham10000_project\archive"
METADATA_FILE = os.path.join(BASE_DIR, "HAM10000_metadata.csv")
IMG_FOLDER_1 = os.path.join(BASE_DIR, "HAM10000_images_part_1")
IMG_FOLDER_2 = os.path.join(BASE_DIR, "HAM10000_images_part_2")

# 2️⃣ Load metadata
df = pd.read_csv(METADATA_FILE)
print("✅ Metadata loaded:", df.shape)

# 3️⃣ Add image paths
df['path'] = df['image_id'].map(lambda x:
    os.path.join(IMG_FOLDER_1, f"{x}.jpg") if os.path.exists(os.path.join(IMG_FOLDER_1, f"{x}.jpg"))
    else os.path.join(IMG_FOLDER_2, f"{x}.jpg")
)

# 4️⃣ Keep only existing image files
df = df[df['path'].apply(os.path.exists)]
print("✅ Images found:", len(df))

# 5️⃣ Split data into train/test
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['dx'], random_state=42)

# 6️⃣ Data augmentation and normalization
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    horizontal_flip=True,
    validation_split=0.1
)

# 7️⃣ Create data generators
train_gen = datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='path',
    y_col='dx',
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='path',
    y_col='dx',
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# 8️⃣ Define CNN model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(7, activation='softmax')  # 7 classes in HAM10000
])

# 9️⃣ Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# 🔟 Train the model
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# 1️⃣1️⃣ Save trained model
model.save("skin_cancer_model.h5")
print("✅ Model saved as skin_cancer_model.h5")

# 1️⃣2️⃣ Plot accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

