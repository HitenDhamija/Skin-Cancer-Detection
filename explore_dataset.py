import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import random

# Paths (update if your folder name differs)
base_dir = "Skin Cancer Detection"
image_dir_1 = os.path.join(base_dir, "archive", "HAM10000_images_part_1")
image_dir_2 = os.path.join(base_dir, "archive", "HAM10000_images_part_2")

# Load metadata
metadata_path = os.path.join(base_dir, "archive", "HAM10000_metadata.csv")
df = pd.read_csv(metadata_path)

print("✅ Metadata loaded successfully!")
print(df.head())

# Show class distribution
print("\nClass distribution:")
print(df['dx'].value_counts())

# Display random sample images
sample = df.sample(9)
plt.figure(figsize=(10, 10))

for i, (_, row) in enumerate(sample.iterrows()):
    img_path = os.path.join(image_dir_1, row['image_id'] + '.jpg')
    if not os.path.exists(img_path):
        img_path = os.path.join(image_dir_2, row['image_id'] + '.jpg')
    img = mpimg.imread(img_path)
    plt.subplot(3, 3, i + 1)
    plt.imshow(img)
    plt.title(row['dx'])
    plt.axis('off')

plt.tight_layout()
plt.show()
