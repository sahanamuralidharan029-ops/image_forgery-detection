import os
import shutil
import random

# Paths
source_real = "all_images/genuine"  # Folder with all genuine images
source_forged = "all_images/forged"  # Folder with all forged images

train_real = "data/train/genuine"
test_real = "data/test/genuine"
train_forged = "data/train/forged"
test_forged = "data/test/forged"

# Create directories if not exist
for path in [train_real, test_real, train_forged, test_forged]:
    os.makedirs(path, exist_ok=True)

# Function to split images
def split_data(source, train_dest, test_dest, split_ratio=0.8):
    images = os.listdir(source)
    random.shuffle(images)
    
    split_index = int(len(images) * split_ratio)
    train_images, test_images = images[:split_index], images[split_index:]

    for img in train_images:
        shutil.copy(os.path.join(source, img), train_dest)
    for img in test_images:
        shutil.copy(os.path.join(source, img), test_dest)

# Apply to genuine and forged images
split_data(source_real, train_real, test_real)
split_data(source_forged, train_forged, test_forged)

print("Data split completed!")