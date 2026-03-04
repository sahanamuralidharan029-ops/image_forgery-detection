import os

folders = ["data/train/genuine", "data/train/forged", "data/test/genuine", "data/test/forged"]
for folder in folders:
    os.makedirs(folder, exist_ok=True)

print("Folders created successfully!")