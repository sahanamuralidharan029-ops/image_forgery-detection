import numpy as np
from PIL import Image

def preprocess_image(image):
    image = Image.open(image)
    image = image.resize((128, 128))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image