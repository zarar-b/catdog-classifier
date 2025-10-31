from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
import numpy as np
from PIL import Image

# Load the pretrained model
model = MobileNetV2(weights='imagenet')

def predict_image(img):
    # Resize image to the model’s expected size
    img = img.resize((224, 224))
    # Convert image to array
    arr = image.img_to_array(img)
    # Add batch dimension (1, 224, 224, 3)
    arr = np.expand_dims(arr, axis=0)
    # Preprocess (scale pixel values for MobileNetV2)
    arr = preprocess_input(arr)
    # Make prediction
    preds = model.predict(arr)
    # Decode top prediction to label
    label = decode_predictions(preds, top=1)[0][0][1]
    # Simplify label to “Cat”, “Dog”, or “Unknown”
    if "cat" in label.lower():
        return "Cat"
    elif "dog" in label.lower():
        return "Dog"
    else:
        return "Unknown"
