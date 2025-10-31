from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
import numpy as np
from io import BytesIO
from PIL import Image

# Initialize FastAPI app
app = FastAPI(title="Cat vs Dog Classifier API")

# Enable CORS (Frontend → Backend communication)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (change later for security)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Load pre-trained model once at startup
model = MobileNetV2(weights="imagenet")

# ✅ Root endpoint (so you don’t get 404 errors)
@app.get("/")
def home():
    return {"message": "🐾 Cat vs Dog Classifier API is running!"}

# ✅ Prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read uploaded image
        contents = await file.read()
        img = Image.open(BytesIO(contents)).convert("RGB")

        # Preprocess image for MobileNetV2
        img = img.resize((224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # Run model prediction
        preds = model.predict(img_array)
        decoded = decode_predictions(preds, top=1)[0][0]

        label = decoded[1]        # e.g. "golden_retriever"
        confidence = float(decoded[2]) * 100  # Convert to %
        label_lower = label.lower()

        # Improved Cat/Dog Detection Logic
        cat_keywords = ["cat", "kitten", "tabby", "siamese", "persian", "egyptian"]
        dog_keywords = ["dog", "puppy","saluki", "retriever", "bulldog", "beagle", "poodle", "husky", "terrier", "chihuahua", "pug", "shepherd", "spaniel"]

        if any(word in label_lower for word in cat_keywords):
            result = "Cat"
        elif any(word in label_lower for word in dog_keywords):
            result = "Dog"
        else:
            result = "Unknown"

        return {
            "filename": file.filename,
            "prediction": result,
            "label": label,
            "confidence": round(confidence, 2)
        }

    except Exception as e:
        return {"error": str(e)}
