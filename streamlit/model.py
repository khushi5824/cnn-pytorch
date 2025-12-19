import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import numpy as np
from PIL import Image

# Load your trained model
model = tf.keras.models.load_model(
    "models/rice_pulse_disease_model_final.h5"
)

# ⚠️ Disease names (order must match training folders)
CLASS_NAMES = [
    "Bacterial Blight",
    "Blast",
    "Brown Spot",
    "Tungro"
]

def predict(file_path):
    # Open image
    image = Image.open(file_path).convert("RGB")

    # Resize to same size used in training
    image = image.resize((224, 224))

    # Convert to array and normalize
    image = np.array(image) / 255.0

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    # Model prediction
    prediction = model.predict(image)

    # Get class and confidence
    class_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    return {
        "label": CLASS_NAMES[class_index],
        "confidence": round(confidence, 3)
    }
