import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import sys
from tkinter import Tk, filedialog

# =========================
# MODEL & IMAGE SETTINGS
# =========================
MODEL_PATH = "rice_pulse_disease_model_final.h5"
IMG_SIZE = (224, 224)

# =========================
# LOAD CLASS LABELS
# =========================
try:
    train_datagen = image.ImageDataGenerator(rescale=1./255)

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    TRAIN_DIR = os.path.join(SCRIPT_DIR, "cropsdisease_split", "train")

    train_data = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=1,
        class_mode="categorical",
        shuffle=False
    )

    CLASS_LABELS = list(train_data.class_indices.keys())

except Exception as e:
    print(f"❌ Error loading class labels: {e}")
    sys.exit()

# =========================
# LOAD MODEL
# =========================
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    sys.exit()

# =========================
# SELECT IMAGE (UPLOAD)
# =========================
print("\n📂 Please select a test image...")

Tk().withdraw()  # Hide main window
image_path = filedialog.askopenfilename(
    title="Select Leaf Image",
    filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
)

if not image_path:
    print("❌ No image selected. Exiting.")
    sys.exit()

# =========================
# PREPROCESS IMAGE
# =========================
img = image.load_img(image_path, target_size=IMG_SIZE)
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# =========================
# PREDICTION
# =========================
prediction = model.predict(img_array)

class_index = np.argmax(prediction)
confidence = np.max(prediction) * 100
predicted_label = CLASS_LABELS[class_index]

# =========================
# OUTPUT
# =========================
print("\n================= PREDICTION RESULT =================")
print(f"🖼️  Image Selected : {image_path}")
print(f"🌿 Predicted Class : {predicted_label}")
print(f"📊 Confidence     : {confidence:.2f}%")
print("=====================================================")
