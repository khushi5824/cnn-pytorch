import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import os 
import numpy as np

# ===== PATHS (FINAL CORRECT LOGIC) =====
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) 
BASE_DIR = os.path.join(SCRIPT_DIR, "cropsdisease_split") 

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")

# Check if the directory exists (Safety Check)
if not os.path.exists(TRAIN_DIR):
    print("FATAL ERROR: The training directory was not found.")
    print(f"Expected path: {TRAIN_DIR}")
    print("Please confirm 'cropsdisease_split' is in your project folder.")
    exit()

# ===== PARAMETERS =====
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10 # Hard limit for Milestone-1

# ===== 1. Data Generators (Preprocessing & Augmentation) =====
# Data Augmentation helps reach high accuracy faster
train_gen = ImageDataGenerator(
    rescale=1./255, 
    rotation_range=20, 
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2]
)

val_gen = ImageDataGenerator(rescale=1./255)

try:
    train_data = train_gen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=42
    )

    val_data = val_gen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
        seed=42
    )
except Exception as e:
    print(f"ERROR loading data. Check folder structure: {e}")
    exit()

NUM_CLASSES = train_data.num_classes
print(f"Total Disease Classes found: {NUM_CLASSES}")

# ===== 2. High-Performance VGG-Like CNN Model Definition =====
model = Sequential([
    # Block 1
    Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=(224, 224, 3)),
    BatchNormalization(),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    
    # Block 2
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    
    # Block 3
    Conv2D(256, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    
    # Classifier Head
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), # Slower learning rate for better optimization
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()


# ===== 3. Callbacks (Professional Practice for Milestone-1) =====
# Save the best model based on validation accuracy
model_checkpoint = ModelCheckpoint(
    'best_milestone1_model.h5', 
    monitor='val_accuracy', 
    mode='max', 
    save_best_only=True, 
    verbose=1
)

# Stop training early if validation accuracy doesn't improve (Safety)
early_stopping = EarlyStopping(
    monitor='val_accuracy', 
    patience=3, # Wait 3 epochs before stopping
    mode='max', 
    verbose=1
)

# ===== 4. Training the Model =====
print(f"\nStarting Training for a maximum of {EPOCHS} Epochs...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS, 
    callbacks=[model_checkpoint, early_stopping]
)

# ===== 5. Save Outputs and Plot Results (For Milestone-1) =====
# Load the best saved model for final evaluation/submission
best_model = tf.keras.models.load_model('best_milestone1_model.h5')
best_model.save("rice_pulse_disease_model_final.h5")
print("\n✅ Final Model saved successfully: rice_pulse_disease_model_final.h5")

# Plot Accuracy and Loss
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Accuracy vs Epoch (Milestone-1 Proof)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title("Loss vs Epoch (Milestone-1 Proof)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()