import os
import shutil
import random

# ===== PATHS (Using current directory) =====
SOURCE_DIR = r"." 
DEST_DIR = r"cropsdisease_split" 

# ===== SPLIT RATIO =====
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)

print("Starting to split dataset...")

# 1. DELETE OLD SPLIT FOLDER (IMPORTANT)
if os.path.exists(DEST_DIR):
    shutil.rmtree(DEST_DIR)
    print(f"Old folder '{DEST_DIR}' deleted.")

# 2. CREATE NEW DESTINATION
os.makedirs(DEST_DIR, exist_ok=True)
print(f"Destination: {DEST_DIR} created.")

# 3. Iterate through ALL items in the current folder (CROPSDISEASE.DATASET)
for class_name in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_name)

    # Ignore files, the script itself, and the destination folder
    if not os.path.isdir(class_path) or class_name in ['cropsdisease_split', '.git', '__pycache__']:
        continue
    
    # Assuming 'class_name' is the disease name (e.g., Bacterialblight)
    print(f"Processing Disease/Class: {class_name}")

    # Collect images
    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    
    if len(images) == 0:
        print(f"   ⚠ No images found directly in {class_name}, skipping")
        continue

    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    split_files = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    # 4. Copy files to split folders
    for split, files in split_files.items():
        # Destination path: cropsdisease_split / train/val/test / Bacterialblight
        split_dir = os.path.join(DEST_DIR, split, class_name)
        os.makedirs(split_dir, exist_ok=True)
        
        for file in files:
            src = os.path.join(class_path, file)
            dst = os.path.join(split_dir, file)
            shutil.copy(src, dst)

print("\n✅ DATASET SPLITTING COMPLETED SUCCESSFULLY! Check inside cropsdisease_split.")