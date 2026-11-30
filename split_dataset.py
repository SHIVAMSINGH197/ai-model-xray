import os
import shutil
import random

# Define source and target paths
SOURCE_DIR = "dataset/Chest X_Ray Dataset"
TARGET_DIR = "dataset"

# Ratios for splitting (80% Train, 10% Val, 10% Test)
SPLITS = ["train", "validation", "test"]
RATIOS = [0.8, 0.1, 0.1]

# Map your specific folder names to the ones expected by the scripts
CLASS_MAPPING = {
    "COVID19": "COVID",
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
    "TURBERCULOSIS": "Tuberculosis"
}

def split_data():
    if not os.path.exists(SOURCE_DIR):
        print(f" Error: Cannot find source directory at '{SOURCE_DIR}'")
        return

    # Create empty train, validation, and test structures
    for split in SPLITS:
        for target_class in CLASS_MAPPING.values():
            os.makedirs(os.path.join(TARGET_DIR, split, target_class), exist_ok=True)

    # Process each raw category folder
    for raw_folder, target_name in CLASS_MAPPING.items():
        raw_path = os.path.join(SOURCE_DIR, raw_folder)
        if not os.path.exists(raw_path):
            print(f" Warning: Folder {raw_folder} not found in source path. Skipping.")
            continue

        images = [f for f in os.listdir(raw_path) if os.path.isfile(os.path.join(raw_path, f))]
        random.seed(42) # Keeps splits identical every time you run it
        random.shuffle(images)

        total = len(images)
        train_end = int(total * RATIOS[0])
        val_end = train_end + int(total * RATIOS[1])

        # Group images into their split lists
        split_map = {
            "train": images[:train_end],
            "validation": images[train_end:val_end],
            "test": images[val_end:]
        }

        print(f" Splitting {target_name} ({total} images)...")
        for split, image_list in split_map.items():
            for img in image_list:
                src_file = os.path.join(raw_path, img)
                dest_file = os.path.join(TARGET_DIR, split, target_name, img)
                shutil.copy(src_file, dest_file)

    print(" Dataset successfully split into train, validation, and test folders!")

if __name__ == "__main__":
    split_data()