import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# Absolute or relative project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "Data_Entry_2017.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "images-224")
TARGET_DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Fallback check if files are in current working directory
if not os.path.exists(CSV_PATH):
    CSV_PATH = "Data_Entry_2017.csv"
if not os.path.exists(IMAGES_DIR):
    IMAGES_DIR = "images-224"

def process_and_extract():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing CSV at: {os.path.abspath(CSV_PATH)}")
    if not os.path.exists(IMAGES_DIR):
        raise FileNotFoundError(f"Missing images directory at: {os.path.abspath(IMAGES_DIR)}")

    print(f"Reading NIH Metadata from: {os.path.abspath(CSV_PATH)}")
    df = pd.read_csv(CSV_PATH)

    # 1. Build a map of actual filenames present on disk (scans recursively)
    print(f"Indexing physical files inside: {os.path.abspath(IMAGES_DIR)} ...")
    file_map = {}
    for root, _, files in os.walk(IMAGES_DIR):
        for f in files:
            file_map[f] = os.path.join(root, f)
            # Also map without extension in case CSV is extensionless
            name_no_ext = os.path.splitext(f)[0]
            file_map[name_no_ext] = os.path.join(root, f)

    print(f"Found {len(file_map)} physical image files on disk.")

    # 2. Clean 'Patient Age'
    df["Clean_Age"] = df["Patient Age"].astype(str).str.extract(r'(\d+)')[0]
    df["Clean_Age"] = pd.to_numeric(df["Clean_Age"], errors="coerce")

    # 3. Filter with relaxed rules (Nodule, Mass, or Infiltration)
    filtered_df = df[
        (df["Finding Labels"].str.contains("Nodule|Mass", case=False, na=False))
    ].copy()

    # If View Position column exists, prefer PA but fallback to all if count is low
    if "View Position" in filtered_df.columns:
        pa_df = filtered_df[filtered_df["View Position"] == "PA"]
        if len(pa_df) >= 100:
            filtered_df = pa_df

    # Age filter fallback (use if available, else keep all)
    if "Clean_Age" in filtered_df.columns and filtered_df["Clean_Age"].notna().sum() > 0:
        age_filtered = filtered_df[(filtered_df["Clean_Age"] >= 18) & (filtered_df["Clean_Age"] <= 85)]
        if len(age_filtered) >= 100:
            filtered_df = age_filtered

    # 4. Match CSV indices against physical files on disk
    valid_matches = []
    for fname in filtered_df["Image Index"]:
        if fname in file_map:
            valid_matches.append(file_map[fname])
        elif os.path.splitext(fname)[0] in file_map:
            valid_matches.append(file_map[os.path.splitext(fname)[0]])

    print(f"Successfully matched {len(valid_matches)} Cancer/Nodule radiographs from disk.")

    if len(valid_matches) == 0:
        print("\n[DEBUG HELPER]")
        print("Sample image names in CSV:", filtered_df["Image Index"].head().tolist())
        print("Sample files found on disk:", list(file_map.keys())[:5])
        return

    # 5. Select balanced subset (up to 500 images)
    sample_size = min(500, len(valid_matches))
    selected_files = valid_matches[:sample_size]

    train_files, temp_files = train_test_split(selected_files, test_size=0.30, random_state=42)
    val_files, test_files = train_test_split(temp_files, test_size=0.50, random_state=42)

    splits = {
        "train": train_files,
        "validation": val_files,
        "test": test_files
    }

    # 6. Populate clean splits
    for split_name, fpaths in splits.items():
        dest_dir = os.path.join(TARGET_DATASET_DIR, split_name, "Cancer")
        if os.path.exists(dest_dir):
            shutil.rmtree(dest_dir)
        os.makedirs(dest_dir, exist_ok=True)

        for src_path in fpaths:
            fname = os.path.basename(src_path)
            dst_path = os.path.join(dest_dir, fname)
            shutil.copyfile(src_path, dst_path)

        print(f"✅ [{split_name.upper()}]: Copied {len(fpaths)} images to '{dest_dir}'.")

if __name__ == "__main__":
    process_and_extract()