import os
import zipfile
import pandas as pd
from tqdm import tqdm

# Paths
METADATA_FILE = "data/metadata/subset_metadata.csv"
IMAGES_DIR = "data/images"
ZIPS_DIR = "data/nih_zips"   # place NIH zip files here

def download_required_images():
    # Load filtered metadata
    df = pd.read_csv(METADATA_FILE)
    required_files = set(df["Image Index"].tolist())

    # Make output folder
    os.makedirs(IMAGES_DIR, exist_ok=True)

    print(f"Need to extract {len(required_files)} images...")

    # Loop through all ZIP files in data/nih_zips
    for zip_file in os.listdir(ZIPS_DIR):
        if not zip_file.endswith(".zip"):
            continue

        zip_path = os.path.join(ZIPS_DIR, zip_file)
        print(f"\nChecking inside: {zip_file}")

        with zipfile.ZipFile(zip_path, "r") as zf:
            files_in_zip = set(zf.namelist())
            intersect = required_files.intersection(files_in_zip)

            if intersect:
                print(f"Found {len(intersect)} required images in {zip_file}")

                for file_name in tqdm(intersect):
                    dest_path = os.path.join(IMAGES_DIR, file_name)

                    if not os.path.exists(dest_path):
                        zf.extract(file_name, IMAGES_DIR)

                # Remove extracted images from required list
                required_files -= intersect

        if not required_files:
            break

    if required_files:
        print("\nWARNING: Some images were not found in any ZIPs:")
        print(required_files)

    print("\n✓ All possible images downloaded!")

if __name__ == "__main__":
    download_required_images()
