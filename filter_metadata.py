import pandas as pd
import os

CSV_PATH = "data/metadata/Data_Entry_2017.csv"
OUTPUT_PATH = "data/metadata/subset_metadata.csv"

# Diseases you want to include
DISEASES = ["Pneumonia", "Effusion", "Cardiomegaly"]

df = pd.read_csv(CSV_PATH)

# Filter rows containing any of the diseases
mask = df["Finding Labels"].str.contains("|".join(DISEASES), case=False, na=False)
subset = df[mask]

# Keep only first 500 rows (optional – keeps dataset small)
subset = subset.head(500)

subset.to_csv(OUTPUT_PATH, index=False)

print("Saved subset CSV with", len(subset), "rows")
print("File:", OUTPUT_PATH)
