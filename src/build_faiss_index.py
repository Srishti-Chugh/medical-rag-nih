import os
import json
import faiss
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel

# Paths
IMG_DIR = "data/images"
META_FILE = "data/metadata/subset_metadata.csv"
FAISS_DIR = "data/faiss"
os.makedirs(FAISS_DIR, exist_ok=True)

# Load models
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading CLIP model...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("Loading text embedding model...")
text_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)

# Load metadata
df = pd.read_csv(META_FILE)

# Prepare lists
vectors = []
index_to_meta = []

print("\nCreating embeddings...")

for _, row in tqdm(df.iterrows(), total=len(df)):

    img_name = row["Image Index"]
    img_path = os.path.join(IMG_DIR, img_name)

    # Skip if missing image
    if not os.path.exists(img_path):
        print("Missing image:", img_path)
        continue

    # -----------------------
    # IMAGE EMBEDDING (CLIP)
    # -----------------------
    image = Image.open(img_path).convert("RGB")
    inputs = clip_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        img_emb = clip_model.get_image_features(**inputs)
    img_emb = img_emb.cpu().numpy().flatten()

    # -----------------------
    # TEXT EMBEDDING (MiniLM)
    # -----------------------
    text_data = f"{row['Finding Labels']} | {row['Patient Age']} | {row['Patient Gender']}"
    text_emb = text_model.encode(text_data)

    # -----------------------
    # COMBINE BOTH (concat)
    # -----------------------
    combined = torch.tensor(
        list(img_emb) + list(text_emb), dtype=torch.float32
    ).numpy()

    vectors.append(combined)

    index_to_meta.append({
        "image": img_name,
        "labels": row["Finding Labels"],
        "age": row["Patient Age"],
        "gender": row["Patient Gender"]
    })

# -----------------------
# CREATE FAISS INDEX
# -----------------------
dim = len(vectors[0])
index = faiss.IndexFlatL2(dim)

print("\nAdding vectors to FAISS index...")
index.add(torch.tensor(vectors).numpy())

faiss.write_index(index, os.path.join(FAISS_DIR, "medical_index.faiss"))

# save metadata
with open(os.path.join(FAISS_DIR, "metadata.json"), "w") as f:
    json.dump(index_to_meta, f, indent=2)

print("\n✓ FAISS index created!")
print("Saved at: data/faiss/medical_index.faiss")
