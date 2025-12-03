import os
import json
import faiss
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor
from llama_cpp import Llama

FAISS_PATH = "data/faiss/medical_index.faiss"
META_PATH = "data/faiss/metadata.json"

device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------
# LOAD MODELS
# ------------------------------

print("Loading CLIP model...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("Loading MiniLM text embedding model...")
text_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)

print("Loading FAISS index...")
index = faiss.read_index(FAISS_PATH)

with open(META_PATH, "r") as f:
    metadata = json.load(f)

print("Loading LLaMA model...")
llm = Llama(
    model_path="models/Llama-3.2-1B-Instruct-Q4_K_M.gguf", 
    n_ctx=4096,
    n_threads=4
)

# ------------------------------
# FUNCTION: EMBED QUERY IMAGE + TEXT
# ------------------------------

def embed_query(text, age, gender, symptoms, image_path):

    image = Image.open(image_path).convert("RGB")

    img_inputs = clip_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        img_emb = clip_model.get_image_features(**img_inputs)
    img_emb = img_emb.cpu().numpy().flatten()

    text_input = f"{text} | Symptoms: {symptoms} | Age: {age} | Gender: {gender}"
    text_emb = text_model.encode(text_input)

    combined = torch.tensor(list(img_emb) + list(text_emb), dtype=torch.float32).numpy()
    return combined


# ------------------------------
# FUNCTION: RETRIEVE TOP-K MATCHES
# ------------------------------

def retrieve_similar_cases(vector, k=3):
    distances, indices = index.search(vector.reshape(1, -1), k)

    results = []
    for i, idx in enumerate(indices[0]):
        if idx < 0:
            continue
        
        case = metadata[idx]
        case["similarity"] = float(distances[0][i])
        results.append(case)

    return results


# ------------------------------
# FUNCTION: GENERATE FINAL REPORT
# ------------------------------

def generate_report(user_details, retrieved_cases):
    
    context = "Here are similar medical cases:\n\n"
    for c in retrieved_cases:
        context += f"- Image: {c['image']} | Labels: {c['labels']} | Age: {c['age']} | Gender: {c['gender']}\n"

    prompt = f"""
You are a medical AI assistant.

User details:
Symptoms: {user_details['symptoms']}
Age: {user_details['age']}
Gender: {user_details['gender']}

Retrieved similar cases:
{context}

Based on the above similar cases and medical reasoning, provide:
1. Most probable diagnosis
2. Explanation
3. Recommended follow-up tests
4. A short formal patient report
"""

    response = llm(prompt, max_tokens=500)
    return response["choices"][0]["text"]
