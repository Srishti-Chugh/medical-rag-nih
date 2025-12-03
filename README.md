# 🩺 Medical-RAG-NIH

**AI-powered Radiology Report Generator using RAG + CLIP + MiniLM + LLaMA**

This project builds a **Medical Retrieval-Augmented Generation (RAG)** pipeline that takes a **chest X-ray image + patient metadata**, retrieves similar cases from the **NIH Chest X-ray dataset**, and generates an **AI-powered diagnostic report** using a local LLaMA-based model.

The system includes:

* Image embeddings using **CLIP**
* Metadata + symptoms embeddings using **MiniLM**
* Hybrid image+text FAISS index
* Local medical LLM for generating final reports
* Fully working **Streamlit UI**

---

# 📁 Folder Structure

```
medical-rag-nih/
│── data/
│   ├── images/              # Extracted subset chest X-ray images
│   ├── metadata/            # metadata.csv + subset_metadata.csv
│   └── faiss/
│       ├── medical_index.faiss
│       ├── metadata.json
│
│── models/
│   └── llama-small.gguf     # Your downloaded LLaMA model file
│
│── src/
│   ├── build_embeddings.py  # Builds image + text embeddings and FAISS index
│   ├── rag_engine.py        # Core RAG pipeline
│   ├── test_rag.py          # Command-line test script
│   └── app.py               # Streamlit UI
│
│── requirements.txt
│── README.md
```

---

# 📦 Requirements

### **Python version**

```
Python 3.10 or 3.11
```

### **Dependencies**

All required packages are listed in `requirements.txt`.
Key components include:

* `torch`
* `transformers`
* `sentence-transformers`
* `faiss-cpu`
* `Pillow`
* `streamlit`
* `llama-cpp-python`
* `numpy`

---

# 🛠️ Installation (Virtual Environment Setup)

### **1️⃣ Clone the repository**

```bash
git clone https://github.com/yourusername/medical-rag-nih.git
cd medical-rag-nih
```

### **2️⃣ Create a virtual environment**

```bash
python -m venv medrag
```

### **3️⃣ Activate the environment**

#### Windows (PowerShell):

```bash
medrag\Scripts\activate
```

#### Mac/Linux:

```bash
source medrag/bin/activate
```

### **4️⃣ Install dependencies**

```bash
pip install -r requirements.txt
```

### **5️⃣ Download the LLaMA model**

Place your model **.gguf** file inside:

```
models/
    llama-small.gguf
```

Update its filename inside `rag_engine.py` if needed.

---

# 🖼️ Dataset Setup

You must download:

* `images001.zip` (from Kaggle NIH Chest X-ray dataset)
* Extract all images into:

```
data/images/
```

* Subset metadata is auto-generated using:

```
filter_metadata.py
```

---

# 🧱 Building the FAISS Index

Run this **once** to compute embeddings for your images + metadata.

```bash
python src/build_embeddings.py
```

This will generate:

```
data/faiss/medical_index.faiss
data/faiss/metadata.json
```

After this step, your retrieval engine is ready.

---

# 🧪 Testing the RAG Pipeline (CLI)

To test the backend pipeline without UI:

```bash
python src/test_rag.py
```

You will be asked:

* X-ray image path
* Patient age
* Patient gender
* Symptoms
* Medical question

The system will:

1. Embed query
2. Retrieve similar X-rays
3. Generate an AI medical report
4. Display the output

---

# 🌐 Running the Streamlit UI

If you created `src/app.py`, run:

```bash
streamlit run src/app.py
```

Your browser will open a full UI that supports:

✔ Uploading X-ray image
✔ Entering age, gender, symptoms
✔ Viewing similar retrieved X-rays
✔ Getting a structured radiology report
✔ Clean end-to-end workflow

---

# ⚙️ How the Pipeline Works

### **1️⃣ Image Embedding (CLIP)**

* Converts X-ray images → high-dimensional embeddings
* Captures visual pathology patterns

### **2️⃣ Metadata Embedding (MiniLM)**

* Encodes text:
  `"symptoms | age | gender"`

### **3️⃣ Embedding Fusion**

Image + text embeddings are concatenated to form a hybrid vector.

### **4️⃣ FAISS Index Search**

The combined vector is queried against:

```
medical_index.faiss
```

Returns top-K most similar cases.

### **5️⃣ Report Generation (LLama.cpp)**

Retrieved context is passed to a local LLM that generates:

* Diagnosis
* Explanation
* Follow-up tests
* Final radiology report

Everything happens **locally** — no API needed.

---

# 🚧 Limitations

* This system is ONLY for research and academic purposes.
* Local small LLaMA models may:

  * hallucinate
  * miss clinical nuance
  * oversimplify findings

**Not to be used for real diagnostics.**

---

# 🚀 Future Improvements

* Use larger multimodal models (e.g., LLaVA, Qwen-VL)
* Add Grad-CAM heatmaps
* Explore cosine similarity indexing
* Improve UI design
* Add PDF report export
* Expand dataset retrieval beyond subset

---

# 🤝 Acknowledgments

* NIH Chest X-ray Dataset
* Meta LLaMA
* OpenAI CLIP
* MiniLM (Sentence Transformers)
* FAISS (Facebook AI)

