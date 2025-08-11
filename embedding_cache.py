# embedding_cache.py

import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# File paths
os.makedirs("data", exist_ok=True)
VECTOR_FILE = "data/vector_store.pkl"
INDEX_FILE = "data/faiss.index"

# Load or initialize FAISS index and cache metadata
if os.path.exists(INDEX_FILE):
    index = faiss.read_index(INDEX_FILE)
    with open(VECTOR_FILE, "rb") as f:
        cache = pickle.load(f)
else:
    index = faiss.IndexFlatL2(384)  # 384 is dimension of MiniLM
    cache = []  # List of dicts: {question, answer}

# Generate embedding for a string
def embed(text: str):
    return model.encode([text])[0]

# Save updated cache and index
def save_cache():
    faiss.write_index(index, INDEX_FILE)
    with open(VECTOR_FILE, "wb") as f:
        pickle.dump(cache, f)

# Add new QA to vector cache
def add_to_cache(question, answer):
    emb = embed(question)
    index.add(np.array([emb]))
    cache.append({"embedding": emb, "question": question, "answer": answer})
    save_cache()

# Search for similar question
def search_cache(query, top_k=1, threshold=0.75):
    emb = embed(query)
    D, I = index.search(np.array([emb]), top_k)
    if I[0][0] != -1 and D[0][0] < (1 - threshold):  # Lower distance = more similar
        return cache[I[0][0]]  # return best match
    return None
