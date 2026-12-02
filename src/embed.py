from sentence_transformers import SentenceTransformer
import numpy as np
import json
from pathlib import Path


model_name = "BAAI/bge-small-en-v1.5"
in_file = Path("outputs/chunks.jsonl")
out_file = Path("outputs/embeddings.npy")
index_file = Path("outputs/embedding_ids.json")

texts = []
chunk_ids = []

model = SentenceTransformer(model_name)


with in_file.open("r", encoding="utf-8") as file:
    for line in file:
        chunk = json.loads(line)
        texts.append(chunk["embedding_text"])
        chunk_ids.append(chunk["chunk_id"])


embeddings = model.encode(
    texts,
    batch_size = 64, 
    normalize_embeddings=True, 
    show_progress_bar = True)

print(np.shape(embeddings))

# saving the embedding matrix using Numpy
np.save(out_file, embeddings)


# saving the embeddings ids for indexing        
with index_file.open("w", encoding="utf-8") as f:
    json.dump(chunk_ids, f, indent=2)


