import numpy as np
import json
from pathlib import Path
import lancedb
from lancedb.index import FTS

from helper import flatten_metadata


model_name = "BAAI/bge-small-en-v1.5"
embed_vectors_file = Path("outputs/embeddings.npy")
embed_ids_file = Path("outputs/embedding_ids.json")
chunks_file = Path("outputs/chunks.jsonl")

uri = "outputs/lancedb"
db = lancedb.connect(uri)

# mapping for chunk Id and its embedding vector

db_chunks = []

with chunks_file.open("r", encoding="utf-8") as f:
    for line in f:
        chunk = flatten_metadata(json.loads(line))
        db_chunks.append(chunk)


embeddings = np.load(embed_vectors_file)

with embed_ids_file.open("r") as f:
    embedding_ids = json.load(f)

for i , chunk in enumerate(db_chunks):
    assert chunk["chunk_id"] == embedding_ids[i],(
        f"Chunk ID mismatch at index i"
    )
    
    chunk["embedding_vector"] = embeddings[i].tolist()

# creating table in lance db
db.create_table("document_chunks", db_chunks, mode = "overwrite")
tbl = db["document_chunks"]
# print(tbl.schema)



# creating index for BM25 
tbl.create_index("embedding_text", config=FTS(), replace=True)
tbl.wait_for_index(["embedding_text_idx"])

# print(tbl.count_rows())
# print(tbl.list_indices())

# # BM25 search example
# rows = (
#     tbl.search("termination_notice", query_type="fts")
#     .limit(5)
#     .select(["chunk_id", "doc_id", "_score"])
#     .to_list()
# )
# # print(rows)


