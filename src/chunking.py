from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

from pathlib import Path
from docling_core.types.doc.document import DoclingDocument
from docling_core.transforms.chunker import doc_chunk
import json, os

parsed_files_path = Path("outputs/parsed")
out_path = Path("outputs/chunks.jsonl")
max_token_count = 0
total_chunks = 0
chunks_exceeding_512 = 0

# importing the new tokenizer with 512 sequence length
tokenizer_model_name = "BAAI/bge-small-en-v1.5"
tokenizer = HuggingFaceTokenizer.from_pretrained(tokenizer_model_name, max_tokens=512)

# initializing the chunker
hyb_chunker = HybridChunker(tokenizer=tokenizer)

# Idea is to have all the metadata for each chunk so that we can trace back to the exact source when required
files = sorted(os.listdir(parsed_files_path))

with out_path.open("w", encoding="utf-8") as out_f:
    for file in files:
        with open(f"{parsed_files_path}/{file}", "r", encoding = "utf-8") as f:
            data = json.load(f)

        filename = Path(file).stem
        doc = DoclingDocument.model_validate(data["parsed_data"])
        
        for i, chunk in enumerate(hyb_chunker.chunk(dl_doc=doc)):
            embedding_text = hyb_chunker.contextualize(chunk)
            
            record = {
                "chunk_id" : f"{filename}_chunk_{i}",
                "doc_id" : data["metadata"]["doc_id"],
                "text" : chunk.text,
                "embedding_text": embedding_text,
                "headings" : chunk.meta.headings,
                "source_refs" : [item.self_ref for item in chunk.meta.doc_items],
                "metadata": data["metadata"],
                "token_count": hyb_chunker.tokenizer.count_tokens(text=embedding_text),
            }

            total_chunks += 1
            if record["token_count"] > max_token_count:
                max_token_count = record["token_count"]
            if record["token_count"] > 512:
                chunks_exceeding_512 += 1

            # writing each chunk to json file
            out_f.write(json.dumps(record) + "\n")


# print(f"max_token_count : {max_token_count}")
# print(f"total chunks generated : {total_chunks}")
# print(f"Chunks exceeding 512 sequence length : {chunks_exceeding_512}")

# -------------------------------------------------------------------------------------------------------------------------------------------------------

# hier_chunker = HierarchicalChunker()
# chunks = hier_chunker.chunk(dl_doc=doc)


# # checking for the table sequence length matching to the Hybridtokenizer max token limit
# for i, chunk in enumerate(chunks):

#     if i == 1:
#         text = hyb_chunker.contextualize(chunk)
#         text = hier_chunker.contextualize(chunk)
#         print(f"chunk number => {i}\n")
#         print(text)
#         print("\n")
#         table_tokens = hyb_chunker.tokenizer.count_tokens(text=text)
#         max_token = hyb_chunker.max_tokens

# print(table_tokens)
# print(max_token)
