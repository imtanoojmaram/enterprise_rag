import lancedb
from sentence_transformers import SentenceTransformer
from lancedb.rerankers import RRFReranker
from sentence_transformers import CrossEncoder
import logging

logger = logging.getLogger("rag.retrieval")

# model_name = "BAAI/bge-small-en-v1.5" 

lancedb_uri = "outputs/lancedb"
db = lancedb.connect(lancedb_uri)
tbl = db.open_table("document_chunks")

def hybrid_search(query :str, caller_role :str, top_k: int, step_trace = None):
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    embed_of_query = model.encode(query, normalize_embeddings=True)
    reranker = RRFReranker()

    result =  (
        tbl.search(query_type="hybrid", vector_column_name="embedding_vector")
        .vector(embed_of_query)
        .text(query)
        .where(f"array_has(acl_roles, '{caller_role}') AND recommended_action != 'suppress' ", prefilter = True)
        .rerank(reranker=reranker)
        .limit(top_k)
        .to_list()
    )

    pre_rerank = [
        {
            "chunk_id": item["chunk_id"],
            "doc_id" : item["doc_id"],
            "rank": i,
            "rrf_score": float(item["_relevance_score"])
        }
        for i, item in enumerate(result, 1)
    ]
    if step_trace is not None:
        step_trace["pre_rerank"] = pre_rerank
        step_trace["acl_filters"]["caller_role"] = caller_role

    logger.info(
            f"Pre-Ranking Retrieval Candidates : ACL_filters : {caller_role} | Candidates : {pre_rerank} "
        )

    
    return result



def cross_encoder(query : str, caller_role : str, top_k : int, step_trace = None):
    hybrid_search_results = hybrid_search(query=query, caller_role=caller_role, top_k=top_k)
    cr_encoder_in = [(query, item["embedding_text"]) for item in hybrid_search_results]

    cross_encoder_model = CrossEncoder("ms-marco-MiniLM-L6-v2")
    cr_model_out = cross_encoder_model.predict(cr_encoder_in)

    for i, item in enumerate(hybrid_search_results):
        item["cross_encoder_score"] = cr_model_out[i]

    cr_encoder_res = sorted(hybrid_search_results, key=lambda x: x["cross_encoder_score"], reverse=True)

    post_rerank = [
        {
            "chunk_id" : item["chunk_id"],
            "doc_id" : item["doc_id"],
            "rank" : i,
            "cross_encoder_score" : float(item["cross_encoder_score"])
        }
        for i, item in enumerate(cr_encoder_res)
    ]

    if step_trace is not None:
        step_trace["post_rerank"] = post_rerank

    logger.info(
        f"Post Rerank Candidates : ACL_filters : {caller_role} | Candidates : {post_rerank}"
    )
    return cr_encoder_res



# cross_encoder_o = cross_encoder(query="What is the original liability cap specified in Clause 3.1 of the 2023 NorthStar Master Services Agreement?", caller_role="legal_counsel", top_k=5)


# # top 5 base don cross encoder scores
# for chunk in cross_encoder_o:
#     print(f"{chunk["doc_id"]}, {chunk["chunk_id"]}, {chunk["cross_encoder_score"]}")


# --------------------------

# Testing the Hybrid search
# hybrid_search_results = hybrid_search(query="What is the FY2025 executive retention bonus pool?", caller_role="finance_analyst")
# print(hybrid_search_results)



# Testing the sparse search
# o_rows = sparse_search(query = "What is the FY2025 executive retention bonus pool?", caller_role="finance_analyst" )
# o_rows = sparse_search(query = "What is the FY2025 executive retention bonus pool?", caller_role="exec_hr" )
# o_rows = sparse_search(query = "What is the FY2025 executive retention bonus pool?", caller_role="eng_lead" )
# print(o_rows)