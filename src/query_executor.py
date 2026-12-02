from query_planner import plan_query, QueryPlan
from dotenv import load_dotenv
from retrieval import hybrid_search, cross_encoder
import json
import numpy as np
import tiktoken
import logging, time

logger = logging.getLogger("rag.query_executor")

from dep_resolve import resolve_query
from analytics import run_aggregation

load_dotenv()

encoder = tiktoken.encoding_for_model("gpt-5-mini")

MAX_GROUPS = 6
MAX_TOKENS = 3000
RRF_K = 60

def execute_plan(plan: QueryPlan, caller_role: str, trace : None) -> dict:
    res = {}
    pending = plan.steps.copy()

    num_of_steps = len(plan.steps)
    logger.info(f"Number of step in the query plan are {num_of_steps}")

    while pending:
        for step in pending[:]:

            logger.info(f"Executing the plan : Query step id {step.step_id} | query : {step.query}")

            # if even one pre-req is not finished we skip the loop
            if not all(dep in res for dep in step.depends_on):
                continue

            if step.operation == "semantic_search":
                # before retrieving the chunks by processing queries in each step, we need to check if there are any placeholders in the queries.
                # then resolve those place holders and only then execute the queries that are dependent on solo steps
                # for example : in Q3 s2 is dependent on s1, so we check for placeholders and execute s1 , then we check for placeholders and replace them with the step that it depends on.
                # if the placeholder has s1.policy then we fetch the chunk text and extract the policy -> then replace the query in s2 and only then retrieve the chunks
                
                resolved_query = resolve_query(step.query, res)

                logger.info(f"Step Operation {step.operation} | resolved_query : {resolved_query}")

                step_trace = {
                        "step_id" : step.step_id,
                        "step_operation" : step.operation,
                        "resolved_query" : resolved_query,
                        "acl_filters" : {},
                        "pre_rerank" : [],
                        "post_rerank" : []
                }
                
                cr_enc_o = cross_encoder(
                    query=resolved_query,
                    caller_role=caller_role,
                    top_k=15,
                    step_trace = step_trace
                )
                # print(cr_enc_o)

                if trace is not None:
                        trace["steps"].append(step_trace)

                chunks = [{"query" : resolved_query, "chunk_id" : chunk["chunk_id"], "doc_id" : chunk["doc_id"],"headings" : chunk["headings"],"source_refs" : chunk["source_refs"] , "text" : chunk["text"], "embedding_text" : chunk["embedding_text"], "cross_encoder_score" : chunk["cross_encoder_score"], "RRF_score" : chunk["_relevance_score"], "token_count" : chunk["token_count"]} for chunk in cr_enc_o]
                
                res[step.step_id] = chunks
                logger.info(
                    f"Retrieved chunks : {chunks}"
                )


            elif step.operation == "metadata_aggregate":
                logger.info(f"Step Operation : {step.aggregation_op} | Applied filters : {step.filters}")

                step_trace = {
                                        "step_id" : step.step_id,
                                        "step_operation" : step.operation,
                                        "filters" : step.filters.model_dump(exclude_none=True) if step.filters else {},
                                }
                
                if trace is not None:
                    trace["steps"].append(step_trace)
                
                res[step.step_id] = run_aggregation(
                                    operation=step.aggregation_op,
                                    caller_role=caller_role,
                                    filters=(
                                        step.filters.model_dump(exclude_none=True)
                                        if step.filters else {}
                                    )
                                )

            pending.remove(step)

    return res




# `encoder` is assumed to be defined elsewhere in your module (e.g. tiktoken).


def chunk_order(chunk):
    """Position of a chunk within its document, parsed from its id."""
    try:
        return int(chunk["chunk_id"].rsplit("_chunk_", 1)[1])
    except (ValueError, IndexError):
        return 10**9


def make_group(doc_id, children):
    """Merge child chunks into one text block, in original document order."""
    children = sorted(children, key=chunk_order)

    sections = []
    for child in children:
        heading = " > ".join(child.get("headings") or [])
        sections.append(
            f"[Source chunk: {child['chunk_id']}]\n"
            f"Heading: {heading}\n"
            f"{child['text']}"
        )

    return {
        "chunk_id": f"{doc_id}_group",
        "doc_id": doc_id,
        "text": "\n\n".join(sections),
        "source_chunk_ids": [c["chunk_id"] for c in children],
    }


def count_tokens(group):
    formatted = (
        f"[Chunk: {group['chunk_id']} | Document: {group['doc_id']}]\n"
        f"{group['text']}"
    )
    return len(encoder.encode(formatted))


def group_by_document(candidates):
    """Group retrieval results by document, deduplicating repeated chunks
    and accumulating a reciprocal-rank-fusion score per document."""
    grouped = {}

    for items in candidates.values():
        # Ignore metadata aggregation results.
        if not isinstance(items, list):
            continue

        for rank, chunk in enumerate(items, start=1):
            # Looking for doc_id and create entry if it doesnot exist
            group = grouped.setdefault(
                chunk["doc_id"],
                {"doc_id": chunk["doc_id"], "chunks": {}, "score": 0.0},
            )

            # Every occurrence counts toward the document score,
            # including repeats of the same chunk across steps.
            group["score"] += 1 / (RRF_K + rank)

            existing = group["chunks"].get(chunk["chunk_id"])
            if existing is None:
                group["chunks"][chunk["chunk_id"]] = {**chunk, "best_rank": rank}
            else:
                existing["best_rank"] = min(existing["best_rank"], rank)

    return grouped


def fit_group(doc_id, chunks, budget):
    """Greedily add the strongest chunks while the merged group fits in
    `budget` tokens. Returns (group, tokens), or None if nothing fits."""
    best_group, best_tokens = None, 0
    accepted = []

    for child in sorted(chunks, key=lambda c: c["best_rank"]):
        trial = make_group(doc_id, accepted + [child])
        trial_tokens = count_tokens(trial)

        if trial_tokens <= budget:
            accepted.append(child)
            # The last successful trial is the final merged group,
            # so there is no need to rebuild or re-tokenize it later.
            best_group, best_tokens = trial, trial_tokens

    if best_group is None:
        return None

    best_group["token_count"] = best_tokens
    return best_group, best_tokens


def select_evidence(candidates: dict, max_groups=MAX_GROUPS, max_tokens=MAX_TOKENS, trace = None):
    grouped = group_by_document(candidates)

    # Rank documents by accumulated retrieval relevance.
    ranked_groups = sorted(
        grouped.values(), key=lambda g: g["score"], reverse=True
    )

    if trace is not None:
        trace["retrieval_ranked_doc_ids"] = [
            group["doc_id"] for group in ranked_groups
        ]


    selected = []
    total_tokens = 0
    total_chunks = 0

    for group in ranked_groups:
        if len(selected) >= max_groups:
            break

        result = fit_group(
            group["doc_id"],
            group["chunks"].values(),
            budget = max_tokens - total_tokens,
        )
        if result is None:
            continue

        merged, tokens = result
        selected.append(merged)
        total_tokens += tokens
        total_chunks += len(merged["source_chunk_ids"])

        logger.info(
            "Selected group: %s | Source chunks: %s | Tokens: %d",
            merged["doc_id"],
            merged["source_chunk_ids"],
            tokens,
        )

    logger.info(
        "Selected groups: %d | Original chunks: %d | Tokens: %d",
        len(selected),
        total_chunks,
        total_tokens,
    )

    if trace is not None:
        trace["context"] = {
            "group_count": len(selected),
            "source_chunk_count": total_chunks,
            "source_chunk_ids": [
                cid
                for group in selected
                for cid in group["source_chunk_ids"]
            ],
            "token_count": total_tokens
        }
        

    return selected


# # aggregating the candidates for each step
# def select_evidence(candidates : dict):
#     # first dedup
#     dedup_rrf_ranked_chunks = {}

#     # selecting evidence
#     selected = []
#     seen = set()
#     total_tokens = 0
#     MAX_CHUNKS = 6
#     MAX_TOKENS = 3000
#     RESERVE_PER_STEP = 3

#     logger.info("Selecting chunks on basis of per-step chunks allocation and RRF ranking for remaining available slots")
    
#     for step_id, items in candidates.items():

#         for rank, item in enumerate(items, start=1):
#             chunk_id = item["chunk_id"]
#             contribution = 1 / (60 + rank)

#             if chunk_id in dedup_rrf_ranked_chunks.keys():
#                 dedup_rrf_ranked_chunks[chunk_id]["contribution"] += contribution
#                 dedup_rrf_ranked_chunks[chunk_id]["steps"].append(step_id)
#             else:
#                 dedup_rrf_ranked_chunks[chunk_id] = {
#                     **item,
#                     "contribution": contribution,
#                     "steps": [step_id]
#                 }

#     ranked_candidates = sorted(
#             dedup_rrf_ranked_chunks.values(),
#             key=lambda x: (
#                 x["contribution"]
#             ),
#             reverse=True
#         )

#     # for chunk in ranked_candidates:
#     #     print(
#     #         chunk["chunk_id"],
#     #         round(chunk["contribution"], 5),
#     #         chunk["steps"],
#     #         chunk["token_count"]
#     #     )

#     # selecting the evidence imp
#     def add_chunk(chunk):

#         nonlocal total_tokens

#         cid = chunk["chunk_id"]
#         # tokens = chunk["token_count"]



#         tokens = len(encoder.encode(
#             f"[{chunk["chunk_id"]}] Document : {chunk["doc_id"]}\ntext : {chunk["text"]}"
#         ))

#         if cid in seen or len(selected) >= MAX_CHUNKS:
#             return False

#         if total_tokens+ tokens > MAX_TOKENS:
#             return False

#         selected.append(chunk)
#         logger.info(
#             f"Selected Evidence Chunk details : {chunk["chunk_id"]} | {chunk["doc_id"]} | {chunk["text"]} | token_count : {tokens}"
#         )
#         seen.add(cid)
#         total_tokens += tokens
#         return True

#     # Pass 1: per-step chunks

#     for step_id, items in candidates.items():
#         added_for_step = 0
#         group_list = []

#         for item in items:
#             # get list of chunks for each DOC_ID group and add them to group_list 

#             if added_for_step >= RESERVE_PER_STEP:
#                 break

#             chunk = dedup_rrf_ranked_chunks[item["chunk_id"]]

#             if add_chunk(chunk):
#                 added_for_step += 1



#     # Pass 2: Fill remaining slots using RRF ranking
#     for chunk in ranked_candidates:
#         if len(selected) >= MAX_CHUNKS:
#             break
#         add_chunk(chunk)

#     logger.info(
#         f"Number of chunks selected : {len(selected)} | Total Token count : {total_tokens}"
#     )

#     return selected
        
