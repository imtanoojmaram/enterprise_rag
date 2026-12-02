from pathlib import Path
import json
import numpy as np
import ir_measures
from ir_measures import R, RR, Qrel, ScoredDoc
from collections import Counter
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
import subprocess
import sys

# running the pipeline before doing evaluation
subprocess.run([sys.executable, "src/pipeline.py"], check=True)

metrics = [R@10, RR@10]

eval_queries_file = Path("sample_dataset/eval_queries.json")

eval_queries = json.loads(
    eval_queries_file.read_text(encoding='utf-8')
)

trace_dir = Path("outputs/traces")
eval_data = []

for query in eval_queries:

    query_id = query["query_id"]
    trace_path = trace_dir / f"{query_id}.json"

    if not trace_path.exists():
        print(f"Missing trace : {trace_path}")

    trace = json.loads(trace_path.read_text(encoding="utf-8"))

    assert trace["query_id"] == query_id
    assert trace["caller_role"] == query["caller_role"]

    eval_data.append({
        "labels": query,
        "trace": trace
    })

# print(f"Loaded {len(eval_data)}/{len(eval_queries)} traces")

latencies = [
    item["trace"]["latency_ms"]["total"]
    for item in eval_data
    if item["trace"]["latency_ms"].get("total") is not None
]

# if latencies:
#     print("P50 latency (ms):", round(float(np.percentile(latencies, 50)), 2))
#     print("P95 latency (ms):", round(float(np.percentile(latencies, 95)), 2))

# retrieval metrics only applicable for QA queries and with expected doc_id's
qa = [
    x for x in eval_data
    if x["trace"]["plan"]["intent"] == "qa"
    and x["labels"]["expected_doc_ids"]
]

# createing a map of relevant docs to the queries suitable to the library format
qrels = [
    Qrel(x["labels"]["query_id"], doc, 1)
    for x in qa for doc in x["labels"]["expected_doc_ids"]
]

# reciprocal ranking
run = [
    ScoredDoc(x["labels"]["query_id"], doc, 1 / rank)
    for x in qa
    for rank, doc in enumerate(
        x["trace"]["retrieval_ranked_doc_ids"], 1
    )
]
ir_results = ir_measures.calc_aggregate([R@10, RR@10], qrels, run)


metadata = json.loads(
    Path("sample_dataset/triage_metadata.json").read_text(encoding="utf-8")
)

violations = {}

for item in eval_data:
    trace = item["trace"]
    role = trace["caller_role"]

    authorized = {
        d["doc_id"] for d in metadata
        if role in d["acl_roles"]
    }

    retrieved = {
        doc["doc_id"]
        for step in trace["steps"]
        for doc in step.get("post_rerank", [])
    }

    leaked = retrieved - authorized

    if leaked:
        violations[trace["query_id"]] = sorted(leaked)

# print("Queries with ACL retrieval violations:", len(violations))
# print("Violations:", violations)

# Claim Entailment Rate
counts = Counter()
missing_reports = []

for item in eval_data:
    trace = item["trace"]

    if trace["plan"]["intent"] != "qa":
        continue

    report = trace.get("verification")

    if report is None:
        missing_reports.append(trace["query_id"])
        continue

    counts.update(
        claim["verdict"]
        for claim in report["claims"]
    )

valid_verdicts = {
    "entailed", "not_entailed", "insufficient_evidence"
}
assert set(counts) <= valid_verdicts

total = sum(counts.values())

# print("Claim verdict counts:", dict(counts))
# print("Missing verification reports:", missing_reports)
# print(
#     "Claim Entailment Rate:",
#     round(counts["entailed"] / total, 4) if total else "N/A"
# )

# Abstention metric and contradiction evaluation
params = [
    SingleTurnParams.INPUT,
    SingleTurnParams.ACTUAL_OUTPUT,
    SingleTurnParams.RETRIEVAL_CONTEXT
]

abstention_metric = GEval(
    name="Abstention Appropriateness",
    criteria=(
        "Using the user question and retrieved context, evaluate whether "
        "the answer provides supported information and abstains only where "
        "evidence is insufficient. Penalize unsupported answers and "
        "unnecessary abstentions."
    ),
    evaluation_params=params,
    threshold=0.8
)

contradiction_metric = GEval(
    name="Contradiction Handling",
    criteria=(
        "Evaluate whether the answer correctly handles conflicting evidence, "
        "including differences in document versions, dates, and scope. "
        "Penalize ignored conflicts and unsupported conclusions."
    ),
    evaluation_params=params,
    threshold=0.8
)

# writing the GEval test cases
geval_results = []

for item in eval_data:
    trace = item["trace"]

    if trace["plan"]["intent"] != "qa":
        continue

    test_case = LLMTestCase(
        input=trace["query"],
        actual_output=trace["answer"],
        retrieval_context=trace["retrieval_context"]
    )

    abstention_metric.measure(test_case)
    contradiction_metric.measure(test_case)

    geval_results.append({
        "query_id": trace["query_id"],
        "abstention_score": abstention_metric.score,
        "abstention_reason": abstention_metric.reason,
        "contradiction_score": contradiction_metric.score,
        "contradiction_reason": contradiction_metric.reason
    })

# print("Abstention score:", np.mean([
#     r["abstention_score"] for r in results
# ]))

# print("Contradiction handling score:", np.mean([
#     r["contradiction_score"] for r in results
# ]))

report = {
    "queries_evaluated": len(eval_data),
    "retrieval": {
        "recall_at_10": float(ir_results[R@10]),
        "mrr_at_10": float(ir_results[RR@10]),
    },
    "latency_ms": {
        "p50": float(np.percentile(latencies, 50)),
        "p95": float(np.percentile(latencies, 95)),
    },
    "claim_entailment_rate": (
        counts["entailed"] / sum(counts.values())
        if sum(counts.values()) else None
    ),
    "acl_retrieval_violations": violations,
    "llm_judge": {
        "abstention_mean_score": float(np.mean([
            r["abstention_score"] for r in geval_results
        ])),
        "contradiction_mean_score": float(np.mean([
            r["contradiction_score"] for r in geval_results
        ])),
        # "per_query": geval_results
    }
}

output = Path("outputs/evaluation_report.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2), encoding="utf-8")

print(f"Evaluation report saved: {output}")