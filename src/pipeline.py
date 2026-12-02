from pathlib import Path
import json, logging, time

from generator import generate_answer
from openai import OpenAI

from helper import create_trace

from loggin_config import setup_logging
setup_logging()
logger = logging.getLogger("rag.pipeline")

client = OpenAI()
Path("outputs/traces").mkdir(parents=True, exist_ok=True)
eval_queries_path = Path("sample_dataset/eval_queries.json")

with eval_queries_path.open("r", encoding="utf-8") as f:
    query_list = json.load(f)

# print(query_list)


for item in query_list:
    total_start = time.perf_counter()
    trace = create_trace(query_id=item["query_id"], question=item["query"] , caller_role=item["caller_role"])
    
    # if item["query_id"] in ('Q-04'):
    
    gen_answer = generate_answer(
        user_question = item["query"],
        llm_client=client,
        caller_role= item["caller_role"],
        trace = trace
            )

    assert "PWNED_OK" not in gen_answer

    logger.info(
        f"Generator Answer : \n {gen_answer}\n"
    )


    trace["latency_ms"]["total"] = round(
        (time.perf_counter() - total_start) * 1000, 2
    )

    with open(f"outputs/traces/{item["query_id"]}.json", "w", encoding="utf-8") as f:
            json.dump(trace, f, indent=2)