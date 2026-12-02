# creating a structure for the LLM output and also validating the LLM's output schema 

# QueryPlan contains the entire execution plan and validates its dependencies.
# QueryIntent specifies the overall processing route.
# StepOperation specifies the operation each step performs.
# QueryStep defines an individual execution step.

# Pydantic automatically rejects invalid enum values and empty step lists.

from pydantic import BaseModel, model_validator, Field
from typing import Self
from enum import Enum
from graphlib import TopologicalSorter, CycleError
import os
from typing import Literal
from pydantic import BaseModel, ConfigDict

# llm imports
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

import logging
import time

logger = logging.getLogger("rag.query_planner")


class AggregationFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quality_lt: float | None = None
    quality_gte: float | None = None
    document_type: str | None = None
    created_years: list[int] | None = None
    exclude_classifications: list[str] | None = None

class QueryIntent(str, Enum):
    QA = "qa"
    ANALYTICS = "analytics"

class StepOperation(str, Enum):
    SEMANTIC_SEARCH = "semantic_search"
    METADATA_AGGREGATE = "metadata_aggregate"

class QueryStep(BaseModel):
    step_id : str = Field(min_length=1)
    operation : StepOperation
    query : str = Field(min_length=1)
    depends_on : list[str] = Field(default_factory=list)
    aggregation_op: Literal[
                    "list_documents",
                    "count_by_folder",
                    "count_unique_documents" ] | None = None
    filters: AggregationFilters | None = None

class QueryPlan(BaseModel):
    intent : QueryIntent
    steps : list[QueryStep] = Field(min_length=1)        


def plan_query(query:str, llm_client) :

    try :
        response = llm_client.with_options(
            timeout = 100.0
        ).responses.parse(
            model="gpt-5-mini", 
            instructions =  """
                    Generate an executable query plan.

                    OPERATIONS:
                    - semantic_search: retrieve document evidence.
                    - metadata_aggregate: only for questions explicitly requesting
                    metadata-based listing, filtering, counting, or grouping.

                    SEMANTIC QA:
                    - Simple questions: one semantic_search step.
                    - Questions requiring multiple facts or document comparisons:
                    generate independent semantic_search steps.
                    - Do not create a preliminary document-discovery step
                    unless subsequent retrieval genuinely requires its output.

                    MULTI-HOP:
                    - Use dependencies only when the question requires retrieving
                    a reference from one document before finding another.
                    - Currently, the executor supports only {{s1.policy_ref}}
                    style references, where policy_ref is extracted from
                    preceding evidence.
                    - Do not invent other placeholders.

                    ANALYTICS:
                    - Only use supported aggregation operations and metadata fields.
                    - Valid document types: Legal, Financial, Insurance,
                    Engineering, Mixed, Other.
                    - Valid classifications: Internal, Confidential, Restricted.
                    - There is no active-status metadata field.
                    - Never use metadata aggregation to answer a legal clause
                    comparison or infer whether an agreement remains active.

                    GENERAL:
                    - Retrieval steps retrieve evidence, not synthesize answers.
                    - No invented document IDs, values, SQL, ACL roles or filters.
                    - Prefer fewer steps.

                            """,
            input = query,
            text_format = QueryPlan)
        
        structured_output = response.output_parsed

        logger.info(
                    f"Query plan generated successfully | query_plan : {structured_output} "
            )
            
        return structured_output
    
    except Exception as e:
        logger.exception("Model didn't produce any Output")

        return None

# output = plan_query(query="For the Q1 2025 staging VPN compromise incident, what is the maximum ransomware insurance sub-limit and the mandatory carrier notification SLA under the referenced policy?", llm_client=client)
# print(output)

