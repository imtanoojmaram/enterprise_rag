from pydantic import BaseModel, Field
from typing import Literal
from openai import OpenAI


class ClaimCheck(BaseModel):
    claim : str
    cited_chunks_ids : list[str]
    verdict : Literal["entailed", "not_entailed", "insufficient_evidence"]
    reason : str

class VerificationReport(BaseModel):
    claims : list[ClaimCheck] = Field(default_factory = list)


def verify_claims(answer : str, selected_evidence : str, llm_client : OpenAI):

    input = f"Evidence Used for answer : {selected_evidence} \n Answer : {answer} "
    
    response = llm_client.responses.parse(
        model = "gpt-5-mini",
        instructions="""
                    Break the generated answer into atomic factual claims. Don't treat headings, formatting, or explicit abstentions as factual claims.
                    Identify the source chunk IDs cited for each claim.
                    Check whether those specific cited chunks actually entail the claim.

                    Extract factual claims exclusively from the generated answer. Do not extract additional claims from the evidence.
                    Evidence is used only to verify claims already present in the generated answer.

                    Preserve the factual meaning and scope of each claim. Do not introduce additional entities, amounts, dates, instructions, or details.
                    For each claim, verify whether its cited evidence directly supports it.

                    If a sentence contains both a factual assertion and an abstention, verify the factual assertion separately.

                    Use "insufficient_evidence" when the cited evidence does not establish the claim. 
                    Do not treat pure abstentions, uncertainty statements, or requests for additional evidence as factual claims.
            """,
        input=input,
        text_format=VerificationReport
    )
    return response.output_parsed

