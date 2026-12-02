import re, logging

logger = logging.getLogger("rag.dependency_resolver")

FIELD_PATTERNS = {
    "policy_ref": r"\bPolicy_Ref\s*:\s*([A-Z]+-\d+)\b"
}

def extract_field(field_name: str, chunks: list[dict]) -> str | None:
    pattern = FIELD_PATTERNS[field_name]

    for chunk in chunks:
        match = re.search(pattern, chunk["text"])

        if match:
            return match.group(1)

    return None


def resolve_query(query: str, results: dict) -> str:
    pattern = r"\{\{(\w+)\.(\w+)\}\}"

    def replace(match):
        step_id, field_name = match.groups()

        # print(f"[DEBUG] Placeholder: {match.group(0)}")
        # print(f"[DEBUG] Source step: {step_id}")
        # print(f"[DEBUG] Available chunks: {len(results[step_id])}")

        value = extract_field(field_name, results[step_id])

        # print(f"[DEBUG] Extracted {field_name}: {value}")

        if value is None:
            raise ValueError(f"Could not resolve {step_id}.{field_name}")

        return value

    return re.sub(pattern, replace, query)


