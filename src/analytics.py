
import json
from collections import Counter

import re
from pathlib import Path


ALLOWED_OPS = {
    "list_documents",
    "count_by_folder",
    "count_unique_documents",
}

ALLOWED_FILTERS = {
    "quality_lt",
    "quality_gte",
    "document_type",
    "created_years",
    "exclude_classifications",
}


def run_aggregation(
    operation: str | None = None,
    *,
    caller_role: str,
    filters: dict | None = None,
    metadata_path="sample_dataset/triage_metadata.json",
):
    if operation not in ALLOWED_OPS:
        raise ValueError(f"Unsupported operation: {operation}")

    filters = filters or {}

    if set(filters) - ALLOWED_FILTERS:
        raise ValueError("Unsupported metadata filter")

    with open(metadata_path, encoding="utf-8") as f:
        documents = json.load(f)

    # Authorization FIRST, before filtering or aggregation.
    authorized = [
        doc for doc in documents
        if caller_role in doc["acl_roles"]
    ]

    # Apply metadata filters.
    filtered = []

    for doc in authorized:
        if (
            "quality_lt" in filters
            and doc["quality_score"] >= filters["quality_lt"]
        ):
            continue

        if (
            "quality_gte" in filters
            and doc["quality_score"] < filters["quality_gte"]
        ):
            continue

        if (
            "document_type" in filters
            and doc["document_type"] != filters["document_type"]
        ):
            continue

        if (
            "created_years" in filters
            and int(doc["created_at"][:4]) not in filters["created_years"]
        ):
            continue

        if doc["classification"] in filters.get(
            "exclude_classifications", []
        ):
            continue

        filtered.append(doc)

    if operation == "list_documents":
        return [
            {
                "doc_id": doc["doc_id"],
                "folder_path": doc["folder_path"],
                "document_type": doc["document_type"],
                "quality_score": doc["quality_score"],
            }
            for doc in filtered
        ]

    if operation == "count_by_folder":
        return dict(
            Counter(doc["folder_path"] for doc in filtered)
        )

    if operation == "count_unique_documents":
        return len({duplicate_key(doc) for doc in filtered})


def duplicate_key(doc):
    if doc["document_type"] == "Insurance":
        path = Path("sample_dataset/documents") / doc["file_name"]
        text = path.read_text(encoding="utf-8")

        match = re.search(
            r"Policy Number:\s*([A-Z0-9-]+)",
            text,
            re.IGNORECASE
        )

        if match:
            return (
                "insurance",
                match.group(1).upper(),
                doc["effective_date"]
            )

    return ("document", doc["doc_id"])