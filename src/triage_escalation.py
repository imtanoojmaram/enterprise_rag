import json
from pathlib import Path

ACTION_MAP = {
    "re-scan": "high_dpi_reocr",
    "enhance": "image_enhancement",
    "route_to_vlm": "vlm_reextraction",
    "human_review": "human_review"
}

def check_escalation(selected_evidence):
    metadata = json.loads(
        Path("sample_dataset/triage_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    metadata_by_id = {d["doc_id"]: d for d in metadata}
    escalations = []

    for doc_id in {g["doc_id"] for g in selected_evidence}:
        doc = metadata_by_id[doc_id]

        if (
            doc["quality_score"] >= 0.60
            and doc["ocr_mean_word_conf"] >= 0.75
            and doc["recommended_action"] == "none"
        ):
            continue

        escalations.append({
            "doc_id": doc_id,
            "quality_score": doc["quality_score"],
            "ocr_confidence": doc["ocr_mean_word_conf"],
            "detected_issues": doc["detected_issues"],
            "action": ACTION_MAP.get(
                doc["recommended_action"], "human_review"
            )
        })

    return escalations