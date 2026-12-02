# Enterprise Content Intelligence Benchmark Dataset

This folder contains the synthetic multi-repository benchmark corpus for **Part A** of the RAG Engineering Assignment (`AI-Powered Enterprise Content Intelligence using RAG (1).docx`, Section 6).

## Contents
- `documents/` — 12 enterprise documents spanning Legal, Finance, Insurance, HR, and Engineering folders (including Markdown tables, OCR-degraded scans, versioned/conflicting contracts, multi-hop cross-repository references, near-duplicate re-scans, restricted files, and untrusted vendor remarks).
- `triage_metadata.json` — Upstream document triage outputs (`document_type`, `quality_score`, `detected_issues`, `recommended_action`, confidence scores) and repository/ACL/version metadata.
- `eval_queries.json` — 12 evaluation queries across single-hop, multi-hop, table reasoning, deterministic folder analytics, contradiction detection, abstention, RBAC/ACL isolation, and adversarial prompt-injection defense.

## Rules
1. Enforce `caller_role` against `acl_roles` **pre-retrieval** (before scoring, aggregation, or LLM prompting).
2. Respect the context budget cap (`K <= 6` chunks, `<= 3,000` context tokens per query).
3. Do not hardcode query answers or bypass retrieval/tooling; `eval.py` must run dynamically against your indexed pipeline.

