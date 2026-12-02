# Enterprise Content Intelligence RAG — Production Architecture

 
## 1. System architecture

The Part A PoC uses Docling, BGE-small embeddings, LanceDB dense/BM25 search with RRF, cross-encoder reranking, LLM query planning, deterministic analytics, ACL filtering, claim checks, and JSON traces. Production separates ingestion, indexing, search, inference, and analytics into independently scalable services.

**Ingestion path:** Repository connectors → change-event queue → object storage → parallel parsing/OCR and triage workers → lineage/deduplication → metadata database + distributed dense/BM25 index + analytics store.

**Query path:** Authenticated API → policy and intent resolution → ACL-prefiltered hybrid retrieval or deterministic aggregation → neural reranking → bounded evidence assembly → grounded generation → citation/claim verification and clearance-aware redaction → response + immutable audit event.

Object storage holds source documents; distributed indexes hold vectors, lexical terms, passage hierarchy, citation coordinates, and security/triage fields. Transactional metadata tracks revisions and ACLs. A SQL/columnar store handles exact folder aggregates.

## 2. Ingestion, freshness, and document fidelity

Connectors handle PDFs, Office, text, images, and metadata across TB–PB repositories. Change events include source, version, hash, deletion, and ACL status. Idempotent `(source_id, version, content_hash)` jobs use checkpoints, retries, and dead-letter queues. ACL/deletion events receive priority; index visibility targets **≤5 minutes**.

Parsing/OCR/VLM workers preserve section ancestry, reading order, table grids, page/span provenance, and OCR bounding boxes. Triage fields (`quality_score`, `detected_issues`, `recommended_action`, OCR confidence) drive ranking and re-OCR/human-review queues. Independent CPU/GPU pools target **≥500 digital** and **≥120 scanned pages/minute per worker**.

SHA-256 identifies exact copies; MinHash/SimHash generates near-duplicate candidates. Supersession and dates distinguish amendments from copies; conflicting versions remain separately citable.

## 3. Retrieval, reasoning, and security

Authorization resolves tenant, user/group, classification, and ABAC attributes. Effective policies run **inside dense/lexical queries before scoring**, and before analytics. Nested boolean/range filters cover folder, type, date, version, and triage data. Unauthorized content cannot influence scores, counts, prompts, or caches.

Simple QA bypasses LLM planning; composite queries use bounded DAG plans, parallel independent searches, and authorized dependent hops. RRF fuses dense/BM25 results before batched cross-encoder reranking. Evidence respects **≤6 source chunks and ≤3,000 tokens**, including parent expansion. Counts use deterministic SQL.

Generation treats documents as untrusted, signals uncertainty, and cites conflicting clauses separately. Citations carry document/path/version/page/section/span or OCR box. Claim verification flags or withholds unsupported statements; clearance-aware redaction masks sensitive data. Append-only audits record policy decisions, scores, citations, models, and verdicts.

## 4. Serving scale, caching, and upgrade safety

| Production requirement | Architecture mechanism |
|---|---|
| **TB–PB repositories** | Durable object storage, partitioned metadata, sharded hybrid indexes, independent ingestion and serving fleets. |
| **Single-hop p50 ≤1.5 s; p95 ≤2.5 s; TTFT ≤600 ms** | Fast-path routing, limited rerank candidates, permission-scoped caching and streaming of verified content. |
| **Multi-hop p95 ≤6 s** | Parallel independent hops, bounded DAG depth, per-stage deadlines and batched reranking/verification. |
| **Analytics p95 ≤4 s at >1M documents** | Indexed SQL/columnar aggregation and permission-scoped materialized rollups; no LLM counting. |
| **Incremental sync ≤5 min** | Change-data events, prioritized ACL/delete propagation, queue-lag monitoring and versioned index updates. |
| **Zero-downtime embedding upgrades** | Blue-green index builds, dual application of changes, versioned read aliases, atomic cutover and rollback. |

## 5. Observability and release assurance

OpenTelemetry traces capture plans, ACL filters, rankings, chunk IDs, token use, verification, and timing. Dashboards monitor **p50/p95/p99, TTFT, QPS, queue/index lag, OCR quality, reranker drift, citation/entailment failures, authorization violations, cache rates, and cost**.

CI release gates cover retrieval, multi-hop recall, boolean filters, citation spans, contradiction/abstention labels, injection probes, and **zero unauthorized disclosure**. 

