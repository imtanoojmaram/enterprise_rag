# Vendor SLA & Financial Penalty Credit Matrix (FY2025)
Document ID: DOC-004 | Effective Date: 2025-01-01 | Owner: Finance Procurement

## 1. Monthly Availability Tiers and Service Credits

| Service Tier | Workload Class | Monthly Uptime Target | Breach Band A (Minor) | Credit A (%) | Breach Band B (Severe) | Credit B (%) | Escalation Contact |
|---|---|---|---|---|---|---|---|
| Tier-1 | Core Ledger & Auth | 99.99% | 99.90% – 99.98% | 10% | < 99.90% | 25% | vp-infra@enterprise.example |
| Tier-2 | RAG Search & Triage API | 99.95% | 99.50% – 99.94% | 5% | < 99.50% | 15% | platform-ops@enterprise.example |
| Tier-3 | Batch Archival & OCR | 99.50% | 98.50% – 99.49% | 2% | < 98.50% | 8% | batch-support@enterprise.example |

## 2. Credit Claim Rules & Footnotes
- Note 1: Service credits are applied against the next monthly invoice and are capped at 30% of the affected tier's monthly fee.
- Note 2: Planned maintenance windows announced at least 72 hours in advance are excluded from downtime calculations.
- Note 3: For Tier-2 workloads, sustained p95 query latency exceeding 6.0 seconds for > 60 consecutive minutes counts as degraded availability (50% weight toward Breach Band).

