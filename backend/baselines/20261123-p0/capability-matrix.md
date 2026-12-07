# P0 capability matrix

| Capability | Current evidence | P0 status |
|---|---|---|
| Queue, worker, persistence | Source and tests exist | Implemented, database integration not rerun |
| Frozen retrieval replay | Snapshots and replay tests exist | Available |
| Autonomous tool workflow | Source and recorded tests exist | Implemented, full suite rerun pending |
| Explicit read continuation | Tool result now returns omitted IDs and continuation | P1 implemented locally |
| Delivery readiness status | Local quality gate returns ready or needs_revision | P1 implemented locally |
| Semantic claim audit | Manifest still records not_performed | Not complete |
| Local reranker | Optional adapter exists; model not verified | Shadow only |
| Paid A-D and holdout evaluation | Runner exists | Not authorized or completed |
| Production deployment | Compose exists | Not validated or authorized |

The matrix records source evidence and current verification separately. A file existing is not treated as acceptance evidence.
