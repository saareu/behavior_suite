# Active Development Priority

**Date:** 2026-12-09  
**Integration baseline:** `fee9d9f224631fc7e621e4f4d43ac5628abd2f95`  
  (S10 Bulk Review Increment 1C start; PQ Sprints 4–5 remain deferred)

---

## Current status

| Track | Status |
| --- | --- |
| Product Quality Sprint 3 | Complete and accepted |
| Product Quality Sprint 4 | Temporarily deferred (not canceled) |
| Product Quality Sprint 5 | Temporarily deferred (not canceled) |
| Next active track | S10 Bulk Behavioral Review MVP (Sprint 1) |
| Bulk Review Increment 1A | Architecturally accepted (scientific contract + stable inventory) |
| Bulk Review Increment 1B | Architecturally accepted (pending decisions + WriterLock ownership) |
| Bulk Review Increment 1C | Architecturally accepted (first-time Approve Label; D1–D4; Undo/Redo durable-cursor closure) |
| Bulk Review Increments 1D–1E | Remaining Sprint 1 scope (not started; not authorized here) |

---

## Priority decision

After Product Quality Sprint 3 acceptance, Product Quality Sprints 4 and 5 are
paused so development can focus on **S10 Bulk Behavioral Review**: efficient
false-positive review of exclusive automated detections with scientific
removal on whole-label approval.

Architecture for this track is accepted (Phase 2 report + Final Architecture
Addendum). Binding MVP spec:

- [`../subsystem_10/bulk_review_mvp.md`](../subsystem_10/bulk_review_mvp.md)
- Reviewed residual extension in [`../subsystem_10/implementation_contract.md`](../subsystem_10/implementation_contract.md)

Existing S10 / overlay roadmap material remains authoritative for accepted
prior work:

- [`post_v011_s10_review_and_visualization.md`](post_v011_s10_review_and_visualization.md)
- [`post_v011_overlay_architecture.md`](post_v011_overlay_architecture.md)
- [`product_quality_sprint_3_closure_review.md`](product_quality_sprint_3_closure_review.md)

---

## Explicit non-goals of this checkpoint

- Do not begin Product Quality Sprint 4 or Sprint 5 from this note.
- Do not begin S10 UI implementation from this note.
- Do not create a release tag from this note.
- Do not modify scientific artifacts or CSV exports as part of this priority
  update.
