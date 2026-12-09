# Active Development Priority

**Date:** 2026-12-09  
**Integration baseline:** Increment 1E / Sprint 1 Core closure commit on
`origin/main` (start baseline was
`b12517f4aa00c33fe7bf1b092fd8e3286d51269b`).  
  (PQ Sprints 4–5 remain deferred)

---

## Current status

| Track | Status |
| --- | --- |
| Product Quality Sprint 3 | Complete and accepted |
| Product Quality Sprint 4 | Temporarily deferred (not canceled) |
| Product Quality Sprint 5 | Temporarily deferred (not canceled) |
| S10 Bulk Review Increment 1A | Architecturally accepted (scientific contract + stable inventory) |
| S10 Bulk Review Increment 1B | Architecturally accepted (pending decisions + WriterLock ownership) |
| S10 Bulk Review Increment 1C | Architecturally accepted (first-time Approve Label; D1–D4; Undo/Redo durable-cursor closure) |
| S10 Bulk Review Increment 1D | Architecturally accepted (reopen/reapprove; Defect A/B + preservation/ownership closed) |
| S10 Bulk Review Increment 1E | **Architecturally accepted** (scoped batch regeneration + paired equivalence + headless Core acceptance) |
| Sprint 1 — Bulk Review Core | **Complete** (Increments 1A–1E; headless Core acceptance only) |
| Next planned sprint | **Sprint 2 — Animated Label Gallery** (**not started**) |
| Entire Bulk Review MVP / S10 gallery lab acceptance | Incomplete (Sprints 2–5 remain) |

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

Sprint 1 — Bulk Review Core — is complete. Next planned work is Sprint 2 —
Animated Label Gallery (not started from this note). Do not mark the entire
Bulk Review MVP complete.

Existing S10 / overlay roadmap material remains authoritative for accepted
prior work:

- [`post_v011_s10_review_and_visualization.md`](post_v011_s10_review_and_visualization.md)
- [`post_v011_overlay_architecture.md`](post_v011_overlay_architecture.md)
- [`product_quality_sprint_3_closure_review.md`](product_quality_sprint_3_closure_review.md)

---

## Explicit non-goals of this checkpoint

- Do not begin Sprint 2 Animated Label Gallery / S10 Bulk GUI from this note.
- Do not begin Product Quality Sprint 4 or Sprint 5 from this note.
- Do not create a release tag from this note.
- Do not mark the entire Bulk Review MVP or S10 complete from Sprint 1 Core
  closure alone.
- Do not modify scientific artifacts or CSV exports as part of this priority
  update.
