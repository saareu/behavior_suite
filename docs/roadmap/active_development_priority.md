# Active Development Priority

**Date:** 2026-12-13  
**Integration baseline:** Sprint 4 Focal Identity & Crop closure on `origin/main`
(post-`e2f79d224623bc00be0882c5b2059a86291dcecf` Sprint 3 baseline; Sprint 4
architecturally accepted and complete after successful integration).  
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
| Sprint 2 — Animated Label Gallery | **Architecturally accepted and complete** (read-only workspace; shared scheduler stall correction + elapsed-time playback) |
| Sprint 3 — Interactive Bulk Review | **Architecturally accepted and complete after integration** (durable marking, async approval, draft/WriterLock lifecycle) |
| Sprint 4 — Focal Identity & Crop | **Architecturally accepted and complete after successful integration** (presentation-only; Case B/G crop-safety corrections included) |
| Sprint 5 — Laboratory MVP Acceptance | **Next planned; not started** |
| Entire Bulk Review MVP / S10 gallery lab acceptance | Incomplete (Sprint 5 laboratory obligations remain) |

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

Sprint 1 — Bulk Review Core — is complete. Sprint 2 — Animated Label Gallery —
is **architecturally accepted and complete** after integration against baseline
`2fbac5fd…` (read-only Bulk Review workspace; shared `GalleryPreviewScheduler`
stall correction; elapsed-time playback via prepared-video FPS).

**Sprint 3 — Interactive Bulk Review** is **architecturally accepted and
complete after integration** against baseline `407aa599…` (controller + page
wiring for durable marking, whole-label approve/reopen/reapprove,
reconciliation, async `GuiTaskRunner` serialization, and publish warnings; see
`bulk_review_mvp.md` §12C).

**Sprint 4 — Focal Identity & Crop** is **architecturally accepted and complete
after successful integration** against baseline `e2f79d2…`, including authorized
conservative Case B/G crop-safety corrections (complete padded-interval dual
localization + supported A–P body-extent predicate for focused crop;
presentation-only; see `bulk_review_mvp.md` §12D).

**Sprint 5 — Laboratory MVP Acceptance** is the **next planned** sprint and is
**not started**. Do **not** begin Sprint 5 from this note alone. Do **not**
begin Product Quality Sprint 4 or 5 from this note. Do **not** mark the entire
Bulk Review MVP complete. Do **not** relax the accepted Sprint 4 crop-safety
policy without separate evidence and approval.

Existing S10 / overlay roadmap material remains authoritative for accepted
prior work:

- [`post_v011_s10_review_and_visualization.md`](post_v011_s10_review_and_visualization.md)
- [`post_v011_overlay_architecture.md`](post_v011_overlay_architecture.md)
- [`product_quality_sprint_3_closure_review.md`](product_quality_sprint_3_closure_review.md)

---

## Explicit non-goals of this checkpoint

- Do not begin Sprint 5 laboratory acceptance from this note.
- Do not begin Product Quality Sprint 4 or Sprint 5 from this note.
- Do not create a release tag from this note.
- Do not mark the entire Bulk Review MVP or S10 complete from Sprint 4
  integration alone.
- Do not modify scientific artifacts or CSV exports as part of this priority
  update.
- Do not relax the accepted crop-safety policy without separate evidence and
  approval.
