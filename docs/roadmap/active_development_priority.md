# Active Development Priority

**Date:** 2026-12-15  
**Integration baseline:** S10 four-workspace layout + Detailed Timeline UX
accepted and integrated from baseline
`36e7397756d3fbb4e47a76df83b193c3dc445b0e` (on top of prior Sprint 5D.1 + 5B
integration).  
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
| Sprint 5D.1 — D1 reapproval authority correction | **Accepted and integrated** |
| Sprint 5B — Automated laboratory acceptance | **Complete / accepted** (API laboratory validation on Session E) |
| Sprint 5C — Human layout / Timeline UX | **Accepted** (four-workspace layout + Detailed Timeline UX; Scientific Core unchanged) |
| Sprint 5C — Remaining functional human GUI obligations | **Not verified** |
| Entire Bulk Review MVP / S10 gallery lab acceptance | Incomplete (remaining Sprint 5C functional GUI obligations) |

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

Sprints 1–4 are complete. **Sprint 5D.1** (reapproval carried-forward /
authority correction) and **Sprint 5B** (automated laboratory API acceptance on
genuine Session E package `results_package__20261029T182538`) are **accepted
and integrated**. See
[`bulk_review_sprint5b_5d1_acceptance.md`](bulk_review_sprint5b_5d1_acceptance.md).

**Sprint 5C human layout acceptance** (four-workspace layout + Detailed
Timeline UX refinements) is **accepted** by the researcher. Scientific Core is
unchanged. See
[`bulk_review_sprint5c_layout_acceptance.md`](bulk_review_sprint5c_layout_acceptance.md).
Remaining Sprint 5C **functional** human GUI workflow obligations are **not
verified**. Do **not** mark Sprint 5C or the entire Bulk Review MVP complete.
Do **not** begin Product Quality Sprint 4 or 5 from this note. Do **not**
relax the accepted Sprint 4 crop-safety policy without separate evidence and
approval. Do **not** implement alternate review-root GUI lifecycle support
from this note.

Existing S10 / overlay roadmap material remains authoritative for accepted
prior work:

- [`post_v011_s10_review_and_visualization.md`](post_v011_s10_review_and_visualization.md)
- [`post_v011_overlay_architecture.md`](post_v011_overlay_architecture.md)
- [`product_quality_sprint_3_closure_review.md`](product_quality_sprint_3_closure_review.md)
- [`bulk_review_sprint5b_5d1_acceptance.md`](bulk_review_sprint5b_5d1_acceptance.md)
- [`bulk_review_sprint5c_layout_acceptance.md`](bulk_review_sprint5c_layout_acceptance.md)

---

## Explicit non-goals of this checkpoint

- Do not claim remaining Sprint 5C functional human GUI workflow tests passed.
- Do not begin Product Quality Sprint 4 or Sprint 5 from this note.
- Do not create a release tag from this note.
- Do not mark the entire Bulk Review MVP or S10 complete from layout acceptance
  or Sprint 5B laboratory API acceptance alone.
- Do not modify scientific artifacts or CSV exports as part of this priority
  update.
- Do not relax the accepted crop-safety policy without separate evidence and
  approval.
- Do not implement alternate-root GUI support from this note.
