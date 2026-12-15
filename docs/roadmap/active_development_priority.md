# Active Development Priority

**Date:** 2026-12-15  
**Roadmap baseline:** `e1976c5894feed33b7727df643daaa5971bd12c6`  
**Integration note:** S10 four-workspace layout + Detailed Timeline UX remain
accepted and integrated from baseline
`36e7397756d3fbb4e47a76df83b193c3dc445b0e` (on top of prior Sprint 5D.1 + 5B
integration). Product Quality Sprint 4 **Increment A** (session-preserving
Continue S4→S10) and **Increment B** (explicit Reopen last session) are
accepted and integrated on this track.  
**Active product-quality track:** Product Quality Sprint 4 — Workflow Continuity
& Resume (Increments A–B accepted/integrated; **Increment C** next).

---

## Current status

| Track | Status |
| --- | --- |
| Product Quality Sprint 1 | Complete |
| Product Quality Sprint 2 | Complete |
| Product Quality Sprint 3 | Complete and accepted |
| Product Quality Sprint 4 | **Active development priority** — Increments A–B accepted/integrated; Increment C next (human/operator Continuity acceptance) |
| Product Quality Sprint 5 | Planned after Sprint 4 (scope recovered; architecture not finalized) |
| S10 Bulk Review development detour | Integrated |
| S10 posture | Field validation and maintenance |
| S10 remaining functional human acceptance | **Open** |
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

Product Quality Sprints 1–3 are complete. The S10 Bulk Review development
detour is integrated. S10 is in **field validation and maintenance**; remaining
functional human GUI acceptance obligations stay explicitly **open**. Do **not**
mark the entire Bulk Review MVP complete.

**Active development priority** is **Product Quality Sprint 4 — Workflow
Continuity & Resume**:

- Architecture accepted (Phase 0 design + four amendments).
- Binding roadmap:
  [`product_quality_sprint_4_workflow_continuity.md`](product_quality_sprint_4_workflow_continuity.md)
- **Increment A accepted and integrated** (session-only Continue S4→S10;
  Session E automated traversal passed; optional run-id hints deferred).
- **Increment B accepted and integrated** (explicit Reopen last session;
  Continuity QSettings; failure-safety correction for partial
  `activate_recent` recovery; Session E restart/reopen smoke passed).
- **Next planned increment: Increment C** (cross-subsystem integration +
  human/operator Continuity acceptance).
- Known Qt native aborts remain unresolved disclosed debt (including the
  aborted `test_open_in_editor_and_conflict_navigate_to_timeline` run —
  not classified as passed).

**Product Quality Sprint 5** (Discovery cost & UI consistency) is planned after
Sprint 4. Scope recovered; implementation architecture not finalized:

- [`product_quality_sprint_5_discovery_and_ui_consistency.md`](product_quality_sprint_5_discovery_and_ui_consistency.md)

S10 Bulk Review architecture and acceptance records remain authoritative for
that track:

- [`../subsystem_10/bulk_review_mvp.md`](../subsystem_10/bulk_review_mvp.md)
- Reviewed residual extension in [`../subsystem_10/implementation_contract.md`](../subsystem_10/implementation_contract.md)
- [`bulk_review_sprint5b_5d1_acceptance.md`](bulk_review_sprint5b_5d1_acceptance.md)
- [`bulk_review_sprint5c_layout_acceptance.md`](bulk_review_sprint5c_layout_acceptance.md)

Sprints 1–4 of Bulk Review are complete. **Sprint 5D.1** and **Sprint 5B** are
**accepted and integrated**. **Sprint 5C human layout acceptance** is
**accepted** by the researcher. Scientific Core is unchanged. Remaining
Sprint 5C **functional** human GUI workflow obligations are **not verified**.

Do **not** relax the accepted Sprint 4 crop-safety policy without separate
evidence and approval. Do **not** implement alternate review-root GUI lifecycle
support from this note.

Existing S10 / overlay / Product Quality roadmap material remains authoritative
for accepted prior work:

- [`post_v011_s10_review_and_visualization.md`](post_v011_s10_review_and_visualization.md)
- [`post_v011_overlay_architecture.md`](post_v011_overlay_architecture.md)
- [`product_quality_sprint_3_closure_review.md`](product_quality_sprint_3_closure_review.md)
- [`d0_workspace_architecture.md`](d0_workspace_architecture.md)

---

## Outstanding scientific / laboratory acceptance obligations

Preserve these open obligations; this priority update does not close them:

1. Remaining Sprint 5C **functional** human GUI workflow tests (draft
   create/close/reopen, mark, approve, reopen/reapprove, conflict UX, Undo/Redo,
   publish confirmation).
2. Practical usefulness of full-arena vs focused-crop on lab sessions.
3. Pose-enabled GUI playback responsiveness on lab sessions.
4. Application shutdown in the intended lab GUI environment.
5. Alternate `review_root` remains API-only; complete GUI lifecycle does not
   expose it.

---

## Disclosed technical debt (not Product Quality Sprint 4 scope)

| Item | Classification |
| --- | --- |
| Native Windows/Qt teardown aborts | Residual harness noise; lab desktop shutdown still unverified |
| Soft-shutdown / intermittent abort | Accepted limitations / risks after PQ1–3 + S10 async |
| Atomic replace on Windows/NAS | Demonstrated intermittent I/O flake; not proven scientific corruption |
| WriterLock multi-host | Accepted single-writer limitation; multi-host redesign deferred |
| Historical timestamp compatibility | Narrow S9 discovery-sort workaround accepted; not PQ5 scaling |
| E-session performance | Demonstrated API timings; GUI E-scale responsiveness unverified |
| Remaining S10 functional human acceptance | Open obligation, not a closed defect |

Do **not** fold these items into Product Quality Sprint 4 Continuity unless a
separate maintenance authorization says otherwise.

---

## Explicit non-goals of this checkpoint

- Do not claim remaining Sprint 5C functional human GUI workflow tests passed.
- Do not begin Product Quality Sprint 4 Increment C from this note alone.
- Do not begin Product Quality Sprint 5 implementation from this note.
- Do not create a release tag from this note.
- Do not mark the entire Bulk Review MVP or S10 complete from layout acceptance,
  Sprint 5B laboratory API acceptance, or Sprint 4 Increments A–B alone.
- Do not modify scientific artifacts or CSV exports as part of this priority
  update.
- Do not relax the accepted crop-safety policy without separate evidence and
  approval.
- Do not implement alternate-root GUI support from this note.
- Do not classify Qt native-abort test runs as passed.
