# Active Development Priority

**Date:** 2026-12-29  
**Roadmap baseline:** `f8b46ad8c578f3e292f707c178333247780c866c`  
**Integration note:** S10 four-workspace layout + Detailed Timeline UX remain
accepted and integrated from baseline
`36e7397756d3fbb4e47a76df83b193c3dc445b0e` (on top of prior Sprint 5D.1 + 5B
integration). Product Quality Sprint 4 Increments A–C and the presentation-only
S10 workspace geometry correction are accepted and integrated on this track.
Product Quality Sprint 5 Increment A is accepted and integrated from baseline
`d087f1c150cc9d3245820d8003ba24d49e2e961a`. Product Quality Sprint 5 Increment B,
including B.1–B.4, is accepted and integrated from baseline
`e1c79554fa696124e17f51099b6913b6c8553a0b`. Product Quality Sprint 5 Increment
C.0 (system-wide scientific validation safety audit) is **accepted**.  
**Active product-quality track:** Product Quality Sprint 5 Increment C.1
(S7/S8 authoritative execution and publication), including the publication-seal
correction, is **accepted and integrated**. Increment C.2a (S9 export and
legacy CSV scientific authorization) is **accepted and integrated**.
Increment C.2b (S10 scientific authorization) is the **next planned
increment** and is not started. Increment C.5 (scientific output-integrity
audit) is **planned and not started**. Increments C.2c, C.3, C.4, and D–F are
**not started**. Product Quality Sprint 4 is **complete and accepted**.
Product Quality Sprint 5 is **not complete**.

---

## Current status

| Track | Status |
| --- | --- |
| Product Quality Sprint 1 | Complete |
| Product Quality Sprint 2 | Complete |
| Product Quality Sprint 3 | Complete and accepted |
| Product Quality Sprint 4 | **Complete and accepted** — Increments A–C integrated; S10 geometry correction accepted as presentation-only |
| Product Quality Sprint 5 | **Authorized**; Phase 0 accepted; Increments A and B **accepted and integrated**; Increment C.0 **accepted**; Increment C.1 **accepted and integrated**; Increment C.2a **accepted and integrated**; Increment C.2b **next planned, not started**; Increment C.5 **planned, not started**; Increments C.2c, C.3, C.4, and D–F not started; sprint **not complete** |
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

Product Quality Sprints 1–4 are complete. The S10 Bulk Review development
detour is integrated. S10 is in **field validation and maintenance**; remaining
functional human GUI acceptance obligations stay explicitly **open**. Do **not**
mark the entire Bulk Review MVP complete.

**Product Quality Sprint 4 — Workflow Continuity & Resume** is **complete and
accepted**:

- Architecture accepted (Phase 0 design + four amendments).
- Binding roadmap:
  [`product_quality_sprint_4_workflow_continuity.md`](product_quality_sprint_4_workflow_continuity.md)
- **Increment A accepted and integrated** (session-only Continue S4→S10;
  Session E automated traversal passed; optional run-id hints deferred).
- **Increment B accepted and integrated** (explicit Reopen last session;
  Continuity QSettings; failure-safety correction for partial
  `activate_recent` recovery; Session E restart/reopen smoke passed).
- **Increment C accepted and integrated** (cross-subsystem verification;
  researcher desktop Continuity acceptance).
- **S10 workspace geometry correction accepted** as presentation-only
  maintenance so the four-workspace layout fits the allocated window.
- Known Qt native aborts remain unresolved disclosed debt (including the
  aborted `test_open_in_editor_and_conflict_navigate_to_timeline` run —
  not classified as passed).
- Optional Continuity run-id hints remain **deferred**.
- S10 Bulk Review minimum-height constraint on smaller screens remains a
  disclosed limitation.

**Product Quality Sprint 5** (Discovery cost & UI consistency) is authorized.
Phase 0 is accepted. Architectural decisions are locked. **Increment A
(GUI-thread isolation) is accepted and integrated.** **Increment B, including
B.1–B.4, is accepted and integrated.** **Increment C.0 is accepted.**
**Increment C.1, including the publication-seal correction, is accepted and
integrated.** The accepted revised sequence is:

- **C.1** — S7/S8 authoritative execution and publication
- **C.2** — S9 exports, S10, Overlay and PI authorization, subdivided as:
  - **C.2a** — S9 exports and legacy CSV scientific authorization (**accepted and integrated**)
  - **C.2b** — S10 scientific authorization (**next planned; not started**)
  - **C.2c** — Overlay and PI authorization
- **C.3** — S6 execution and digest freshness
- **C.4** — Cross-session identity and legacy compatibility
- **C.5** — Scientific output-integrity audit (**planned; not started**)
- **D** — Shared status and error presentation
- **E** — Responsive layouts
- **F** — Final acceptance

Do **not** begin Increments C.2b, C.2c, C.3–C.5, or D–F from this note. Do
**not** mark Sprint 5 complete:

- [`product_quality_sprint_5_discovery_and_ui_consistency.md`](product_quality_sprint_5_discovery_and_ui_consistency.md)
- [`product_quality_sprint_5_increment_b_architecture.md`](product_quality_sprint_5_increment_b_architecture.md)
- [`product_quality_sprint_5_increment_c2a_architecture.md`](product_quality_sprint_5_increment_c2a_architecture.md)
- Increment C.2a acceptance, the final stale-source export policy, and
  prepared-video concurrency limitations are recorded in the C.2a note.
- Increment C.1 acceptance, Session E seal measurement, and remaining
  publication-window limitations are recorded in the Sprint 5 discovery note.
  Increment C.5 remains planned and was not started.
- Session E Increment A measurement: S2 `set_session` returns in ~3 ms; S2
  handoff validation now runs off the GUI thread (~1.2 s scientific duration,
  33 event-loop ticks).
- Session E Increment B.4 measurement: authority confirmation 3.568 s;
  packaging 16.055 s; consumed snapshots 37,956,474 bytes in memory;
  temporary snapshot storage 0 on Session E.
- Same-session historical artifacts without recorded `session_root` remain
  usable. Intact foreign S8 lineage with omitted `session_root` fails closed
  on prepared-source path containment. Rewriting foreign prepared-source paths
  onto the packaging session remains a documented compatibility limitation.
- S10 Refresh draft/WriterLock semantics remain outstanding and were not
  modified in Increment A or Increment B.
- Inline discovery-error consistency is Increment D (shared status and error
  presentation) under the accepted revised sequence.
- Known Qt native aborts remain unresolved disclosed debt (including the
  aborted `test_open_in_editor_and_conflict_navigate_to_timeline` run —
  not classified as passed). Increment B GUI assertion runs that later abort
  with `0xC0000409` are likewise not classified as passed.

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

## Disclosed technical debt and remaining limitations

| Item | Classification |
| --- | --- |
| S10 Bulk Review minimum-height constraint on smaller screens | Bulk min height **843** (higher with discovery expanded); cannot realize a 768-tall Bulk window |
| Native Windows/Qt teardown aborts | Residual harness noise; lab desktop shutdown still unverified; do not classify aborting runs as passed |
| Soft-shutdown / intermittent abort | Accepted limitations / risks after PQ1–3 + S10 async |
| Deferred optional Continuity run-ID hints | Approved later add-on; Sprint 4 Continuity remains session-only |
| Outstanding S10 Bulk Review functional human acceptance | Open obligation, not a closed defect |
| Atomic replace on Windows/NAS | Demonstrated intermittent I/O flake; not proven scientific corruption |
| WriterLock multi-host | Accepted single-writer limitation; multi-host redesign deferred |
| Historical timestamp compatibility | Narrow S9 discovery-sort workaround accepted; not PQ5 scaling |
| E-session performance | Increment A GUI isolation and Increment B S9 authority/snapshot packaging measured on Session E; remaining Sprint 5 GUI-consistency work unverified |
| Missing recorded `session_root` | Same-session legacy artifacts remain compatible; intact foreign prepared sources fail closed; rewritten foreign prepared-source paths remain a documented compatibility limitation |
| S10 Refresh draft / WriterLock | Decision 10 remains binding; Increment A did not change Refresh so that it closes a draft or releases WriterLock; issue outstanding |

Do **not** fold these items into a new Product Quality Sprint unless a
separate authorization says otherwise.

---

## Explicit non-goals of this checkpoint

- Do not claim remaining Sprint 5C functional human GUI workflow tests passed.
- Do not begin Product Quality Sprint 5 Increments C.2b, C.2c, C.3–C.5, or D–F from this note.
- Do not create a release tag from this note.
- Do not mark the entire Bulk Review MVP or S10 complete from layout acceptance,
  Sprint 5B laboratory API acceptance, Sprint 4 Continuity closure, or the S10
  geometry correction.
- Do not modify scientific artifacts or CSV exports as part of this priority
  update.
- Do not relax the accepted crop-safety policy without separate evidence and
  approval.
- Do not implement alternate-root GUI support from this note.
- Do not classify Qt native-abort test runs as passed.
- Do not treat the S10 Bulk minimum-height constraint as closed.
- Do not treat the outstanding S10 Refresh draft/WriterLock issue as closed.
- Do not mark Product Quality Sprint 5 complete after Increment B integration
  or Increment C.1 acceptance.
