# Product Quality Sprint 4 — Workflow Continuity & Resume

**Status:** Architecture accepted (Phase 0 + amendments); **Increment A accepted
and integrated**. Increment B is the next planned increment.  
**Date:** 2026-12-15  
**Baseline (Increment A):** `e1976c5894feed33b7727df643daaa5971bd12c6`  
**Scope:** Continue navigation S4→S10 and explicit Reopen last session only.  
**Authority:** Recovered original post-C3 audit scope; Phase 0 Continuity design and
four amendments accepted; Decision 6 authorizes this binding roadmap document;
Increment A implementation authorized, architecturally accepted, and integrated
against the verified baseline above.  
**Related:** [`active_development_priority.md`](active_development_priority.md),
[`d0_workspace_architecture.md`](d0_workspace_architecture.md),
[`product_quality_sprint_3_closure_review.md`](product_quality_sprint_3_closure_review.md),
[`product_quality_sprint_5_discovery_and_ui_consistency.md`](product_quality_sprint_5_discovery_and_ui_consistency.md).

Do **not** mark the S10 Bulk Review MVP complete. Do **not** begin Product
Quality Sprint 5 implementation from this document. Do **not** begin
Increment B from this acceptance note alone without separate implementation
authorization.

---

## Objective

Close the operator dead-end after S4 and restore restart continuity without
weakening provenance:

1. One Continue per transition from S4 through S10, transferring shared session
   context so the operator lands on the next subsystem with the same discovery
   root.
2. An explicit **Reopen last session** action that restores the last analysis
   target and last subsystem after restart.

Continue and Reopen are **navigation and context transfer only**. They never
start scientific processing, never silently select stale sources, and never
acquire an S10 draft or WriterLock.

---

## Recovered original scope (post-C3 audit)

| Element | Original intent |
| --- | --- |
| Problem | Dead-end after S4; restart loses context |
| Evidence | Continue buttons only through S4; D0 W4(c) remember-only |
| Benefit | Fewer clicks without weakening provenance |
| Modules | `main_window.py`, pages; optional QSettings for last analysis target (+ optional run-id hints) |
| Boundaries | No auto-run science; no silent stale source |
| Acceptance | Operator can traverse S4→S10 with one Continue each; restart offers explicit “Reopen last session” |
| Validation | Operator checklist |
| Dependencies | None hard; complementary to Product Quality Sprints 1–3 |

No committed Sprint 4 roadmap existed before this document. Scope above is
recovered from the accepted post-C3 audit, not reinvented.

---

## Accepted Phase 0 architecture and amendments

### Binding design rules

| Rule | Binding decision |
| --- | --- |
| Continue semantics | Navigation + context transfer only (same class as S1→S2 and S3→S4) |
| Scientific processing | Never started by Continue or Reopen |
| Default transfer | **Session-only** (shared discovery/session root) |
| Optional run-id hints | Approved add-on only; must revalidate eligibility; stale hints clear with explicit messaging |
| S5 vs S4 | S5 remains scientifically independent of S4 |
| D0 restore | Reuse `propose_restore` / `restore_selection` / `activate_recent`; do not replace D0 |
| Reopen last session | Explicit operator action; restores last subsystem (+ optional revalidated hints) |
| `RecentTargetEntry` | Remains free of science run ids |
| S10 drafts | No automatic draft acquisition, WriterLock, or publish |
| Existing contracts | Preserve eligibility, lineage, cooperative cancel, busy locks, S1–S4 Continues |

### Amendment 1 — Do not copy S2→S3 Continue semantics

S2→S3 may start tracking correction when no S3 run exists. Product Quality
Sprint 4 Continues for S4–S10 **must not** start inline science. Pattern match
S1→S2 and S3→S4 only.

### Amendment 2 — Session-only default; hints are optional

S3→S4 today binds session only and lets S4 auto-select newest accepted S3.
Continuity defaults to the same session-only transfer. Optional run-id hints
are an approved add-on that requires live eligibility revalidation and explicit
stale-reference handling.

### Amendment 3 — Reuse D0 restore

“Open recent” plus `propose_restore` / `restore_selection` already exist.
Sprint 4 adds explicit **Reopen last session** that also restores last
subsystem (and optional revalidated hints). Keep a separate Continuity
persistence payload; do not extend `RecentTargetEntry` with science run ids.

### Amendment 4 — Bound out-of-scope debt

Unwired `session_activated`, unused `JobBinding`, S3 shell browse path
inconsistency, Windows atomic-replace flakes, Qt teardown aborts, and
WriterLock multi-host redesign are **not** Sprint 4 deliverables. Note them
only if they block Continuity tests; do not expand this sprint into a debt
mega-sprint.

---

## Continue transition contracts (S4→S10)

**Common rules**

- Continue = navigation + context transfer only; never starts scientific
  processing.
- Always transfer the shared discovery/session root via existing `open_*` +
  workspace sync.
- Default transfer is session-only; optional run-id hints apply only after
  revalidation.
- Missing/stale prerequisites: open the destination; show existing
  empty/ineligible UI; do not invent substitutes.
- Running: disable Continue (or refuse with status). Canceled/failed upstream
  runs remain non-eligible per existing classifiers.
- Preserve existing S1→S2, S2→S3, and S3→S4 Continue semantics.

### S4 → S5

| Item | Contract |
| --- | --- |
| When available | S4 idle; session bound. **Completed S4 output is not required** (Increment A decision). |
| Session | Shared discovery root. |
| Run ids | None required. Do **not** pass an S4 run as an S5 source. |
| Prerequisites | S1/preprocess eligibility discovered on S5. |
| Missing/stale | Open S5; existing open/discovery messaging. |
| Busy/cancel/fail | Block while S4 busy / hard-busy; canceled S4 is not an S5 science blocker. |

### S5 → S6

| Item | Contract |
| --- | --- |
| When available | S5 idle; session bound. |
| Session | Shared root. |
| Run ids | Optional completed S5 run-id hint for reconcile preference only. |
| Prerequisites | Eligible compatible S4+S5 pair via existing joint APIs. |
| Source selection | S6 defaults to newest aligned pair unless manual; Continue must not force an ineligible pair. |
| Independence | S5 remains scientifically independent of S4. |

### S6 → S7

| Item | Contract |
| --- | --- |
| When available | S6 idle; prefer after selected S6 run is S7-eligible. |
| Transfer | Session + optional completed S6 run-id hint. |
| Selection | S7 defaults newest eligible S6 unless manual. |
| Missing/stale | Clear/refuse ineligible; no silent substitute. |

### S7 → S8

| Item | Contract |
| --- | --- |
| When available | S7 idle; prefer S8-ready selected S7. |
| Transfer | Session + optional S7 run-id hint. |
| Prerequisites | Linked S6 from S7 provenance only — no newest-S6 substitution. |
| Selection | Default S8-ready S7 unless manual. |

### S8 → S9

| Item | Contract |
| --- | --- |
| When available | S8 idle; prefer S9-ready selected S8. |
| Transfer | Session + optional S8 run-id hint. |
| Selection | S9 default S9-ready S8 unless manual. |

### S9 → S10

| Item | Contract |
| --- | --- |
| When available | S9 idle; prefer completed eligible package selected. |
| Transfer | Session + optional S9 package run-id hint. |
| Selection | Existing S10 reconcile may default newest eligible S9; do not auto-open a review draft or acquire WriterLock. |
| S10 workspace | **Detailed Timeline** landing (Increment A decision; layout only). |
| Non-goals | No Create/Resume draft; no publish; no bulk-edit entry. |

---

## Persisted resume context

Keep D0 `RecentTargetEntry` free of science run ids. Add a separate Continuity
QSettings payload (for example `workspace/continuity_resume_v1`), written on
successful navigations / explicit remember, **never applied at launch**
(W4(c)).

| Field | Persist? | Notes |
| --- | --- | --- |
| Session identity + roots | Yes | Align with recent entry / `session_root`, `discovery_root`, optional catalog path/ids |
| Last subsystem | Yes | Where to land after explicit reopen |
| Selected run-id hints (per subsystem) | Optional | Hints only; revalidated before apply |
| S10 view mode | Optional | Timeline / Gallery / Bulk / Publish — layout only |
| Draft / WriterLock / journal | **No** | Explicit S10 edit pathways only |
| Auto-run flags | **No** | |

**Reopen last session** (operator action):

1. Read Continuity payload (or fall back to newest recent target).
2. Gate through existing `propose_restore` / path+preprocess checks.
3. `activate_recent` / `restore_selection` (existing D0).
4. Open last subsystem via `open_*`.
5. Revalidate optional run hints against live eligibility; apply only if still
   eligible; otherwise clear and explain.
6. Never start science; never open an S10 draft or acquire WriterLock.

### Resume failure handling

| Case | Behavior |
| --- | --- |
| Fresh launch | W4(c): empty workspace; recent + Continuity listed; **no** auto restore |
| Explicit Reopen | Validate → bind session → open last subsystem → revalidate sources |
| Missing/moved root | Fail closed with message; offer Browse / Rebind; clear bad hints |
| Stale run hint | Do not select; leave default-eligible / empty per controller rules |
| Hard-lock (S2/S4) | Block reopen navigation until idle / cancel path |
| Prior S10 draft | May surface via ordinary discovery only; never auto-resume draft |
| Canceled/failed runs | Remain ineligible; Continuity does not promote them |

---

## Implementation increments

### Increment A — Continue navigation + context transfer (S4→S10)

| Item | Plan |
| --- | --- |
| Modules | `main_window.py`; Continue controls on S4–S9 pages; thin handoff helpers under `ui/continuity/`; wire to existing `open_*` |
| Dependencies | None beyond current controllers |
| Transfer mode | **Session-only** (Increment A decision). Optional run-id hints deferred — do not introduce hint persistence or selection machinery. |
| Tests | Continue opens correct page/group, binds same root, does not call runners; busy disables Continue; S1–S4 Continues still pass |
| Acceptance | Operator one-click S4→…→S10 with shared session; no automatic science |

**Increment A status: accepted and integrated** against baseline
`e1976c5894feed33b7727df643daaa5971bd12c6`.

| Validation | Outcome |
| --- | --- |
| Focused Continuity suite (`tests/ui/test_continuity_continue_s4_s10.py`) | **11 passed**, process exit **0** |
| Session E automated Continue traversal smoke | **Passed** (existing artifacts only; no science launch; Timeline; `draft_open` false) |
| D0 / workspace / S1–S4 Continue regressions | Tests passed; some GUI suites exited **-1073740791** after pass (Qt teardown) |
| S4–S8 cancellation + S10 draft lifecycle regressions | Passed (clean exit **0** where reported) |
| `test_s10_workspace_layout_5c.py::test_open_in_editor_and_conflict_navigate_to_timeline` | **Not passed** — native Qt abort mid-test, process exit **-1073740791** (do not classify as passed) |
| Optional run-id hints | **Deferred** (not in Increment A) |
| Human / operator Continuity acceptance | Remains **Increment C** |
| Next planned increment | **Increment B** — explicit Reopen last session |

Known Qt native aborts remain **unresolved** (Amendment 4 / disclosed debt); they
are not Increment A blockers and are not Continuity acceptance evidence.

### Increment B — Explicit reopen-last-session

| Item | Plan |
| --- | --- |
| Modules | Continuity QSettings store; selector/menu “Reopen last session”; MainWindow resume orchestrator using shell `activate_recent` + `open_*` + optional source revalidation |
| Dependencies | Increment A preferred (last-subsystem meaningful) |
| Tests | Restart simulation: no auto-open; explicit reopen restores session+page; missing path fails closed; stale run hint cleared; no draft/WriterLock |
| Acceptance | Matches Continuity acceptance from the post-C3 / reassessment gate |

### Increment C — Cross-subsystem integration + operator acceptance

| Item | Plan |
| --- | --- |
| Modules | Docs/checklists; optional smoke script; no science changes |
| Dependencies | A + B |
| Tests | Broader GUI/nav suite; operator checklist below |
| Acceptance | Lab traversal + failure scenarios signed; S10 Bulk Review MVP still not claimed complete |

---

## Acceptance criteria

### Automated

- Continue each S4→S10 transition: correct page, same root, no runner invocation.
- Missing prerequisite / stale hint scenarios per destination.
- S5 open without S4 success still allowed.
- S6 refuses an incompatible pair even if Continue hinted bad ids.
- Busy: Continue disabled under S4 hard lock; soft-busy destinations do not
  start science.
- Restart: no workspace activation; explicit reopen path unit-tested.
- Unavailable session: error, no partial science bind.
- S10: layout/view-mode restore only; `draft_open` / WriterLock remain false.
- Regression: S1→S2, S2→S3, S3→S4 behavior preserved.

### Human / operator

- Full S4→S10 Continue traversal on a lab session.
- S5 Continuity without depending on S4 output.
- S6 with only one of S4/S5 eligible → clear blocked state.
- Cancel/fail mid-run then Continue → no false readiness.
- App restart → explicit Reopen last session; verify no draft acquisition or
  publish.
- Confirm existing S1–S4 Continues and Open recent still work.
- Remaining S10 Bulk Review functional human GUI checklist stays open and out
  of this sprint’s closure claim.

---

## Dependencies

| Dependency | Role |
| --- | --- |
| Product Quality Sprints 1–3 | Complete; async discovery, responsive S3, cooperative cancel preserved |
| D0 shared workspace (W4(c)) | Reused for remember/restore; Continuity must not auto-activate at launch |
| Existing `MainWindow.open_*` / page controllers | Continuity navigation spine |
| S10 Bulk Review field-validation posture | Integrated detour; MVP remains incomplete; Continuity must not claim S10 closure |

No hard dependency on Product Quality Sprint 5.

---

## Explicit non-goals

- Automatic scientific processing from Continue or Reopen.
- Silent stale-source selection or inventing substitute runs.
- Extending `RecentTargetEntry` with science run ids.
- Automatic S10 draft acquisition, WriterLock, journal resume, or publish.
- Copying S2→S3 “may start correction” Continue semantics into S4–S10.
- Replacing D0 with a second application-wide session manager.
- Absorbing general technical debt (atomic replace, Qt teardown, WriterLock
  multi-host, alternate-root GUI, Force Override, live overlays).
- Marking the S10 Bulk Review MVP complete.
- Beginning Product Quality Sprint 5 implementation.
- Creating a release tag from this document.

---

## Implementation-facing decisions (settled for Increment A)

| Decision | Resolution | Applies |
| --- | --- | --- |
| S4→S5 Continue enablement | Available whenever a valid session is bound and S4 is idle. Completed S4 output is **not** required. S5 remains scientifically independent of S4. | Increment A |
| S9→S10 landing workspace | Always land in **Detailed Timeline** (layout only; no draft / WriterLock). | Increment A |
| Continuity transfer mode for A | **Session-only** context transfer. Defer optional run-id hints; do not introduce their persistence or selection machinery in Increment A. | Increment A |
| Reopen last session UX placement | Place in the existing session-selection interface during Increment B (relationship to “Open recent” resolved then). | Increment B |

Previously settled for this design lock:

- Separate Continuity QSettings payload; keep `RecentTargetEntry` free of run ids.
- Session-only default transfer; optional run-id hints with revalidation (post-A).
- Increment boundaries A → B → C as above.
- Binding roadmap documentation authorized (Decision 6).
