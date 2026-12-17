# Product Quality Sprint 4 — Workflow Continuity & Resume

**Status:** **Complete and accepted**. Architecture accepted (Phase 0 +
amendments); Increments A, B, and C accepted and integrated; S10 workspace
geometry correction accepted as presentation-only maintenance.  
**Date:** 2026-12-17  
**Baseline (Increment B / Increment C):** `3403c1359b70e397ac9d6afd41a642ea0413b89e`  
**Scope:** Continue navigation S4→S10 and explicit Reopen last session only.  
**Authority:** Recovered original post-C3 audit scope; Phase 0 Continuity design and
four amendments accepted; Decision 6 authorizes this binding roadmap document;
Increments A–C accepted/integrated; researcher confirmed desktop GUI Continuity
and the S10 geometry correction.  
**Related:** [`active_development_priority.md`](active_development_priority.md),
[`d0_workspace_architecture.md`](d0_workspace_architecture.md),
[`product_quality_sprint_3_closure_review.md`](product_quality_sprint_3_closure_review.md),
[`product_quality_sprint_5_discovery_and_ui_consistency.md`](product_quality_sprint_5_discovery_and_ui_consistency.md).

Do **not** mark the S10 Bulk Review MVP complete. Do **not** begin Product
Quality Sprint 5 implementation from this document. Do **not** create a release
tag from this closure.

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
| Human / operator Continuity acceptance | Completed in **Increment C** |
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

**Increment B status: accepted and integrated** against baseline
`71af976750e0489077a0e98bada34b79fb7e7acf`.

| Validation | Outcome |
| --- | --- |
| Focused Continuity reopen suite (`tests/ui/test_continuity_reopen_last_session.py`) | **22 passed** |
| Failure-safety fault injection (`tests/ui/test_continuity_reopen_failure_safety.py`) | **4 passed** — before D0; after D0 before destination; mid destination open; partial `activate_recent` |
| Combined Continuity A+B suites (reopen + failure-safety + Continue) | **37 passed**, process exit **0** |
| Session E restart/reopen smoke | **Passed** (`test_session_e_restart_reopen_smoke`) |
| UI screenshot | `_pq_sprint4_increment_b_reopen_ui.png` — path is `C:/behavior_suite/test_cases/E_full_session_integration` only (no private lab paths) |
| Scientific processing / draft / WriterLock | No science module changes; reopen/Continue spies confirm no runner/draft launch |
| Optional run-id hints | **Still deferred** (not in Increment B) |
| Human / operator Continuity acceptance | Completed in **Increment C** |
| Next planned increment | **Increment C** completed; Product Quality Sprint 5 not started |
| Qt teardown debt | Preserved / unresolved (some GUI suites may still exit **-1073740791** after pass) |
| S10 Bulk Review MVP / remaining functional human acceptance | **Not complete**; not claimed by Increment B |

#### Failure-safety evidence (pre-integration correction)

Fault injection demonstrated that best-effort recovery after a partial
`activate_recent` mutation could silently fail: page discovery soft-locked
immediately after D0 activate, so restoring the prior workspace via
`open_session_path` was blocked and suppressed, leaving WorkspaceContext /
bound page on the Continuity target while Continuity itself was correctly
left untouched. Destination-open failures after a successful D0 activate were
also uncaught and did not invoke recovery.

**Smallest correction applied (no transaction framework):**

1. Catch destination-open failures after D0 activate and invoke the same
   fail-closed restore path (Continuity still written only on full success).
2. Reopen recovery restores the prior root with a soft-nav bypass
   (`page_task_running=False`) while still respecting hard locks.
3. Force-rebind the prior visible page onto the restored root so soft-busy
   sync skips cannot leave the active subsystem bound to the aborted target.

**Actual limitations retained:**

- Ephemeral legacy catalogs remint `session_id` on reopen; durable identity is
  the session/discovery root. Continuity is rewritten with `remember_current()`
  only after a fully successful reopen.
- Hard-locked S2/S4 still blocks both reopen and recovery.
- No general multi-step transaction / rollback framework was introduced.
- Qt native teardown aborts remain disclosed debt; S10 functional human
  acceptance remains open.

#### Accepted minimal persistence decisions (Increment B)

| Decision | Resolution |
| --- | --- |
| QSettings key / schema | `workspace/continuity_resume_v1` / `continuity_resume_v1` — separate from `RecentTargetEntry` / `workspace/recent_targets_v1` |
| Persisted fields | Session identity + required roots (`project_id`, `session_id`, optional `subsession_id`, `analysis_target_id`, `project_root`, `session_root`, `discovery_root`, `display_name`, optional `catalog_path`); `last_subsystem` (`s1`–`s10`); optional `s10_workspace` (`timeline` / `gallery` / `bulk_review` / `publish_export`); `updated_utc` |
| Explicitly not persisted | Scientific run-id hints; draft identity / WriterLock; journal; pending scientific ops; gallery filters; arbitrary widget state |
| Update triggers | Successful session bind (identity; keep subsystem when same session, else current page); successful `open_*` / S1 navigation; valid S10 view-mode changes for the matching session. Never overwrite a valid Continuity record from a failed/blocked open. |
| Reopen UX placement | Existing `WorkspaceSelectorBar` session-selection row: **Reopen last session** button beside **Open recent**, plus compact “Last session: …” summary. No separate startup screen. |
| Restore path | Validate Continuity → `propose_restore` → `activate_recent` (`restore_selection`) → existing `MainWindow.open_*` → ordinary destination discovery → S10 workspace restore or Detailed Timeline fallback |
| Startup | W4(c) preserved: Continuity is remember-only; launch never auto-activates |
| Failure | Missing/malformed/unsupported payload → treat as absent; missing roots → existing-style warning + Browse/Open recent recovery; failed reopen restores prior workspace (soft-nav bypass + force page rebind after partial D0 activate; Continuity written only on full success); hard-nav locks respected |
| Science / S10 safety | Reopen never starts runners, never opens automated S10 packages, never acquires draft/WriterLock |

### Increment C — Cross-subsystem integration + operator acceptance

| Item | Plan |
| --- | --- |
| Modules | Docs/checklists; optional smoke script; no science changes |
| Dependencies | A + B |
| Tests | Broader GUI/nav suite; operator checklist below |
| Acceptance | Lab traversal + failure scenarios signed; S10 Bulk Review MVP still not claimed complete |

**Increment C status: accepted and integrated** against baseline
`3403c1359b70e397ac9d6afd41a642ea0413b89e`.

| Validation | Outcome |
| --- | --- |
| Combined Continuity A+B suites (Continue + Reopen + failure-safety) | **37 passed**. Process may still abort after pass (`-1073740791`); assertions completed. Not classified as a clean successful process exit when the native abort occurs. |
| Session E Continue traversal / restart-reopen smoke | Assertions passed under Continuity coverage |
| S1–S4 navigation / S4–S8 cancellation GUI | Previously verified during Increment C preparation; S4–S8 cancellation exited **0** |
| S10 Bulk Review MVP / remaining functional human acceptance | **Not complete**; not claimed by Increment C |
| Human / operator Continuity acceptance | **Accepted** by the researcher on the desktop GUI, including S4→S10 Continue and Reopen last session |
| Geometry defect found during walkthrough | S10 right-edge clipping; corrected as presentation-only maintenance (below) |
| Optional run-id hints | **Still deferred** |
| Qt teardown debt | Preserved / unresolved |
| Next planned product-quality track | Product Quality Sprint 5 — **not started** |

Researcher confirmation: the desktop GUI works correctly, including the S10
geometry correction and the Continuity workflow.

### S10 workspace geometry correction (presentation-only maintenance)

During the Increment C desktop walkthrough, the researcher reported that
entering S10 or switching Detailed Timeline / Gallery / Bulk Review / Publish
could clip the right side of the interface until restore/maximize. Root cause
was inflated shell minimum width from presentation size hints, not a missing
resize and not a scientific or Continuity contract change.

Accepted presentation-only correction against the Increment C baseline:

| File | Change |
| --- | --- |
| `src/ui/workspace/selector_bar.py` | Status / Continuity labels and recent-session combo no longer force full path text into the shell minimum width; full text remains on the tooltip |
| `src/ui/main_window.py` | Page stack size hints come from the **current** page only |
| `src/ui/pages/behavioral_review_page.py` | Combos may shrink; Bulk controls use two compact rows; layout is recalculated on S10 show, workspace switch, and discovery expand/collapse |
| `tests/ui/test_s10_workspace_geometry_activation.py` | Session E Windows geometry regression |

Presentation-only review of the correction diff confirmed:

- No scientific pipeline, eligibility, journal, draft, WriterLock, publish, or
  Continuity persistence changes.
- Four-workspace layout, Timeline splitters, Gallery/Bulk full-width
  presentation, collapsed Advanced Contact/SBS, and existing playback / marking
  / approval controls are preserved.
- Bulk Review control relocation keeps the same widgets and signals; only the
  layout row assignment changed.
- Combo shrink policies change displayed minimum size only; item identities and
  selection handlers are unchanged.

| Geometry validation | Outcome |
| --- | --- |
| `tests/ui/test_s10_workspace_geometry_activation.py` | **1 passed**, process exit **0** |
| Windows Session E maximized / 1366 / 1920 activation and workspace switches | Right edge remained inside the allocated window after the correction |
| Researcher desktop GUI | **Accepted** |
| Residual Bulk minimum height | **Open limitation** — Bulk cannot realize a 768 px-tall window (min height **843**; higher with discovery expanded) |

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

Human / operator Continuity acceptance is **complete**. The researcher
confirmed the desktop GUI Continuity workflow and the S10 geometry correction.

---

## Sprint closure

**Product Quality Sprint 4 is complete and accepted.**

Delivered:

1. Increment A — session-preserving Continue from S4 through S10.
2. Increment B — explicit Reopen last session with Continuity QSettings and
   fail-closed reopen recovery.
3. Increment C — cross-subsystem verification and researcher Continuity
   acceptance on the desktop GUI.
4. Presentation-only S10 workspace geometry correction so the accepted
   four-workspace layout fits the allocated window.

This closure does **not** start Product Quality Sprint 5 and does **not** mark
the S10 Bulk Review MVP complete.

### Remaining limitations (explicitly not closed)

| Limitation | Classification |
| --- | --- |
| S10 Bulk Review minimum-height constraint on smaller screens | Bulk minimum height remains **843** (higher if discovery is expanded), so Bulk cannot realize a 768-tall window. Width fitting was corrected; height remains disclosed. |
| Known native Qt teardown aborts | Residual harness / process-exit debt, including runs that pass assertions then exit **-1073740791**, and the mid-test abort of `test_open_in_editor_and_conflict_navigate_to_timeline`. Do **not** classify those runs as passed process executions. |
| Deferred optional run-ID hints | Continuity remains session-only. Optional revalidated run-id hints were approved as a later add-on and were not implemented in Sprint 4. |
| Outstanding S10 Bulk Review functional human acceptance | Remaining Sprint 5C functional human GUI obligations stay **open**. Layout / Continuity / geometry acceptance is not S10 MVP completion. |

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

## Implementation-facing decisions (settled for Increment A / B)

| Decision | Resolution | Applies |
| --- | --- | --- |
| S4→S5 Continue enablement | Available whenever a valid session is bound and S4 is idle. Completed S4 output is **not** required. S5 remains scientifically independent of S4. | Increment A |
| S9→S10 landing workspace | Always land in **Detailed Timeline** (layout only; no draft / WriterLock). | Increment A |
| Continuity transfer mode for A | **Session-only** context transfer. Defer optional run-id hints; do not introduce their persistence or selection machinery in Increment A. | Increment A |
| Reopen last session UX placement | In the existing `WorkspaceSelectorBar` beside **Open recent**, with a compact Continuity summary label. Keep Browse / Open recent unchanged. No separate startup screen. | Increment B |
| Continuity persistence payload | Separate versioned QSettings record `workspace/continuity_resume_v1`; identity roots + last subsystem + optional S10 workspace only. | Increment B |
| Continuity transfer mode for B | Still **session-only** for reopen. Optional run-id hints remain deferred. | Increment B |
| Invalid S10 workspace on reopen | Fall back to **Detailed Timeline**. | Increment B |

Previously settled for this design lock:

- Separate Continuity QSettings payload; keep `RecentTargetEntry` free of run ids.
- Session-only default transfer; optional run-id hints with revalidation (post-A/B).
- Increment boundaries A → B → C as above.
- Binding roadmap documentation authorized (Decision 6).
