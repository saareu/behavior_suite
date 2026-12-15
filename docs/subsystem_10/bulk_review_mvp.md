# Subsystem 10 — Bulk Behavioral Review MVP

**Status:** Increment 1A **architecturally accepted**. Increment 1B **architecturally accepted**. Increment 1C **architecturally accepted**. Increment 1D **architecturally accepted**. Increment 1E **architecturally accepted**. Increments **1A–1E complete**. **Sprint 1 — Bulk Review Core — complete** (headless Core acceptance only). **Sprint 2 — Animated Label Gallery — architecturally accepted and complete** (read-only presentation-only GUI). **Sprint 3 — Interactive Bulk Review — architecturally accepted and complete** after integration (interactive marking/approval/async GUI wiring). **Sprint 4 — Focal Identity & Crop — architecturally accepted and complete after successful integration** (presentation-only; Case B/G crop-safety corrections included). **Sprint 5D.1 — D1 reapproval authority correction — accepted and integrated**. **Sprint 5B — automated laboratory acceptance — complete / accepted** (API laboratory validation). **Sprint 5C — human layout / Timeline UX — accepted** (four-workspace + Detailed Timeline refinements; Scientific Core unchanged); **remaining Sprint 5C functional human GUI obligations — not verified**. Entire Bulk Review MVP remains **incomplete**. Do **not** mark the entire Bulk Review MVP or S10 complete. Do **not** claim unperformed Sprint 5C functional workflow tests passed.

**Architectural acceptance (Increment 1E):** accepted against start baseline `b12517f4aa00c33fe7bf1b092fd8e3286d51269b`.

**Sprint 2 start baseline:** `2fbac5fd9dac328dec35c1c25c515589c0d9b585` (Sprint 1 Core on remote main). Sprint 2 is **architecturally accepted and complete** after integration (shared scheduler stall correction + elapsed-time playback included).

**Sprint 3 start baseline:** `407aa599f6f0a3a7190231fb881084163ec4d9d4` (Sprint 2 closure on integrated main). Sprint 3 is **architecturally accepted and complete** after integration.

**Sprint 4 start baseline:** `e2f79d224623bc00be0882c5b2059a86291dcecf` (Sprint 3 closure on integrated main). Sprint 4 is **architecturally accepted and complete after successful integration**.

**Sprint 5D.1 / 5B integration baseline:** `ecf1a2e3b77aa549b15fe8c8b6299ada08ff79ab`. Acceptance record: [`../roadmap/bulk_review_sprint5b_5d1_acceptance.md`](../roadmap/bulk_review_sprint5b_5d1_acceptance.md).

**Sprint 5C layout / Timeline UX baseline:** `36e7397756d3fbb4e47a76df83b193c3dc445b0e`. Acceptance record: [`../roadmap/bulk_review_sprint5c_layout_acceptance.md`](../roadmap/bulk_review_sprint5c_layout_acceptance.md).

**Date:** 2026-12-15  
**Baseline (1E start):** `b12517f4aa00c33fe7bf1b092fd8e3286d51269b` (integrated 1D on remote main)  
**Scope (1E):** Profile sequential reference; scoped batch regeneration for consecutive bulk removal/restoration exclusive writes; paired sequential↔optimized equivalence; measured performance evidence; headless Core acceptance scenario; retain all 1A–1D safety/authority contracts.  
**Non-scope (1E / Sprint 1 closure):** Animated Label Gallery (Sprint 2); Interactive Bulk Review UI (Sprint 3); Focal Identity/Crop (Sprint 4); laboratory MVP acceptance (Sprint 5); global replay redesign; new journal/artifact formats; new locking; Force Override; ownership re-bind; multi-session review; Product Quality Sprint 4; S8/S9 mutation.

Binding decisions: Phase 2 Architecture Report + Final Architecture Addendum (accepted), including scientific residual `undefined` + `undefined_reason="manually_removed"`. Increments 1A–1D remain the scientific sequential reference; 1E adds an internal regeneration strategy without weakening accepted safety guarantees.

Frozen deferred MVP items remain: **U2** reciprocal tools; **U3** `uncertain`; **U6** reviewed CSV/media exports; **U12** stale-parent publish prohibited; **U15** ordinary Reject status-only.

---

## 1. Purpose and scope

Bulk false-positive review lets a researcher mark exclusive automated detections as rejected or retained **by label**, across both focals, then apply scientific removals only on explicit whole-label approval.

| In scope (MVP) | Out of scope |
| --- | --- |
| Exclusive automated S9 bout inventory | Contact / Side-by-side parallel channels |
| Source-derived exclusive labels including `engaged` and `mutually_disengaged` | Hardcoded detector allowlists |
| Scientific removal residual via reviewed `undefined` + `manually_removed` | Replacing removals with `mutually_disengaged` |
| Distinction from ordinary gallery Accept/Reject | Reinterpreting historical Reject as label clear |
| Immutable S8/S9 automated science | Rerunning or modifying S8 arbitration |
| Pending reject/restore staging in draft sidecar (1B) | Treating pending marks as scientific acceptance |
| First-time whole-label Approve Label (1C) | Force Override / selective global undo |
| Reopen / reapprove / compensating restore (1D) | Animated gallery / Bulk GUI (Sprint 2+) |
| Scoped batch regeneration + paired equivalence (1E) | Global replay redesign / new journal formats |

`undefined` exclusive bouts are **not** bulk-reviewable positives (they are residuals, including post-removal).

---

## 2. Reviewed-only `undefined_reason` extension

Automated S8 publish semantics are unchanged:

| Path | `behavior_label` | `undefined_reason` | Notes |
| --- | --- | --- | --- |
| S8 finalize (automated) | `undefined` | `unresolved_invalid_evidence` | Weak/unresolved evidence; exclusive `pred_*` = 0 |
| Ordinary S10 `set_exclusive_label→undefined` | `undefined` | `manual_review` when empty | Historical ordinary edit stamp; **unchanged** |
| Bulk scientific removal (Approve Label, 1C) | `undefined` | `manually_removed` | Researcher rejected classification without assigning an alternative; `label_reconstruction=manual_review`; exclusive `pred_*` = 0 |

Preserve the distinction:

- `unresolved_invalid_evidence` — automated evidence cannot support a classification.
- `manually_removed` — researcher rejected an automated classification without assigning an alternative.

Do **not** retroactively reinterpret undocumented historical `manual_review` reasons as `manually_removed`.  
Do **not** introduce a new ethogram label.  
Do **not** change `hierarchy_residual_kind` on manual removal in MVP.  
Ordinary status **Reject** remains status-only (U15/R8) and is **not** scientific bulk removal.

---

## 3. Ordinary Reject vs scientific bulk removal

| Concern | Ordinary Reject | Scientific bulk removal |
| --- | --- | --- |
| Mechanism | `set_bout_review_status(rejected)` | Framewise `set_exclusive_label(undefined)` with `undefined_reason=manually_removed` on Approve |
| Ethogram labels | Unchanged | Cleared to residual `undefined` |
| Timing | Immediate status overlay | Only on whole-label Approve |
| Authority | Status overlay / journal status ops | Active correction journal |

---

## 4. Automated S8/S9 immutability

- Bulk Review never rewrites S7/S8/S9 trees.
- Inventory reads packaged S9 exclusive bouts under existing eligibility and digest pins.
- Publication, CSV V1/V2, PI, and overlay contracts remain compatible; schemas are not silently widened for exports in 1A–1C.

---

## 5. Single-session workflow (Phase 2 agreed)

Shared S10 page chrome (session / S9 source / draft / publish) plus three modes:

`Detailed Timeline | Detailed Gallery | Bulk Review`

Bulk workspace:

1. Open eligible S9 package + working draft (existing pins/locks).
2. Build immutable automated exclusive task inventory for the package.
3. Select a reviewable exclusive label (source-derived; includes MD/engaged; excludes Contact/SBS/`undefined`).
4. Mark pending reject/restore per task in a draft sidecar (**not** scientific mutation) — **Increment 1B**.
5. **Approve Label…** confirms whole-label scope (both focals, all tasks of that label). Conflicts block the entire approval; no partial apply — **Increment 1C**.
6. On success: one undo-group journal commit writes removals + retained acceptances + approval marker; then sidecar approval cache updates.
7. **Reopen Label** / **Reapprove Label** with compensating restoration/removal events — **Increment 1D**.
8. Publish remains journal-committed science only; pending sidecar marks are not published science.

---

## 6. Sprint 1 increments

| Increment | Scope | Status |
| --- | --- | --- |
| **1A** | Scientific contract docs; reason-aware reviewed handling; stable task inventory + tests | **Architecturally accepted** |
| **1B** | Pending decision sidecar; reopen staging; journal-derived approval detection / reconcile helpers; live write-time WriterLock ownership | **Architecturally accepted** |
| **1C** | First-time Approve Label; conflict scan; scientific removals + retained acceptances + marker; one-group commit; D1–D4 + Undo/Redo durable-cursor closure | **Architecturally accepted** |
| **1D** | Scientific reopen/reapprove; compensating restoration; journal ownership; conflict policy; undo/redo/restart reconciliation | **Architecturally accepted** |
| **1E** | Scoped batch regeneration + paired sequential equivalence; headless Core acceptance evidence | **Architecturally accepted** |

**Sprint 1 — Bulk Review Core — complete** (Increments 1A–1E). This is headless Core acceptance, not GUI or laboratory acceptance. **Sprint 2 — Animated Label Gallery — architecturally accepted and complete** (read-only presentation only). **Sprint 3 — Interactive Bulk Review — architecturally accepted and complete** after integration (interactive marking/approval/async GUI wiring; not laboratory MVP acceptance).

Do **not** mark the entire Bulk Review MVP complete. **Sprint 4 — Focal Identity & Crop** is **architecturally accepted and complete** after integration (see §12D). **Sprint 5B** automated laboratory API acceptance is **complete** (see §12E); **Sprint 5C** human layout / Timeline UX is **accepted** (see §12F); remaining Sprint 5C functional human GUI obligations are **not verified**.

---

## 7. Modules

Package: `src/behavioral_review/` (Qt-free).

| Module | Role |
| --- | --- |
| `contracts.py` | Reviewed `undefined_reason` vocabulary; bulk inventory + decisions schema stamps; evidence `manual_removal`; `OP_BULK_LABEL_APPROVAL` in `KNOWN_OPS` / `MARKER_OPS` |
| `undefined_reasons.py` | Reason normalize/classify; evidence mapping; QC summary helper |
| `apply.py` | Ordinary undefined stamp unchanged; bulk removal may request `manually_removed` + `expected_label` precondition; 1E `regeneration_strategy` (`sequential` reference / default `batch_bulk_framewise`) |
| `ethogram.py` | Display evidence: `manually_removed` ≠ unobserved automation |
| `qc.py` | Additive reason-aware undefined summaries; total-label coverage preserved |
| `bulk_tasks.py` | Immutable automated exclusive task inventory (1A); duration_asc/desc presentation sorts |
| `bulk_focal_display.py` | Sprint 4 presentation-only lineage pose pin, fixed crop, focal halo composition |
| `bulk_gallery.py` | Sprint 2 read-only BulkTask→GalleryCard adapter + presentation/query helpers |
| `bulk_interactive.py` | Sprint 3 Qt-free presentation projection + pending-publish warnings (no scientific authority) |
| `bulk_decisions.py` | Sparse pending decision store + sidecar persistence + approval-boundary helpers + journal epoch extraction (1B/1C) |
| `bulk_apply.py` | First-time whole-label Approve Label API (1C); measured regeneration counts (1E) |
| `bulk_reopen.py` | Reopen / reapprove / validity / ownership / reconciliation (1D); measured regeneration counts (1E) |
| `editing.py` | Session projection rebuild honors regeneration strategy (1E internal; not a user-facing mode) |
| `ui.pages.behavioral_review_page` / controller | Third workspace **Bulk Review** (Sprint 2 gallery + Sprint 3 interactive wiring) |
| `ui.widgets.bulk_label_gallery_view` | Animated label gallery cards, density, expand dialog, mark controls |

### Primary entry points

```text
build_bulk_task_inventory(behavior_bouts, *, package_run_id, package_dir=None, query=None)
    -> BulkTaskInventory

BulkTaskInventory.by_label(label) / .by_focal(focal_id) / .apply_query(query)

BulkDecisionStore.open_for_draft(draft, inventory, *, writable=None) -> BulkDecisionStore
store.mark_rejected(task_id) / store.restore(task_id) / store.is_marked(task_id)
store.marked_tasks(label) / store.retained_candidates(label) / store.counts(label|None)
store.begin_reopened_staging(label, relative_to_epoch=..., seed_rejected_from_epoch=...)
store.finalize_after_committed_approval(behavior_name=..., committed_epoch=...)
derive_scientific_approval(...) / build_label_approval_views(...)
extract_structural_approval_epochs(events, *, require_complete_group=True)
extract_authoritative_approval_epochs(events, *, inventory=..., draft_pins=..., cursor_event_seq=...)
assert_approval_group_semantics(epoch, by_seq, *, inventory=..., draft_pins=..., cursor_event_seq=...)
build_proposed_approval_marker_payload(...)
build_reapproval_marker_payload(...)

approve_bulk_label(session, store, inventory, *, behavior_name) -> BulkLabelApprovalResult
reopen_bulk_label(session, store, inventory, *, behavior_name) -> BulkLabelReopenResult
reapprove_bulk_label(session, store, inventory, *, behavior_name) -> BulkLabelApprovalResult
inspect_bulk_label_review_state(session, store, inventory, *, behavior_name) -> BulkLabelReviewState
reconcile_bulk_decisions_after_cursor_move(session, store, inventory) -> dict
EditingSession.approve_bulk_label / reopen_bulk_label / reapprove_bulk_label
active_scientific_approval_for_label(session, *, behavior_name, inventory=None)
```

---

## 8. Task identity (inventory)

Durable task identity (immutable automated inventory):

```text
parent_package_run_id
+ source_bout_id          # source_s8_bout_id preferred; else package bout_id
+ source_bout_id_kind
+ channel=exclusive
+ focal_id + partner_id
+ behavior_name
+ start_sample_idx + end_sample_idx   # inclusive dense interval
```

- Never use gallery row index or regenerated `reviewed_bout_id` as sole durable identity.
- Duplicate/ambiguous encodings raise.
- Filters/sorts are presentation-only and do not change identities, pending decisions, or approval scope.
- No silent row truncation.
- Approve Label always consumes the **complete** label inventory across both focals (never a GUI-filtered subset as authoritative scope).

---

## 9. Increment 1B — decision store and persistence

### Pending versus applied

| Concern | Authority |
| --- | --- |
| A. Pending editable reject/restore marks | Sidecar `working/bulk_review_decisions.json` (staging only) |
| B. Applied scientific approval evidence | Active correction journal + cursor (authoritative) |
| C. Reopened label with new pending marks | Sidecar staging context relative to an earlier approval epoch; may coexist with an still-active journal epoch |

- An unmarked task is a **retained candidate**, not an accepted scientific bout.
- Sidecar `approval_state_cache` is reconstructible / derived. It must never independently establish completed scientific approval.
- `scientific_approval_from_sidecar_alone(...)` is always false by contract.

### Sparse decision representation

Per label, persist only `rejected_task_ids` (encoded `BulkTaskId` strings). Untouched tasks are retained by absence. Do not store a dense retained record for every task.

### Persisted schema (`behavioral_review_bulk_decisions_v1`)

Path: `{review_run}/working/bulk_review_decisions.json`

```json
{
  "schema_version": "behavioral_review_bulk_decisions_v1",
  "review_run_id": "...",
  "parent_package_run_id": "...",
  "parent_package_manifest_sha256": "...",
  "parent_sync_index_sha256": "...",
  "parent_behavior_bouts_sha256": "...",
  "labels": {
    "approach": {
      "behavior_name": "approach",
      "rejected_task_ids": ["pkg|source_s8_bout_id|...|approach|10|20"],
      "staging_mode": "initial",
      "relative_to_approval_epoch_id": null,
      "approval_state_cache": "pending",
      "updated_at_utc": "..."
    }
  },
  "approval_epochs_cache": []
}
```

`staging_mode` ∈ `{initial, reopened}`.  
`approval_state_cache` ∈ `{unreviewed, pending, approved, reopened}` (cache only).

### Ownership and WriterLock

Approved Increment 1B decisions remain binding for 1C:

- Live write-time ownership validation for sidecar writes.
- Writable stores bound to authorizing acquisition `holder_id`.
- Journal remains scientifically authoritative.

### Scientific isolation (pending marks)

Mark/restore must not append correction events, rebuild projection, change labels/statuses, mutate S8/S9, or publish.

---

## 10. Increment 1C — first-time Approve Label

### Public API

`approve_bulk_label(session, store, inventory, *, behavior_name) -> BulkLabelApprovalResult`

Requires:

- One valid writable draft on `EditingSession` with live WriterLock.
- One source-bound `BulkTaskInventory` matching the decision store.
- One authorized writable `BulkDecisionStore` bound to the same draft/acquisition.
- One reviewable behavior label present in the complete inventory.

Returns structured evidence: label, epoch id, task counts, affected directional sample counts, undo-group id, committed event-seq range, conflicts/validation errors, timing breakdown, sidecar reconciliation status.

### Preconditions (fail closed before durable science)

- Draft writable; live WriterLock; authorizing + on-disk `holder_id` match.
- Inventory / store / draft pins and parent digest pins agree.
- Open source currently eligible; behavior reviewable and present.
- Rejected task ids ⊆ complete label inventory; no duplicate/ambiguous identities.
- No active applied approval for that label (reapproval is 1D — refused explicitly).
- First-approval conflict scan passes for every task in the complete label inventory.

**Live eligibility (D1):** every `verify_parent_pins()` mismatch is blocking, including
`Parent S9 current eligibility failed: …`. `parent_currently_eligible=False` and
indeterminate pin reports fail closed. Cached open-time eligibility must not
substitute for live authorization. The same live parent check is repeated
immediately before journal commit after projection preview. Synthetic fixtures
must keep `patch_s9_currently_eligible` active through approval/publish
(`hold_s9_currently_eligible` / `_open_1c`); production has no text-based
eligibility exception filter. U12 stale-parent publication rules and nested
S8/S9 validation contracts are unchanged.

### First-approval conflict checks

For each automated task, resolve focal/partner direction and inclusive dense interval in the current working projection:

- Intended exclusive cells exist unambiguously (exact inclusive row coverage).
- Expected automated exclusive label still matches all cells.
- No overlapping prior exclusive edit (including same-value manual writes).
- Retained status targets resolve unambiguously after removals (prefer `source_s8_bout_id`).
- Contact/SBS edits are **not** exclusive-cell ownership conflicts.

Any unresolved conflict blocks the **entire** label. No partial scientific application. Pending decisions remain intact.

### Scientific event compilation (one undo group)

Order:

1. **Removals** for every rejected task: `set_exclusive_label → undefined` with payload  
   `{undefined_reason: manually_removed, expected_label: <behavior>, bulk_removal: true, bulk_task_id, residual_representation}`.
2. **Retained acceptances**: `set_bout_review_status(accepted)` targeting stable `source_s8_bout_id` when unambiguous, with bulk-specific task-binding payload (`bulk_task_id`, geometry/label pins). Ordinary historical status events without that payload remain valid status ops and do not establish bulk approval authority.
3. **Approval marker**: `bulk_label_approval_marker` completing the group.

Supported extremes:

- Zero rejected: accepts + marker only.
- All rejected: removals + marker only.

### Marker contract (`behavioral_review_bulk_label_approval_marker_v1`)

Op: `bulk_label_approval_marker` (registered in `KNOWN_OPS` / `MARKER_OPS`).

Payload fields:

- `schema_version`, `marker_kind`, `op`
- `epoch_id`, `behavior_name`, `review_run_id`, `parent_package_run_id`
- `undo_group_id`, `first_event_seq`, `last_event_seq`
- `rejected_task_ids`, `retained_task_ids`, `n_rejected`, `n_retained`
- `inventory_package_run_id`
- `residual_representation` (`behavior_label=undefined`, `undefined_reason=manually_removed`, `label_reconstruction=manual_review`, exclusive pred clear-to-zero, hierarchy residual preserve)

Marker alone does **not** mutate science or regenerate geometry.

**Structural vs semantic authority (D2):**
- `extract_structural_approval_epochs` validates dense seq coverage, shared undo group, marker last, and removal/accept **counts** only. Structural candidates are not scientific authority.
- `extract_authoritative_approval_epochs(..., inventory=..., draft_pins=..., cursor_event_seq=...)` requires immutable inventory context and runs `assert_approval_group_semantics`: rejected removals bind by `bulk_task_id` + behavior/geometry/residual/`manually_removed`; retained acceptances bind by `bulk_task_id` + target bout lineage/geometry; rejected∪retained equals complete label inventory; draft/source pins and residual constants agree; required events lie under the active committed cursor. Event-only calls without inventory fail closed (`()`).
- Historical applied approval (active complete group under cursor) is distinct from later projection validity after detailed edits (Increment 1D).

### Atomicity and failure behavior

1. Validate + conflict scan + compile + projection preview **before** durable journal commit.
2. **Durable `journal_cursor.json` replacement** is the scientific commit boundary (not optimistic in-memory cursor advance).
3. Sidecar approval-cache reconciliation runs **only after** successful durable journal commit.
4. Pre-commit failure → no partial approval, no advanced cursor, pending intact.
5. Post-commit sidecar / projection / session failure after durable cursor success → report `scientifically_committed=True` with distinct post-commit error; do not retry/duplicate science; recover from authoritative committed journal evidence.
6. If durable outcome cannot be determined → fail closed as uncertain; require reopen/reconcile; do not auto-retry or claim committed/uncommitted without evidence.
7. Existing journal orphan-tail recovery preserved (interrupted append beyond durable `redo_high_water_seq` discarded on reopen; same-session cursor-replace failure truncates orphan JSONL when possible).

**Final write authorization (D4):** `commit_prepared_event_group` binds a live `pre_append_authorize` hook invoked inside `EventJournal.append_events` immediately before durable JSONL write. Checks: writable draft context, `WriterLock.is_held`, on-disk holder identity, original authorizing acquisition `holder_id`, same draft/decision store (+ pin freshness when a store is provided), and prepared journal cursor / redo high-water binding so obsolete plans cannot commit after intervening undo/redo. A released, superseded, or reacquired lock does not authorize a previously prepared operation. Guarantees are those of the existing WriterLock contract (no global locking redesign).

**Durable cursor reporting (D3):** candidate cursor state is installed in memory only after successful durable replace. Cursor replace failure restores prior in-memory cursor/events and truncates the orphan JSONL tail when possible; `scientifically_committed` remains False. Confirmed durable commit vs confirmed failure vs uncertain outcome are distinguished using on-disk cursor evidence.

### Undo / redo / restart

Undo and redo use the **same durable-cursor principle** as append:

1. Construct a candidate cursor (undo moves `cursor_event_seq` left by one `undo_group_id`; redo moves it right within `redo_high_water_seq`).
2. Persist the candidate via the existing atomic temp→`os.replace` write of `journal_cursor.json`.
3. Install the candidate in memory **only after** that durable replace succeeds.
4. If the cursor write fails (temp write or replace), previously committed in-memory and on-disk cursors remain unchanged; scientific projection, review statuses, and derived applied approval stay authoritative for the prior committed cursor. Ordinary undo/redo grouping semantics are unchanged.

Failure / recovery:

- **Confirmed unsuccessful** undo/redo (cursor write raised before install) → safe to retry; no durable cursor change; pending decisions are not discarded.
- **Confirmed durable** undo/redo followed by later projection/session failure → do **not** report that the cursor operation failed to commit; reconstruct from the durable cursor via full draft reopen (`EditingSession.open_draft`); do not automatically repeat the operation.
- Failed undo leaves previously committed scientific approval active; failed redo leaves the previously undone state authoritative and must not expose an uncommitted approval projection as scientific truth.

Nominal behavior:

- Whole-group undo restores pre-approval projection and review statuses and removes active authoritative approval.
- Whole-group redo reapplies the complete approval.
- Reopening / reloading the journal reconstructs applied approval from committed complete groups.
- Supported full draft reopen is `EditingSession.open_draft(review_run_dir)` (not `EventJournal.open` alone). Verification exercised successful full reopen after approval on local Windows NTFS `tmp_path`.
- Selective undo of older approvals over later detailed corrections is out of scope.

**Remaining limitations carried into 1D:** no selective undo of arbitrary older approvals over later unrelated work except via whole-group undo of the latest reapproval/approval group; no generalized multi-file transaction beyond atomic cursor replace; Force Override is intentionally absent.

### Historical approval vs later detailed edits

An active journal approval marker means a complete committed approval group remains active under the cursor. It does **not** prove that every currently reviewed bout still matches the original approval intent after later detailed edits. Ordinary detailed `set_exclusive_label` / status voiding (including R9 status Reject) continue to append after the approval group. Increment 1D separates historically applied evidence from current projection validity and from editable reopened staging.

### Publication compatibility

Publication eligibility rules are unchanged. Published artifacts reflect committed journal science only. Pending sidecar marks never become accepted science. Contact/SBS remain outside bulk review.

**Exact fixture limitations:** synthetic mini-packages remain ineligible without test-only `patch_s9_currently_eligible` / `hold_s9_currently_eligible`. Those patches are not laboratory end-to-end acceptance evidence and do not claim NAS validation or measured batch-regeneration performance.

### Performance note (superseded by Increment 1E)

1C originally used the sequential replay/regeneration path (`regeneration_count_estimate ≈ n_rejected` framewise removals). Increment 1E retains that path as the scientific reference (`regeneration_strategy="sequential"`) and adopts scoped batch regeneration by default. See §12.

---

## 11. Increment 1D — Reopen, Reapprove, Conflicts, Recovery

### Explicit state separation

| Concept | Authority | Type |
| --- | --- | --- |
| A. Historically applied approval evidence | Active committed journal epochs | `AuthoritativeApprovalEpoch` via `applied_approval` |
| B. Current scientific validity of that approval | Projection + later active journal events | `BulkApprovalValidityResult` |
| C. Editable pending reopened decisions | Sidecar staging relative to one epoch | `BulkPendingReopenState` |

`BulkLabelReviewState` exposes A/B/C together without collapsing them into ambiguous booleans. Sidecar state alone never establishes scientific approval (`scientific_approval_from_sidecar_alone` remains false). Reopening does **not** undo committed science.

### Public reopen API

`reopen_bulk_label(session, store, inventory, *, behavior_name) -> BulkLabelReopenResult`

- Resolves the latest active authoritative applied epoch for the label.
- Initializes editable staging via `begin_reopened_staging` relative to that epoch.
- Reconstructs prior rejection intent from journal epoch evidence when pending marks are empty.
- Preserves existing pending marks; repeated reopen for the same epoch is idempotent (`already_reopened=True`) and does not discard edits.
- Persists under live WriterLock authorization.
- Does **not** append scientific events, advance the journal cursor, rebuild projection, or change labels/statuses/predictions.
- Missing / incompatible / retargeted epoch intent fails closed.

### Public reapprove API

`reapprove_bulk_label(session, store, inventory, *, behavior_name) -> BulkLabelApprovalResult`

Requires reopened staging relative to the active applied epoch. Operates on the complete selected-label inventory across both focals.

Derived groups:

| Group | Action |
| --- | --- |
| Previously rejected → newly retained | Restore (compensating exclusive write) |
| Previously retained → newly rejected | Remove (`manually_removed` residual) |
| Previously rejected → still rejected | Validate existing removal + carried-forward evidence |
| Previously retained → still retained | Validate classification / acceptance; emit acceptance only if needed |

Unchanged valid reapproval is a **no-op** (`operation_kind="unchanged_noop"`; no new journal group). It still:

- Re-validates live source eligibility/pins, WriterLock + original holder, applicable authoritative base epoch, current journal cursor/redo, pending intent snapshot, and complete current scientific validity.
- Finalizes reopened staging via `BulkDecisionStore.finalize_after_committed_approval` against the **existing** authoritative epoch.
- Reconciles the sidecar approval cache against that epoch.
- Reports `scientifically_committed=False`, `sidecar_reconciled=True`, retains the existing applied epoch id, and clears pending-reopened presentation.
- Does **not** append scientific events, append an approval marker, advance the journal cursor, alter redo history, or rebuild projection merely to close staging.
- Does **not** introduce an approval marker solely to close unchanged staging.

If sidecar finalization fails: previously committed science is preserved; editable reopened staging is preserved or recovered in memory; the outcome is reported as a staging-finalization failure (not clean success, not a new scientific commit); safe retry is allowed once the outcome is established.

Compensating reapproval commits as **one undo group** via `commit_prepared_event_group`.

### Scientific restoration contract

Restoration event: `set_exclusive_label` → original automated label with payload:

- `bulk_restoration=true`, `bulk_task_id`
- `expected_label=undefined`, `expected_undefined_reason=manually_removed`
- `original_automated_label`, `prior_approval_epoch_id`, `prior_removal_event_seq`
- `label_reconstruction=manual_review`
- `restoration_representation` (`exclusive_pred_policy=sync_to_restored_label`, hierarchy residual preserve, manual-review provenance retained)

Restored classification remains a manually reviewed scientific outcome. Do **not** copy the entire original S8 row. Exclusive `pred_*` are synced to the restored label; `hierarchy_residual_kind` is unchanged; `undefined_reason` is cleared.

Removal semantics remain the accepted 1C contract (`undefined` + `manually_removed` + clear preds + preserve hierarchy residual).

### Journal-derived ownership (preservation vs mutation)

Distinguish **preserving** an already-valid scientific state from **mutating** that state:

| Intent | Ownership requirement |
| --- | --- |
| Unchanged rejected, and the exact directional interval already fully satisfies approved removal science | Preservation allowed **without** exclusive bulk-write ownership. Record `satisfied_removal_intent_preserved` (or `carried_forward_bulk_removal` when ownership remains). Do not emit a redundant removal. Do not manufacture/transfer bulk restoration ownership. Preserve the actual latest Detailed Review ownership for mutation purposes. |
| Restore / overwrite cells (including same-value later exclusive writes) | Require legitimate journal-derived bulk-removal ownership. Later overlapping exclusive corrections block unsafe restoration. A newer approval marker never resets last relevant scientific-write ownership. Carried-forward validation must not grant ownership that was lost. |

Full satisfaction of removal intent requires unambiguous evidence for:

- `behavior_label=undefined`
- `undefined_reason=manually_removed`
- required manual-review provenance (`label_reconstruction=manual_review`)
- exclusive `pred_*` cleared consistently with removal
- exact intended directional interval
- no incompatible scientific/geometry ambiguity

Matching label text alone is insufficient. Independent Contact/SBS edits are not exclusive ownership changes. Fail closed when mutation ownership cannot be established. No per-sample ownership columns, second history store, Force Override, or ownership re-bind.

### Conflict policy

Any unresolved scientific conflict blocks the **complete** reapproval. Pending marks remain intact. No Force Override. No silent overwrite. No automatic global undo of unrelated work.

Conflict classes / resolution paths:

| Class | Practical path |
| --- | --- |
| `resolvable_by_pending_intent` | Only when an actual pending-intent change can produce a scientifically valid complete approval (e.g. leave an ownership-superseded residual rejected instead of restoring) |
| `resolvable_by_detailed_or_undo` | Only when a supported Detailed Review correction and/or whole-group Undo can genuinely resolve the conflict |
| `not_safely_resolvable` | No supported safe resolution exists; report and stop |

Do **not** suggest a Detailed Review correction that would merely create another incompatible ownership event. Do not require ownership merely to preserve an already-valid unchanged rejection without mutation.

### Approval epoch / marker semantics

- First approval remains `behavioral_review_bulk_label_approval_marker_v1` (`approval_kind=first`).
- Reapproval uses `behavioral_review_bulk_label_approval_marker_v2` with:
  - `prior_epoch_id`
  - complete final `rejected_task_ids` / `retained_task_ids`
  - `newly_removed_task_ids`, `restored_task_ids`
  - `unchanged_rejected_task_ids`, `unchanged_retained_task_ids`
  - `newly_accepted_task_ids`
  - `carried_forward_evidence` (including preserved-residual evidence that does not claim false current bulk removal / false retained restoration ownership)
  - residual + restoration representations
  - draft/source pins, undo group, active event range
- **Validated latest-predecessor authority:** an existing/non-empty `prior_epoch_id` is insufficient. Chronological validation maintains the latest validated applicable epoch by label. Each v2 reapproval predecessor must:
  - exist in the applicable active journal prefix;
  - have already passed structural + contextual semantic authority validation;
  - match the same review run, pinned source, and behavior label;
  - precede the current reapproval group;
  - be the latest applicable authoritative epoch for that label at that historical journal position;
  - supply the exact prior complete intent used to derive transition sets (`newly_removed`, `restored`, carried rejected/retained).
- Do not use structurally parsed but semantically invalid epochs as predecessors. Later valid-looking markers cannot repair an invalid predecessor chain. Do not validate historical epochs against future journal events.
- A valid historical epoch does not lose historical applied authority merely because later legitimate Detailed Review changes affect **current** validity.
- Marker-only or count-matched unrelated events do not establish authority.
- Highest active `marker_event_seq` wins per label for current applied selection.

### Retained acceptance / R9

Retained targets resolve against the post-compensation projection. Restored tasks always receive explicit accepted status against the regenerated reviewed bout. Previously accepted tasks may retain a still-valid acceptance. If regeneration voids a required acceptance under R9, a new acceptance event is emitted. Ambiguous / unrelated regenerated bouts fail closed.

### Atomic commit and final authorization

Reuses the 1C prepared-group path for compensating reapproval. Before durable append: live WriterLock, authorizing + on-disk holder, draft/source pins, live parent eligibility, expected cursor/redo high-water, applicable base epoch, and pending-intent snapshot. Changed pending intent after preparation rejects the obsolete operation. Confirmed durable commit / confirmed failure / uncertain outcome remain distinguished; uncertain commits are not auto-retried. Sidecar finalize/reconcile for scientific reapproval runs only after durable scientific commit. Unchanged no-op finalization reuses the same sidecar atomic persistence / rollback / live-holder authorization without a journal commit.

### Explicit reconciliation obligations

`reconcile_bulk_decisions_after_cursor_move` remains the accepted explicit reconciliation API. Scientific operations (undo/redo/reapprove) are independently validated; GUI/controller automatic reconciliation is **not** implemented in 1D. **Future Bulk Review controller obligation:** after any relevant journal cursor move (undo, redo, draft reopen, or equivalent session restore) that may leave pending staging stale relative to journal authority, the controller **must** invoke `reconcile_bulk_decisions_after_cursor_move` before presenting editable Bulk Review state or accepting further pending/reapproval operations.

### Undo / redo / branch truncation / restart

| Scenario | Behavior |
| --- | --- |
| Undo first approval | Removes active epoch; restores pre-approval science; reconstruct pending from undone epoch when available |
| Redo first approval | Restores applied approval without duplicating events |
| Undo reapproval | Restores previous applied epoch + science; unrelated later approvals/corrections outside the undone group remain |
| Redo reapproval | Restores reapproval epoch + science |
| Pending reopened | Survives restart against the same base epoch; prior applied approval does not overwrite newer pending marks |
| Missing/superseded base epoch | Preserve pending; surface conflict; no silent retarget |
| Branch truncation | After undo + new commit, discarded redo epochs are not authoritative; do not invent pending for unavailable epoch intent |

`reconcile_bulk_decisions_after_cursor_move` implements deterministic precedence: preserve valid newer pending edits; preserve-but-flag staging tied to a missing base; reconstruct undone intent only when safe; never invent or silently discard valid pending.

### Failure recovery

Journal remains authoritative for applied science. Pending decisions remain authoritative only for editable staging. Sidecar failure after committed reapproval reports `scientifically_committed=True` with sidecar error; reopen recovers from journal. Interrupted append / failed cursor replace reuse accepted journal fault recovery. Do not duplicate committed groups or roll back unrelated events.

### Known limitations (1D)

- No Force Override / ownership re-bind / per-sample ownership columns.
- No selective global undo of arbitrary older groups while preserving later unrelated science beyond whole-group undo of the latest approval/reapproval.
- Synthetic eligibility patches remain test-only and are not laboratory acceptance evidence.
- Callers must discard/reopen `BulkDecisionStore` after WriterLock release/reacquire.
- Restoration fixture evidence uses the established 1C synthetic package: `hierarchy_residual_kind="engaged_valid"` on engaged cells (non-empty where the scientific contract already provides it). Approach cells remain empty residual-kind; no new residual-kind meanings were invented.
- Automatic GUI/controller reconciliation after cursor moves is deferred; explicit API only.

---

## 12. Increment 1E — Performance, batch equivalence, Core acceptance

### Sequential reference

The accepted 1C/1D scientific path remains available as
`regeneration_strategy="sequential"` on `replay_active_correction_chain` /
`EditingSession.set_projection_regeneration_strategy`. Under sequential replay,
every framewise journal op triggers one `regenerate_reviewed_bouts` call after
mutation (trim/split/merge also regenerate before lookup). R9 status voiding
continues to use event touch masks against the final overlay replay and does
not depend on intermediate bout tables between consecutive exclusive writes.

### Profiling methodology

- Harness: `tests/behavioral_review/_bulk_1e_fixtures.py` + soft evidence in
  `tests/behavioral_review/test_bulk_review_1e.py`.
- Instrumentation: optional `on_regeneration` callback counts **actual**
  `regenerate_reviewed_bouts` invocations (inclusive of nested calls inside one
  chain). Approval results expose:
  - `regeneration_count_estimate` (theoretical: rejected / compensating writes)
  - `regeneration_count_measured` (preview + commit rebuild, inclusive)
  - `timing_ms.projection_preview_regeneration_count`
  - `timing_ms.commit_rebuild_regeneration_count`
- Fixtures: small 1C correctness package; scaled multi-label package with both
  focals, engaged / mutually_disengaged, Contact/SBS; longer journals via
  multi-epoch reapproval + Detailed Review writes.
- Synthetic eligibility via `hold_s9_currently_eligible` /
  `patch_s9_currently_eligible` remains **test-only** and is disclosed on every
  report. Not laboratory or NAS validation.

### Profiling findings (local Windows NTFS `tmp_path`)

Dominant cost for multi-rejection approvals is repeated
`extract_behavior_bouts` regeneration during projection preview **and** durable
commit rebuild. Validation/authority/ownership scanning and sidecar reconcile
are comparatively small on synthetic packages.

Latest measured local benchmark results (extended harness; soft /
machine-dependent):

| Framewise changes | Sequential ms | Batch ms | Sequential regens | Batch regens |
| --- | ---: | ---: | ---: | ---: |
| 0 | 204 | 209 | 2 | 2 |
| 1 | 305 | 266 | 2 | 2 |
| 10 | 2453 | 395 | 20 | 2 |
| 50 | 10635 | 758 | 100 | 2 |
| 100 | 23271 | 1597 | 200 | 2 |
| 250 | not measured | 2924 | not measured | 2 |

Mixed reapproval (restore + new removal): sequential approximately 2097 ms /
20 measured regenerations; batch approximately 515 ms / 2 measured
regenerations. Longer active history (approach + engaged + reapproval;
epochs=3): batch ~235 ms / measured 2 (soft local evidence only).

**Explicit performance disclosure:**

- These are synthetic local Windows NTFS measurements.
- The extended benchmark uses single timed runs per cell.
- Dense fixture sizes are much smaller than full laboratory sessions.
- No representative full-session latency guarantee has been established.
- The 250-correction sequential result was not measured.
- NAS performance remains unmeasured.
- Do **not** extrapolate these timings as measured laboratory performance.

`regeneration_count_estimate` remains `n_rejected` (or removals+restores) and
must not be confused with measured invocation counts. Soft-benchmark setup may
use a single sidecar persist for many marks (test harness only); production
`mark_rejected` remains per-call durable.

### Adopted optimization

**Selected:** `regeneration_strategy="batch_bulk_framewise"` (default).

Supported scope (exact eligibility):

- Only `set_exclusive_label` events whose payload has truthy `bulk_removal` or
  `bulk_restoration` are batchable (`is_batchable_bulk_exclusive_event`).
- Dense mutations and `expected_label` / `expected_undefined_reason`
  preconditions still run in original event order; only
  `regenerate_reviewed_bouts` is deferred.
- Status ops, notes, session markers, and bulk approval markers are
  **not** framewise and therefore do not flush a deferred batch. They do not
  mutate ethogram dense science; overlay/status projection is rebuilt from the
  final reviewed table after regeneration. Sharing one regeneration across
  bulk writes interleaved only with these non-framewise events (including
  across adjacent undo groups that contain only bulk writes + status/marker
  events) is scientifically equivalent because regeneration is a pure function
  of the dense working states.
- Flush / regenerate boundaries under `batch_bulk_framewise`:
  - before trim/split/merge when no reviewed table exists or a bulk batch is
    pending (lookup requires up-to-date reviewed geometry);
  - after any non-batchable framewise op (ordinary exclusive/parallel write or
    trim/split/merge mutation);
  - at end of replay when a batch is still pending or no reviewed table exists.
- Ordinary Detailed Review exclusive/parallel writes are **not** batched with
  bulk writes; encountering one applies the ordinary mutation then regenerates
  (covering any previously deferred bulk dense mutations as well).
- No new journal, projection cache, results format, database, global replay
  rewrite, or locking protocol.

Fallback / sequential conditions:

- Strategy forced to `"sequential"` (paired tests / reference harness).
- Non-batchable framewise ops (ordinary exclusive, parallel, trim/split/merge)
  force per-op regeneration (sequential fallback for that event).
- Empty or non-framewise chains still regenerate once for a reviewed table.
- Historical journals and artifacts need no migration; strategy is an internal
  replay parameter (default batch; publication uses the same default).

### Equivalence proof strategy

Paired runs use the same immutable automated source shape, pending intent, and
event order under both strategies. Comparisons cover dense scientific fields,
reviewed bout geometry + S8 lineage, review statuses (including R9 voiding),
approval markers/authority payloads (with run-local UUID normalization),
derived authoritative epochs, cursor high-water, undo/redo, and publication
through the existing pathway.

Independent paired sessions normalize only non-authoritative identifiers:

- `epoch_id` / `prior_epoch_id` / `prior_approval_epoch_id`
- `undo_group_id` (encounter-ordered)
- `review_run_id`
- carried-forward opaque epoch / removal event refs
- review-run-scoped reviewed bout id **strings** (presence retained; exact
  string compared separately)

Not normalized: `bulk_task_id`, source S8 / package bout ids, directional
geometry, labels/residuals, task binding, ownership evidence structure, status
target kinds with stable source ids, event ordering/sequences.

Same-event-sequence proof (`replay_same_events_both_strategies`) requires
**exact** `reviewed_bout_id` equality for identical baseline + journal under
both strategies (deterministic `rb__{review_run_id}__...` identity).

### Durability and fault recovery

1C D1–D4 and 1D authority/ownership/recovery regressions remain binding and are
rerun with the default optimized strategy where applicable. Optimized-path
coverage includes projection-preview failure before commit, stale
pending-intent rejection after preparation, cursor persistence failures, and
confirmed unsuccessful vs durable-commit-then-sidecar-failure cases. No partial
scientific approval; no automatic retry of uncertain commits; live eligibility
and final write authorization unchanged.

### Windows atomic-replace I/O failure note

Windows `PermissionError: [WinError 5] Access is denied` has been observed on
`draft._atomic_write_json` → `os.replace(tmp, path)` for durable JSON files
(journal cursor and/or `bulk_review_decisions.json` sidecar). Pre-1E fault
injection already covers simulated cursor replace contention. Observed during
1E verification:

- Prior 1E submission: combined suite flake on cursor replace in a 1D residual
  test; isolated retry passed.
- Final verification first combined 1A–1E run: **170 passed**.
- Final verification combined rerun: **169 passed**, one Windows
  `PermissionError` on sidecar replace in
  `test_no_intervening_edit_keeps_carried_removal_restorable` (1D residual; not
  1E-specific batch logic). Isolated retry of the failed test passed.
- Do **not** describe the combined rerun as an unconditional clean pass.

Document the observation without asserting an unproven root cause. Do not
introduce automatic retries, I/O redesign, or additional optimization during
integration. Treat as candidate NTFS/antivirus flake on atomic replace unless a
run shows scientific inconsistency, cursor/memory divergence, or
pending/science corruption.

### Remaining performance limitations

- Dense-state application and `extract_behavior_bouts` on very large dense
  timelines remain the residual bottleneck even after batching (one full
  collapse per preview + one per commit rebuild).
- Hundreds of corrections are practical on local NTFS synthetic packages after
  batching; NAS / shared-filesystem latency is unmeasured.
- Duplicate work remains across planning retained-target preview, dry-run
  projection preview, and commit rebuild (intentional for fail-closed
  preconditions; not collapsed into a durable projection cache).
- Inventory sizes of ~500–5,000 tasks are fixture-feasible; full sequential
  timing at thousands of regenerations is intentionally avoided as a hard gate.

### Future controller integration obligations (unchanged)

- Complete label inventory remains independent of display filtering.
- Sidecar staging is distinct from applied science.
- Controller must call `reconcile_bulk_decisions_after_cursor_move` after
  relevant cursor moves (undo/redo, draft/session restore) before presenting
  editable Bulk Review state.
- Historical applied approval ≠ current scientific validity.
- Conflict reports must identify affected tasks and usable Detailed Review
  intervals.
- Pending marks are excluded from publication unless applied.
- Expensive approval operations must not be confused with lightweight marking.

Do **not** implement interactive marking/approval, gallery virtualization
replacement frameworks, focal highlighting, or cropping in Sprint 2.

---

## 12B. Sprint 2 — Animated Label Gallery (architecturally accepted and complete)

### Scope

Read-only, label-oriented animated bout gallery inside the existing S10
`BehavioralReviewPage` as a third workspace:

`Detailed Timeline | Detailed Gallery | Bulk Review`

Sprint 2 reuses Sprint 1 `BulkTaskInventory` and existing gallery media
infrastructure (`GalleryPreviewScheduler`, `PreparedFrameAccessor`, `SyncMap`,
`build_preview_plan`). It does **not** mutate science, journal cursor/events,
pending decisions, applied approval authority, or source artifacts.

### Inventory and identity

- Source: immutable `build_bulk_task_inventory` over packaged S9 exclusive bouts.
- Behavior selector is dynamic from `available_labels` (includes engaged / MD when present; excludes undefined and Contact/SBS).
- Card identity: `bulk:{BulkTaskId.encode()}` — never visible row index, filtered index, reviewed bout id, or creation order.
- Focal filter and sorting are presentation-only; complete label inventory remains accessible (`label_task_count` vs `displayed_task_count`).
- No artificial displayed-bout cap / silent truncation.

### Controls and defaults

| Control | Default |
| --- | --- |
| Behavior | First available reviewable label |
| Focal | Both mice |
| Sort | Chronological (`time`); also `duration_asc` / `duration_desc` |
| Density | ~3 columns (1–8; narrow windows may wrap) |
| Playback | Autoplay visible cards; hover-to-play and pause/resume supported |
| Expand | Read-only enlarged clip inspection; returns to gallery context |

### Timing / preview mapping

- Dense inclusive `[start_sample_idx, end_sample_idx]` → prepared endpoints via `SyncMap.bout_seek`.
- Preview pad default **0.5 s before and after** via existing `build_preview_plan` / `compute_clip_bounds` (prepared-video fps pad frames; start/end clamped to `[0, n_frames-1]`). Padding is **not** scientific bout duration.
- Full prepared arena view (no crop / no focal pose overlays in Sprint 2).
- Playback does not rewrite task geometry.
- **Elapsed-time playback policy (Sprint 2 correction):** a monotonic playback clock (pause/visibility-frozen) selects the desired clip position; `GalleryPreviewPlan.source_fps` (prepared-video FPS, **not** dense 120 Hz sample rate) maps that position to a prepared-frame index inside the padded clip bounds; the page timer **120 ms (~8.3 Hz)** only samples the clock and attempts a display update; the shared scheduler issues at most the **latest relevant** decode request (missed source frames are skipped, not queued). Looping wraps within approved padded prepared bounds. Pause freezes elapsed time; resume excludes paused wall-clock. Lower display refresh skips frames rather than slowing motion.
- Expanded inspection uses the **same** shared scheduler / elapsed-time policy (no higher-detail player).
- Expanded inspection shows a **minimal textual** bout-versus-preview indicator (scientific bout duration vs padded preview clip duration). No complex overlay / timeline framework and no live playhead scrubber in Sprint 2.

### Playback stall correction (shared scheduler)

Final verification previously found a production defect in shared `GalleryPreviewScheduler`:

- `drain_completed` re-enqueued the same visible card immediately after every completion, keeping `in_flight` set whenever worker capacity was available.
- `tick()` refused to advance while `in_flight` was true.
- Result: eligible cards ≤ `max_concurrent` (hover / single-card / expanded-only) stalled on the first prepared index.

**Correction (accepted):** completion clears `in_flight` and does **not** re-enqueue; advancement is owned by visibility seeding + `tick()` via the elapsed-time clock. Successfully completed / cached frames no longer permanently block progression. Decode failures use a short backoff so retries are not an unbounded immediate loop. Detailed Gallery continues to use the same shared scheduler.

Regression: `tests/behavioral_review/test_bulk_review_sprint2_playback_timing.py::test_REGRESSION_single_visible_card_must_advance_prepared_frames` (retained; assertions not weakened) plus deterministic elapsed-time suites in the same module.

### Media bounds (reused; observed under churn)

| Bound | Value | Verification |
| --- | --- | --- |
| Max concurrent decode jobs | 4 | Held under scroll/label churn probes |
| Max queued preview requests | 16 | Held; oldest dropped when exceeded |
| Scheduler frame LRU | 32 | `cache_size` default; `cached_frames` ≤ 32 |
| Playhead frame LRU (separate) | 8 | Unchanged |
| Stale rejection | generation + source_token | Late results rejected after invalidate / workspace switch |
| Shutdown | `wait=False` worker shutdown; late frames rejected after surface close | Existing contract |

Offscreen cards are not continuously decoded. Label/source/workspace changes invalidate obsolete work via generation + `source_token` (`package_run_id:bulk_review:{behavior}:{bulk_generation}`).

Retained media: each card widget may keep its last lightweight preview pixmap after leaving view (thumbnail policy). Scheduler does not retain unbounded decoded clip sequences; LRU ≤ 32. Do not add a persistent media cache.

### Pause / hover / expansion semantics (verified)

- Autoplay: eligible = visible cards (plus expanded id if open).
- Hover: eligible = hovered visible card (plus expanded).
- **Global pause clears eligibility for all cards, including expanded** (`eligible_bulk_playback_card_ids` returns `()` when paused; page stops the timer). Expanded preview does **not** continue animating while paused (consistent with the pause control; not an independent expanded player). Scheduler freezes per-card elapsed time while invisible so resume excludes paused wall-clock.
- Closing expansion returns to the prior gallery visibility policy.
- Single eligible card (hover / expanded-only / sparse viewport) must advance multi-frame clips under the corrected scheduler.

### Scalability (measured in Sprint 2 tests)

Inventory + card-model construction and **offscreen Qt widget/layout** exercised at selected-label counts ~20 / 100 / 500 / 1,000 with **no truncation**. Soft informational timings only (no hard machine-dependent gates). Existing non-virtualized widget construction is retained; broad virtualization requires separate architectural review if laboratory inventories prove impractical.

`scroll_ms` in the smoke harness is the **aggregate wall duration** of scrollbar `setValue` + one `processEvents()` drain (widget/layout updates and queued event-loop work). It does **not** isolate pure GUI-thread blocking, media scheduling, or sustained interaction lag. Supplemental probes: `event_loop_turnaround_ms` and repeated `scroll_churn_ms`. Large-gallery construction / density changes are occasional bounded costs; repeated scrolling should be judged from churn probes, not from a single `scroll_ms` sample. No speculative virtualization in Sprint 2.

### Read-only scientific guarantees

Sprint 2 does **not** implement false-positive marking, Approve/Reopen/Reapprove Label, decision-store mutation, or new journal events. Viewing Bulk Review does not require creating a working draft. Cases verified: (A) no draft; (B) existing draft with committed corrections; (C) draft with pending bulk decision sidecar — gallery navigation/filter/sort/density/playback/expand must not mutate S8/S9 sources, journal events, cursor, pending decisions, or approval authority. Future Sprint 3 obligation remains: call `reconcile_bulk_decisions_after_cursor_move` before presenting editable Bulk Review state.

### GUI smoke evidence

Programmatic offscreen smoke: `scripts/_bulk_review_sprint2_gui_smoke.py` →
`docs/roadmap/_bulk_review_sprint2_gui_smoke_evidence.json`.

- Evidence class: **programmatic GUI smoke** (not laboratory acceptance).
- Synthetic eligibility patch disclosed for disposable mini fixtures.
- `visible_playback_visually_verified=false` in offscreen runs — **do not claim visible desktop observation**.
- Corrected smoke must report positive programmatic distinct-frame evidence for valid multi-frame clips (`animation_evidence=programmatic_distinct_prepared_indices`).
- Native Qt process exit codes from GUI suites are recorded separately; prior `0xC0000409` shutdown faults must not be reinterpreted as clean exits.
- Final laboratory acceptance / visible desktop verification remains **Sprint 5** (deferred).

### Known limitations

- Elapsed-time mapping uses prepared-video `source_fps` from `GalleryPreviewPlan`, not dense-sample timestamps; dense↔prepared SyncMap geometry remains authoritative for science, not for preview refresh cadence.
- 120 ms display refresh may skip source frames at higher prepared FPS; this is intentional.
- No live playback-position scrubber / playhead on the padded clip (textual bout-vs-preview duration only).
- Non-virtualized card construction for very large labels may stress Qt layout / memory (one retained thumbnail frame per card that received a preview).
- Scheduler `close(wait=False)` may briefly finish in-flight decode after teardown (existing Gallery A1 contract).
- Native Qt shutdown / `0xC0000409` STATUS_STACK_BUFFER_OVERRUN-class exits observed historically on Windows GUI suites remain under observation; broad shutdown redesign is out of Sprint 2 scope unless a new scheduler-related blocker appears.
- No focal overlays / cropped previews in Sprint 2 itself (**Sprint 4** delivered
  separately; see §12D).
- Interactive bulk scientific controls delivered in Sprint 3 (see §12C); Sprint 2
  itself did not implement them.
- Laboratory / NAS acceptance (**Sprint 5** deferred).

### Sprint 2 acceptance status (historical)

**Architecturally accepted and complete** after integration against baseline
`2fbac5fd…` (shared scheduler stall correction + elapsed-time prepared-FPS
playback included). Do **not** mark the entire Bulk Review MVP complete.
**Sprint 3 — Interactive Bulk Review** is separately **architecturally
accepted and complete** after integration (see §12C). **Sprint 4 — Focal
Identity & Crop** is separately **architecturally accepted and complete** after
integration (see §12D). Later Sprint **5B** laboratory API acceptance is
recorded in §12E; Sprint **5C** human GUI acceptance remains outstanding.

### Sprint 2 verification evidence (retained)

Reuse the final correction / acceptance verification evidence (do **not**
claim the latest 136 Core regressions are a rerun of all 170 Sprint 1
acceptance tests):

- Original failing single-card playback regression
  (`test_REGRESSION_single_visible_card_must_advance_prepared_frames`)
  **passed** without weakened assertions.
- **20** playback timing tests passed.
- **50** Gallery A1/A2 + Sprint 2 gallery tests passed.
- **10** Sprint 2 workspace UI tests passed, process exit **0**.
- **5** lifecycle / read-only tests passed.
- **136** Sprint 1 Core (1A–1E) regression tests passed, process exit **0**
  (Core regression subset; not a claim of replaying the full 170 Sprint 1
  acceptance combined run).
- Programmatic GUI smoke exited **0**
  (`scripts/_bulk_review_sprint2_gui_smoke.py` →
  `docs/roadmap/_bulk_review_sprint2_gui_smoke_evidence.json`).
- Programmatic distinct-frame evidence: **7** distinct prepared indices and
  approximately **22** transitions over ~**2.8** seconds; positive
  single-card, hover, and expanded playback evidence
  (`animation_evidence=programmatic_distinct_prepared_indices`).
- Clean Ruff results on touched files.
- Clean targeted scheduler / gallery Mypy results.
- Existing Qt widget typing limitations disclosed (PySide6 stub /
  `no-untyped-def` noise on widget modules).
- Historical native Qt process exit `0xC0000409`
  (STATUS_STACK_BUFFER_OVERRUN-class) is recorded separately and must **not**
  be reinterpreted as a clean exit. Earlier assertion-passing but
  process-failing GUI runs are **not** described as clean exits.

### GUI evidence limitations (binding)

- Evidence class remains **programmatic offscreen GUI smoke**.
- Test-only synthetic eligibility patches remain disclosed and are not
  laboratory acceptance.
- `visible_playback_visually_verified = false` — **no** actual visible
  desktop observation occurred.
- No eligible laboratory acceptance.
- No NAS performance validation.
- Visible desktop inspection remains a future integration / usability check;
  final human GUI laboratory acceptance remains **Sprint 5C** (see §12E).

---

## 12C. Sprint 3 — Interactive Bulk Review

**Status:** **Architecturally accepted and complete after integration.** This
sprint wires Sprint 1 Core bulk semantics into the existing S10 page and
`BehavioralReviewController`. It does **not** mark the entire Bulk Review MVP
complete and does **not** constitute laboratory acceptance. **Sprint 4 — Focal
Identity & Crop** is separately **architecturally accepted and complete** after
integration (see §12D). Later Sprint **5B** laboratory API acceptance is
recorded in §12E; Sprint **5C** layout / Timeline UX acceptance is recorded in
§12F (remaining Sprint 5C functional GUI obligations are not verified).
**Do not** treat this historical Sprint 3 note as Sprint 5C functional closure.

**Sprint 3 start baseline:** `407aa599f6f0a3a7190231fb881084163ec4d9d4` (Sprint 2
closure on integrated main).

### Interactive gallery workflow

- Third workspace mode (`VIEW_MODE_BULK`) on `BehavioralReviewPage` with
  `BulkLabelGalleryView`: behavior selector, focal filter, sort, density,
  presentation filter (all / marked / retained / conflicting), playback controls,
  and whole-label **Approve / Reopen / Reapprove** actions.
- Controller-driven headless workflow evidence:
  `tests/ui/test_bulk_review_sprint3_workflow.py` (complete orchestration);
  plus focused controller, workspace, and presentation unit suites.

### Shared draft / writer lifecycle (inspection vs editable)

- Bulk inspection on an open automated package is **read-only** when no writable
  draft + held `WriterLock` exists. The controller **never** silently creates a
  draft or acquires a lock for marking.
- Editable bulk requires explicit editing mode + `create_draft` under the session
  root (existing S10 pins/locks). `ensure_bulk_decision_store()` opens the
  sidecar only in that context; `discard_bulk_decision_store()` drops in-memory
  binding without deleting persisted sidecar JSON.

### Presentation-state model (A/B/C/D)

Projection lives in `behavioral_review.bulk_interactive` (`build_bulk_label_presentation_state`):

| Case | Draft / store | Applied approval | Staging | Presentation |
| --- | --- | --- | --- | --- |
| **A** | No writable draft | — | — | Read-only cards; marks disabled |
| **B** | Writable draft, initial staging | Not yet | Pending marks in sidecar | Marked false-positive vs retained candidate |
| **C** | Writable draft | Historically applied (journal marker) | Initial or reopened | Applied accepted/removed plus pending reopen edits |
| **D** | Writable draft | Applied epoch invalidated or conflicts | Any | Validity conflict presentation; approval blocked |

Whole-label aggregates (`label_task_count`, pending remove/restore/new-removal
counts) always reflect the **complete** label inventory, independent of
presentation filters or visible card subset.

### Durable pending marking via BulkDecisionStore

- Pending reject/restore marks persist in `bulk_review_decisions.json` inside the
  working draft directory. Marks bump `bulk_decision_generation` for GUI refresh
  but do **not** advance the scientific journal cursor.
- Idempotent mark/restore; store rollback on persist failure.

### Complete-inventory approval scope

- **Approve Label**, **Reopen Label**, and **Reapprove Label** always target the
  full per-label task inventory (both focal directions), never the filtered
  visible subset. Confirmation dialogs surface hidden-task statements when a
  presentation filter is active.

### Reopen / reapprove / unchanged-noop

- **Reopen** stages compensating sidecar state against the latest journal
  authority epoch without scientific mutation (staging-only).
- **Reapprove** applies compensating restoration/removal journal events in one
  undo group when staging changed relative to the applied epoch.
- **Unchanged valid reapproval** finalizes reopened staging against the existing
  authoritative epoch **without** a new scientific commit (`unchanged_noop`).
- Restoration ownership remains journal-derived; no Force Override or ownership
  re-bind.

### Conflict handling

- Whole-label approve/reapprove remains **fail-closed**: any validity conflict
  blocks the entire label operation with no partial scientific apply; pending
  sidecar marks are preserved. The GUI surfaces conflict presentation kinds and
  routes operators to Detailed Review intervals (Core `BulkConflictItem`).

### Mandatory reconciliation points

- After journal cursor moves (undo/redo, draft create, bulk scientific ops), the
  controller calls `reconcile_bulk_decisions_after_cursor_move` (directly or via
  the edit worker post-hook) before presenting editable bulk state.
- `reconcile_bulk_decisions()` refreshes presentation from reconciled sidecar
  staging.

### Background execution and thread-safety

- Whole-label approve/reopen/reapprove and Detailed Review corrections use the
  existing `GuiTaskRunner` / `edit_worker` path (`apply_edit_snapshot` on the GUI
  thread after durable journal work).
- Bulk marks (`mark_bulk_task_rejected` / `restore_bulk_task`) are **synchronous**
  on the GUI thread but are **refused** while `edit_running`, `publish_running`, or
  `bulk_operation_busy`. Only one edit-worker op at a time (existing S10
  serialization).

#### Verified asynchronous execution contract (final verification)

| Concern | Thread / serialization |
| --- | --- |
| `EditingSession` scientific planning + journal commit | `GuiTaskRunner` worker via `edit_worker` / `_run_bulk_label_op` |
| `BulkDecisionStore` mutate during approve/reopen/reapprove / undo-reconcile | Same worker (holds the live store bound to the authorizing holder) |
| Pending mark/unmark | GUI thread only; refused while busy |
| Scientific presentation refresh (`inspect_bulk_label_review_state`, gallery cards) | GUI thread after `apply_edit_snapshot` / failure recovery |
| Qt widget mutation | GUI thread only (`BehavioralReviewPage` callbacks) |
| Shared objects | Controller state, `EditingSession`, bound `BulkDecisionStore`, immutable inventory |
| Access serialization | Existing S10 single active edit identity + `bulk_operation_busy` / page `_guard_edit_idle` |

Deterministic Gate-barrier coverage lives in
`tests/ui/test_bulk_review_sprint3_async.py` (page → runner → worker → GUI
result). GUI event-loop ticks were observed while a scientific approve was
deliberately gated on the worker.

### Busy-state / operation serialization (verified)

While an async approve/reapprove is active: duplicate approve, mark/unmark,
reopen/reapprove begin, Detailed Review corrections, Undo/Redo, Publish, and
session/source close are **rejected**. Page/application close is **deferred**
until runners idle. Busy controls recover after success and injected failure.

### Draft / WriterLock lifecycle (verified)

Supported path: inspection without draft → enter editing + create draft →
WriterLock held + store authorized to `holder_id` → persist pending marks →
`close_session(release_lock=True)` releases the acquisition → rediscover →
Resume draft (`begin_open_draft`) acquires a **new** holder → new store bound to
the new holder → pending marks restored from sidecar → approve succeeds.
Old stores cannot write after release and are not re-authorized by reacquire.
Lock/draft absence does not silently enable editing.
Drafts must live under the session `behavioral_review/` discovery root to be
resumable via the page Resume-draft pathway.

### Commit outcome / recovery presentation

- Bulk worker results classify into `bulk_outcome_kind` (`success`, `conflict`,
  `failure`, `sidecar_failure`, `unchanged_noop`, `uncertain`) with human-readable
  `bulk_outcome_message` and retained `bulk_last_operation_result` for dialogs.
- Verified through the async page/runner path: scientific success, injected
  pre-commit failure (pending preserved), sidecar failure after durable commit
  (duplicate scientific retry blocked), uncertain classification presentation,
  and unchanged reapproval no-op finalization.

### Conflict presentation / navigation (verified)

- Genuine post-approval Detailed Review overlap → reopen → restore → reapprove
  is blocked whole-label by Core; GUI surfaces task id, focal/partner, interval,
  and reason.
- Reapproval packs `conflict_class` / `resolution_path` into
  `BulkApprovalConflict.reason` as `[class/path] …` (structured dialog fields may
  be empty for operation-result conflicts).
- “Open first in Detailed Review” navigates to Timeline at the affected
  `start_sample_idx` (verified with offscreen `QMessageBox.exec` stubs).

### Undo / Redo integration

- Bulk scientific commits participate in the linear journal undo stack. Undo/redo
  triggers bulk reconciliation so sidecar staging tracks journal authority before
  further marking or approval.
- Page-level `_undo` / `_redo` through `GuiTaskRunner` verified after async
  approve.

### Publication warning for unapplied pending

- `build_publish_preview()` includes `pending_bulk_warnings` from
  `summarize_pending_bulk_decisions_for_publish` when sidecar marks or reopened
  staging are not yet applied science.
- Canceling publication leaves science and staging unchanged. Continuing publish
  uses the existing Core pipeline; published artifacts contain committed science
  only (pending marks are not auto-applied). Disposable fixtures may still hit
  publish eligibility blockers — disclosed when skipped.

### GUI evidence class + limitations

| Evidence | Path | Class |
| --- | --- | --- |
| Async integration + lifecycle | `tests/ui/test_bulk_review_sprint3_async.py` | Offscreen Qt; Gate barriers; not visible desktop |
| Programmatic GUI smoke | `scripts/_bulk_review_sprint3_gui_smoke.py` → `docs/roadmap/_bulk_review_sprint3_gui_smoke_evidence.json` | Offscreen Qt; not visible desktop |
| Controller workflow | `tests/ui/test_bulk_review_sprint3_workflow.py` | Qt-free / offscreen controller |
| Mark/presentation perf | `scripts/_bulk_review_sprint3_mark_perf.py` → `docs/roadmap/_bulk_review_sprint3_mark_perf.json` | Core-only timings; local temp; NAS not measured |

Explicit limitations (binding; **not** already verified as laboratory acceptance):

- Offscreen / programmatic GUI verification only.
- Synthetic eligibility patches (`patch_s9_currently_eligible`, discovery
  eligibility shims) disclosed in tests and smoke scripts.
- No actual visible desktop observation; no screenshots captured.
- No eligible laboratory acceptance; no NAS performance validation.
- Historical Windows atomic-replace `PermissionError` observations retained.
- Historical native Qt teardown aborts retained (including Detailed Review GUI
  process exit `-1073740791` after assertions passed).
- Conflict resolution class/path currently embedded in the reason string for
  certain operation-result conflicts (structured dialog fields may be empty).
- Existing prepared-FPS preview and large-gallery scalability limitations from
  Sprint 2 remain.
- The complete requested end-to-end GUI workflow was covered through multiple
  focused scenarios, but was **not** demonstrated as one uninterrupted full
  workflow.
- Publication warning behavior is verified. Published-artifact evidence through
  the complete GUI workflow remains incompletely reported.

### Deferred Sprint 5 (status as of Sprint 5C layout acceptance)

- **Sprint 5B — automated laboratory API acceptance:** **complete / accepted**
  on genuine Session E (`results_package__20261029T182538`) after the Sprint
  5D.1 D1 correction (see §12E).
- **Sprint 5C — human layout / Timeline UX:** **accepted** (four-workspace
  layout + Detailed Timeline refinements; Scientific Core unchanged; see §12F).
- **Sprint 5C — remaining functional human GUI obligations:** **not verified**.
  Visible desktop workflow obligations from Sprint 3/4 closures remain binding
  and are not satisfied by layout acceptance or Sprint 5B API evidence alone.
- Entire Bulk Review MVP remains **incomplete**.

---

## 12D. Sprint 4 — Focal Identity & Crop (architecturally accepted and complete)

**Start baseline:** `e2f79d224623bc00be0882c5b2059a86291dcecf`  
**Status:** **Architecturally accepted and complete after successful integration**.
Presentation/media increment only (Case B + Case G crop-safety corrections
included). Do **not** begin Sprint 5C from this historical Sprint 4 closure
alone. Do **not** mark the entire Bulk Review MVP complete. Do **not** relax
the accepted crop-safety policy without separate evidence and approval.
Later Sprint 5B/5D.1 acceptance is recorded in §12E.

### Selected pose source and lineage

- **Primary:** accepted S3 `tracked_pose.parquet` resolved through the pinned
  S9 package lineage **S6 → S4 → source_s3**.
- Never auto-selects the newest S3/S4 run from the session directory.
- Requires `validate_accepted_s3_run` (accepted state + digest match + prepared
  sync present).
- Optional prepared-video SHA agreement with the opened S9 package when the
  lineage records a video digest.
- If lineage/acceptance is unavailable: pose session is unavailable; full-arena
  fallback; no invented marker.

**Why S3 (not S4 densified pose) as the Sprint 4 MVP source:**

- Coordinates are already in **prepared-video pixel space**.
- Frame binding is exact via `prepared_frame_idx` / `frame_idx` (no new
  dense→prepared timebase).
- Track integers are the same identity grain as exclusive `BulkTask.focal_id` /
  `partner_id`.
- Avoids treating S4 gap-fill / resample geometry as observed animal extent for
  crop construction.
- Existing overlay adapters (`PreparedPoseAdapter` / S3 pose layer) already
  document prepared-domain tracked identities.

S4 remains lineage-reachable and may be reconsidered later for denser coverage
with explicit observed-provenance filtering; it is **not** the Sprint 4 MVP
authority.

### Identity mapping

- Focal/partner come **only** from the immutable `BulkTask`
  (`focal_id`, `partner_id`).
- Pose `track` integers bind directly to those IDs (arbitrary supported integer
  identities; not hardcoded M1/M2).
- Opposite-direction tasks over the same prepared interval keep distinct
  composition tokens (`focal=` / `partner=`).
- Never infer identity from card position, body size, proximity, prediction, or
  the focal filter alone.

### Reliability / missingness policy

- Reliable point: finite `x,y` + parseable `track` (matches existing S3 overlay
  drawable policy — **no invented confidence threshold**).
- Presentation bounds: finite coordinates outside prepared-video half-open
  bounds `[0, width) × [0, height)` are **not** valid evidence for focused
  cropping or focal-marker placement (presentation-only validation; S3
  artifacts are not rewritten).
- Missing/unmapped frame or absent identity: suppress graphical indicator for
  that frame; preserve textual task identity; optional “focal pose unavailable”
  badge.
- No pose interpolation, smoothing, identity swap, neighboring-frame inference,
  or S4 reconstructed coordinates for this crop-safety policy.
- No stale-position carry-forward across frames.

### Fixed focused crop

- Constructed once per task over the **padded preview prepared-frame interval**
  (including context frames), not from the current displayed frame alone.
- Uses body extent of **both** focal and partner (all valid in-bounds reliable
  nodes) across the **complete** padded interval.
- Fixed rectangle for the whole clip (no moving camera).
- Default margin: `BULK_FOCAL_CROP_MARGIN_FRAC=0.25` of combined extent **per axis**
  (`margin_x = max(16, 0.25·span_x)`, `margin_y = max(16, 0.25·span_y)`), added on
  **both** sides; floor `BULK_FOCAL_CROP_MIN_MARGIN_PX=16` prepared pixels; scales
  with animal extent, not a tuning panel.
- Floor/ceil then clamp to prepared-video bounds; aspect handled by existing
  widget fit (no forced aspect on the crop rectangle).
- After clamping, every valid observed extent used for the crop must still lie
  inside the rectangle; otherwise full-arena fallback.
- Arena-coverage fallback: `(crop_w·crop_h) / (frame_w·frame_h) ≥ 0.85`.

**Exact `BULK_FOCAL_CROP_MIN_COVERAGE_FRAC=1.0` definition (as implemented):**

| Term | Definition |
| --- | --- |
| Denominator | Count of prepared frames in inclusive padded preview interval `[lo, hi]` |
| Dual-localization numerator | Frames where **both** focal and partner have sufficient valid spatial localization |
| Sufficient localization predicate | Existing S3 drawable contract: ≥1 finite parseable body node **in prepared-video bounds** for that identity/frame. Used for focal indication and as a necessary crop precondition. No invented confidence threshold. |
| Body-extent numerator | Frames where **both** identities additionally satisfy the crop body-extent predicate below |
| Crop body-extent predicate | Supported S3 current_lab landmarks in-bounds and finite: anterior `nose`, central torso `spine_base`, posterior `tail_base` (`BULK_FOCAL_CROP_EXTENT_LANDMARKS`). Drawn from `tracking_correction.REQUIRED_PROFILE_NODES`; does **not** require `neck`, `headstage`, ears, or tail-tip. Presentation eligibility only — **not** a new scientific pose-validity contract and **not** experimentally tuned. |
| Focused-crop eligibility | Both numerators must reach `≥ MIN_COVERAGE_FRAC` (default `1.0`). Single-node localization alone is **not** sufficient to authorize a focused crop. |
| Grain | Prepared frames (not pose rows / not nodes) |
| Per-animal? | **No** — simultaneous dual presence **and** dual body-extent required on **every** counted frame |
| AABB evidence (when eligible) | All in-bounds finite nodes for both identities on extent-passing frames form the AABB (includes nonessential nodes when present) |
| Missing/gaps | Any required frame lacking either identity → incomplete localization → full arena. Any required frame lacking the extent triad for either identity → insufficient body extent → full arena. No allowable missing-frame %; no interpolation |
| Invalid coords | Non-finite dropped at index; **finite out-of-frame excluded** from crop evidence, extent landmarks, and marker placement |
| Bout vs padding | **Not** evaluated separately — one padded window; missing localization or extent in padding is a valid full-arena reason |

Complete padded-interval dual localization is **necessary but not sufficient**
for crop eligibility: adequate supported body-extent evidence is an additional
presentation condition, and geometry / arena-area checks still apply. This is
an intentionally conservative **visualization** policy, not a claim of
experimentally validated tracking reliability.

**Drawable focal localization vs crop extent:** a single surviving in-bounds
node remains sufficient for **focal-indicator** placement (existing drawable
policy). Focused **crop** requires the A–P extent triad for both identities
across the complete padded interval. Sparse or single-region localization
therefore yields full-arena crop fallback while an independent focal marker
may still draw.

**Limitation (pose-derived body extent):** the presentation predicate uses only
existing supported landmarks; it does not reconstruct missing nodes, does not
prove biological completeness, and has not been experimentally validated for
crop availability rates. Sessions whose accepted S3 pose lacks the triad will
conservatively fall back to full arena. **Sprint 5 measurement obligation:**
record crop availability and fallback reasons (including
`insufficient_body_extent`) by session and behavior — do not treat the
predicate as lab-validated from this note.

**Full-arena fallback when:**

- no compatible pose source;
- required identity absent;
- incomplete dual-animal localization (`localized_covered/n_frames < 1.0`);
- incomplete dual body-extent (`extent_covered/n_frames < 1.0`);
- invalid geometry / clamped crop would omit observed extent;
- crop would cover `≥ BULK_FOCAL_CROP_MAX_ARENA_COVERAGE=0.85` of the arena;
- no valid in-bounds extent remains after coordinate validation.

Crop failure never blocks mark/approve or other scientific review operations.
Focal indication remains **independent** of crop eligibility: full-arena
fallback may still show a valid focal marker; missing partner does not suppress
a valid focal; missing/invalid focal evidence suppresses the marker for that
frame only.

#### Sprint 4 crop-safety correction (Case B + Case G; architecturally accepted)

**Confirmed production defect (case B):** under the prior permissive
`BULK_FOCAL_CROP_MIN_COVERAGE_FRAC=0.5` policy, when one animal was missing for a
contiguous half of the padded clip and dual-coverage was exactly `0.5`, a fixed
crop built only from dual-present frames could omit observed extents of the
*present* animal during the single-animal half while those frames were still
displayed under focused crop. Expanding the rectangle to include all observed
points is not sufficient by itself when an unobserved animal may leave the crop.
Repro (retained; must remain safe):
`tests/behavioral_review/test_bulk_review_sprint4_final_verification.py::test_crop_safety_B_contiguous_half_missing_observed_extent`.

**Case G acceptance condition:** single-node localization must not be treated as
sufficient focused-crop evidence. Repro / regressions:
`tests/behavioral_review/test_bulk_review_sprint4_final_verification.py::test_crop_safety_G_sparse_body_points`.

**Correction (authorized and accepted, presentation-only):** replace the
permissive 50% aggregate dual-coverage policy with **complete padded-interval
dual localization** (`MIN_COVERAGE_FRAC=1.0`), exclude invalid/out-of-frame
coordinates from crop/marker evidence, retain post-clamp observed-extent
inclusion, and require the supported A–P body-extent predicate
(`nose`/`spine_base`/`tail_base`) for focused-crop eligibility while keeping
single-node drawable focal indication. Scientific bout duration, preview
padding, lineage, and Core behavior are unchanged. Independent focal indication
during full-arena fallback is retained. Exact fallback reasons include
`insufficient_reliable_evidence`, `insufficient_body_extent`,
`crop_covers_most_of_arena`, `invalid_crop_geometry`, `no_compatible_pose_source`,
`identity_absent_in_pose`, and `pose_outside_prepared_bounds`. This policy is
**presentation-only** and does **not** claim experimentally validated tracking
reliability. Do **not** relax it without separate evidence and approval. Sprint 5
measurement obligations below remain binding and are **not** yet verified.

### Coordinate / timing transforms

| Domain | Contract |
| --- | --- |
| Task science | Inclusive dense interval on `BulkTask` (unchanged) |
| Preview clip | Existing `SyncMap` + padded `GalleryPreviewPlan` prepared bounds |
| Pose | Prepared-frame index → S3 rows (`prepared_frame_idx` or `frame_idx`) |
| Crop | Axis-aligned prepared-pixel rectangle; marker mapped by subtracting `(x0,y0)` |
| Widget | Existing `fit_image_target_rect` on the composed BGR frame |

### Composition / cache identity

- Scheduler LRU remains **raw decoded frames** (32 entries; 4 concurrent / 16 queued unchanged).
- Task-specific composition (crop + optional focal halo) applied after decode
  using `BulkFocalDisplaySession` (bounded in-memory crop/window caches; not
  scientific authority; not persistent media cache).
- Scheduler `source_token` includes `bulk_display_generation` + viewing mode +
  focal-indicator switch so rapid mode changes reject stale in-flight frames.
- Composition token also embeds focal/partner + pose pin digest so opposite
  directions cannot reuse composed media.

### Visual controls

Independent compact gallery controls:

- Viewing mode: Full arena (default) / Focused crop
- Focal indicator: Show (preferred default when pose available) / Hide

All four combinations are supported. Display-mode changes do not mutate pending
intent, applied science, inventory, or decision generation.

### Modules

| Module | Role |
| --- | --- |
| `behavioral_review/bulk_focal_display.py` | Lineage pose pin, windowed pose access, fixed crop, composition |
| `ui/controllers/behavioral_review_controller.py` | Display policy state; compose on bulk preview tick; token identity |
| `ui/pages/behavioral_review_page.py` | Compact View / Show focal controls |
| `ui/widgets/bulk_label_gallery_view.py` | Unchanged card chrome; receives composed frames |

### Scientific preservation

Display-mode changes must not alter: immutable task identity; focal/partner;
scientific interval; automated classification; draft states; pending decisions;
journal events/cursor; approval authority; current validity. No new scientific
events. Crop/focal highlighting do not require a writable draft.

### GUI evidence limitations

- Programmatic offscreen smoke (fallback path): `scripts/_bulk_review_sprint4_gui_smoke.py`
  → `docs/roadmap/_bulk_review_sprint4_gui_smoke_evidence.json`.
- Synthetic eligibility patches; mini fixtures usually lack genuine S6→S4→S3
  pose lineage (fallback disclosed).
- **Positive pose-enabled smoke (synthetic lineage):**
  `scripts/_bulk_review_sprint4_pose_enabled_smoke.py`
  → `docs/roadmap/_bulk_review_sprint4_pose_enabled_smoke_evidence.json`.
  Disposable S9→S6→S4→accepted-S3 + competing newer unrelated S3; production
  resolver + four-mode composition + missing-pose suppression + opposite focals.
  Screenshots unavailable offscreen (coordinate evidence only).
- Not visible desktop observation; not laboratory acceptance.

### Sprint 4 acceptance status

**Architecturally accepted and complete after successful integration** against
baseline `e2f79d2…`. Case B and Case G crop-safety corrections are included
(complete padded-interval dual localization + supported A–P body-extent
predicate; see above). Do **not** begin Sprint 5C from this historical Sprint 4
closure alone. Do **not** mark the entire Bulk Review MVP complete. Sprint 5B
crop-mode measurement obligations are recorded under §12E; Sprint 5C human GUI
obligations remain.

### Sprint 4 final verification evidence (retained)

Retain the actual reported final verification evidence (do **not** double-count
overlapping suites; do **not** invent an exit code for a backgrounded shell
task that did not record one):

| Suite | Assertions / result | Process exit |
| --- | --- | --- |
| Sprint 4 focused/final/UI (`test_bulk_review_sprint4_*.py` + UI display) | **33 passed** | **0** |
| Focused Case B + Case G + contract checks (3 tests) | **3 passed** (body output) | Backgrounded shell task did **not** record a process exit code; distinguish from the independently successful full Sprint 4 suite above |
| Pose-enabled smoke (`_bulk_review_sprint4_pose_enabled_smoke.py`) | four-mode + sparse-extent fallback | **0** |
| Fallback GUI smoke (`_bulk_review_sprint4_gui_smoke.py`) | mini-fixture fallback path | **0** |
| Sprint 2/3 playback/interaction regressions | **58 passed** | **0** |
| Targeted Ruff | clean | **0** |
| Targeted Mypy | clean | **0** |
| Sprint 1 Core 1A–1E | **170 passed** (retained previous successful evidence) | **0** (not newly rerun in the final Case G correction) |

Case B and Case G regression success is retained via the focused checks and the
full Sprint 4 suite. Do **not** double-count overlapping Case B/G assertions
inside the 33-test suite.

Preserved disclosures:

- Timestamp-boundary lifecycle observation with unrecovered exact values
  (unchanged by this presentation correction).
- Historical Windows atomic-replace failures.
- Historical native Qt shutdown aborts.
- No automatic retry masking.

### Sprint 4 evidence limitations (binding)

- Synthetic disposable lineage-backed pose fixtures only.
- Updated synthetic body landmarks used for positive crop verification
  (`nose` / `neck` / `spine_base` / `tail_base`).
- Offscreen / programmatic evidence only; coordinate-level composition evidence.
- No visible desktop observation; no laboratory acceptance; no NAS validation.
- Mini-fixture GUI smoke lacks native pose lineage and exercises fallback.
- The anatomical extent predicate is a conservative **presentation** policy, not
  a validated biological or tracking-reliability threshold.
- Do **not** claim that actual laboratory crop availability has been established.

### Performance measurements (summary)

Clarify separately (local temp; NAS not measured):

| Layer | Source | Notes |
| --- | --- | --- |
| Decision-store persistence | `_bulk_review_sprint3_mark_perf.json` | ~8–11 ms mark; ~1.5–2.2 ms restore at 20–1000 tasks |
| Presentation-state computation | same | ~0.2–4.8 ms rebuild (no Qt widgets) |
| Qt card / UI refresh | smoke `mark_ui_refresh_ms` | ~2.6–2.8 ms on small gallery |
| Filter/layout membership change | workspace + smoke | incremental `apply_card_states` when decision-only; full `set_presentation` when membership/generation changes |
| GUI event-loop impact during delayed approve | async Gate test | event-loop ticks continue while worker is gated |
| Pose source resolve (synthetic lineage) | `_bulk_review_sprint4_pose_enabled_smoke_evidence.json` | ~55 ms first resolve |
| Open pose session | same | ~3 ms |
| Cold fixed-crop compute (complete-coverage + A–P extent) | same | ~24 ms |
| Warm compose (3 frames / mode) | same | ~0.06–0.65 ms after cold path |
| Cached fixed-crop lookup ×50 | same | ~0.03 ms |

Pose-enabled timings are local synthetic fixtures only — not NAS / laboratory proof.
O(1) pose-window lookup is not end-to-end latency proof. Stricter crop
eligibility did not introduce a new media worker architecture; scheduler
bounds (4 concurrent / 16 queued / 32 LRU raw frames) are unchanged.

### Timestamp-boundary observation (retained limitation)

Prior Sprint 4 verification could not recover the exact expected and actual
timestamp strings from an isolated lifecycle failure. That limitation remains
documented. This crop-safety correction does **not** modify production
timestamp or reconciliation behavior and does **not** claim definitive root
cause or definitive independence from Sprint 4 without evidence. If the
failure recurs, preserve the exact assertion and observed values.

Ordinary unfiltered marking does not rebuild inventory, recreate all cards,
restart unrelated media, regenerate scientific projection, or append journal
events (decision-generation-only card state update path).

### Sprint 3 final verification evidence (retained)

Retain the actual reported final verification evidence (do **not** double-count
overlapping suites; do **not** characterize the Detailed Review GUI process exit
as a clean pass; do **not** claim globally clean Mypy):

| Suite | Assertions | Process exit |
| --- | --- | --- |
| Sprint 3 asynchronous (`test_bulk_review_sprint3_async.py`) | **13 passed** | **0** |
| Sprint 3 focused (controller/workspace/workflow/presentation) | **25 passed** | **0** |
| Sprint 1 Core 1A–1E | **170 passed** | **0** |
| Sprint 2 gallery/playback/workspace | **39 passed** | **0** |
| Detailed Review GUI | **34 assertions passed** | **-1073740791** (native Qt shutdown after assertions) |
| Selected journal/WriterLock/fault/recovery | **51 passed** | **0** |
| Publication/QC | **19 passed, 2 skipped** | **0** |
| Responsiveness / GuiTaskRunner | **16 passed** | **0** |
| Ruff on touched files | clean | **0** |
| Mypy `bulk_interactive.py` | clean | **0** |
| Targeted controller Mypy | **4 existing errors** (pandas stubs + legacy CSV untyped; not claimed clean) | non-zero |

The asynchronous suite is **additive** to the 25 focused Sprint 3 tests.

Preserved scenario evidence includes: actual asynchronous page/runner/worker
execution; deterministic worker gating with continued GUI event processing;
busy-state command rejection; actual draft close/reopen and new holder
acquisition; old store authorization protection; whole-label confirmation under
active filters; genuine ownership-conflict attempt and Detailed Review
navigation; asynchronous success/failure/recovery cases; GUI Undo/Redo
reconciliation.

### Sprint 5 acceptance obligations

**Sprint 5B automated laboratory API acceptance** is **complete / accepted**
(see §12E). **Sprint 5C human layout / Timeline UX** is **accepted** (see
§12F). The following remain **Sprint 5C functional human GUI** obligations and
are **not** verified by Sprint 5B API evidence or layout acceptance alone:

1. Verify actual visible desktop interaction and playback on a genuinely
   eligible disposable laboratory source.
2. Exercise the complete user-facing GUI workflow: draft creation, close/reopen,
   marking, approval, reopen/reapprove, conflict presentation/navigation,
   Undo/Redo, and publication confirmation dialog.
3. Assess practical usefulness of full-arena and focused-crop modes on real
   laboratory sessions (presentation usefulness only; crop census already
   recorded under Sprint 5B).
4. Measure actual pose-enabled GUI playback responsiveness on laboratory
   sessions (API wall-clock timings do not establish GUI responsiveness).
5. Assess application shutdown behavior in the intended laboratory GUI
   environment.

Do **not** relax the accepted crop-safety policy without separate evidence and
approval. Do **not** mark the entire Bulk Review MVP complete.

### Sprint 3 acceptance status

**Architecturally accepted and complete after integration** against baseline
`407aa599…`. Final verification evidence is recorded above and in
`tests/ui/test_bulk_review_sprint3_async.py`. Do **not** mark the entire Bulk
Review MVP complete. **Sprint 4 — Focal Identity & Crop** is **architecturally
accepted and complete** after integration (see §12D). **Sprint 5B** laboratory
API acceptance is complete (see §12E); **Sprint 5C** layout / Timeline UX is
accepted (see §12F); remaining Sprint 5C functional GUI obligations are **not
verified**.

---

## 12E. Sprint 5D.1 correction + Sprint 5B laboratory acceptance

**Integration baseline:** `ecf1a2e3b77aa549b15fe8c8b6299ada08ff79ab`  
**Status:** Sprint **5D.1** D1 correction **accepted and integrated**. Sprint
**5B** automated laboratory acceptance **complete / accepted**. Sprint **5C**
human layout / Timeline UX later accepted separately (see §12F); remaining
Sprint 5C functional human GUI obligations **not verified**. Entire Bulk Review
MVP remains **incomplete**.

Authoritative acceptance record:
[`../roadmap/bulk_review_sprint5b_5d1_acceptance.md`](../roadmap/bulk_review_sprint5b_5d1_acceptance.md)
(compact summary:
[`../roadmap/_bulk_review_sprint5b_5d1_acceptance_summary.json`](../roadmap/_bulk_review_sprint5b_5d1_acceptance_summary.json)).

### D1 correction retained contracts

- Exactly one carried-forward evidence record per applicable task.
- Existing evidence and restoration ownership semantics.
- Strict semantic authority extraction.
- Pre-commit candidate approval-group authority validation for approve and
  reapprove.
- Truthful handling of post-commit authority failures (no fabricated reapproval
  epoch when extraction misses the committed marker).
- Existing journal and durable cursor atomicity.
- Existing WriterLock and source eligibility contracts.
- Existing pending decision and reconciliation semantics.
- No marker-format migration or historical journal rewriting.
- No scientific changes outside the D1 correction.

### Genuine Session E laboratory evidence (`results_package__20261029T182538`)

- 538 immutable reviewable tasks; seven exclusive behavior labels.
- Genuine production eligibility; accepted S3 lineage; unchanged source digest.
- Complete crop census: 13/538 eligible; fallbacks
  `insufficient_body_extent` 404, `insufficient_reliable_evidence` 121.
- Mid-interval focal marker availability: 532/538.
- Corrected reapproval 106/106 unique evidence; post-conflict reapproval
  107/107 unique evidence; NAS reapproval 106/106 unique evidence.
- Whole-label conflict blocking without partial mutation; safe conflict
  resolution; Undo/Redo, reconciliation, and actual draft reopen verified.
- Unrelated scientific work preserved; published-artifact verification with
  applied science included and unapplied intent excluded; research-discovery
  isolation verified.

### Explicit distinctions and limitations

- Laboratory **API** acceptance ≠ human **GUI** acceptance.
- API timings (~13.0 s local reapproval; ~27.3 s post-conflict; ~0.1 s blocked
  conflict validation; ~13.5 s NAS reapproval) do not establish GUI
  responsiveness. No pre-D1 laboratory reapproval timing was recorded.
- NAS validation used an isolated single-host review-write context, not an
  entirely NAS-resident scientific session.
- Crop availability is low on Session E; accepted crop policy unchanged.
- Alternate review-root GUI lifecycle remains unsupported.
- Historical malformed draft tip retained as defect evidence; supported Undo
  recovery demonstrated on a disposable copy only — malformed active tips are
  not claimed safe or auto-repaired.
- Sprint 3 async original run (`......F...` then Fatal Python error: Aborted;
  exit 4294967295; no preserved assertion failure) is **not** characterized as
  successful; clean rerun 13 passed / exit 0; root cause not established.
- Windows atomic-replace, timestamp-boundary, and native Qt shutdown
  disclosures remain in force.

---

## 12F. Sprint 5C layout & Detailed Timeline UX acceptance

**Pre-integration baseline:** `36e7397756d3fbb4e47a76df83b193c3dc445b0e`  
**Status:** Researcher-accepted **human layout / Timeline UX** closure.
Scientific Core **unchanged**. Remaining Sprint 5C **functional** human GUI
obligations **not verified**. Entire Bulk Review MVP remains **incomplete**.
Product Quality Sprints 4–5 remain **deferred**.

Authoritative acceptance record:
[`../roadmap/bulk_review_sprint5c_layout_acceptance.md`](../roadmap/bulk_review_sprint5c_layout_acceptance.md).

### Accepted presentation scope

- Four workspaces: Detailed Timeline, Detailed Gallery, Bulk Review, Publish &
  Export.
- Gallery-first dominant geometry; Detailed Timeline splitters + scrollable
  editing rail.
- Behavior terminology; collapsible Contact/SBS editing and edit history;
  optional Contact/SBS ethogram lane visibility (presentation chrome only).
- Shared Undo/Redo; workspace lifecycle / state preservation.

Ethogram `display_name` chrome only (`Exclusive …` → `Behavior …`); scientific
lane identities unchanged.

### Not claimed by this acceptance

Complete functional human GUI workflow under laboratory observation (draft
lifecycle, marking/approval/reapproval, conflict UX, publication dialog,
crop-mode usefulness assessment, GUI responsiveness, shutdown) remains
outstanding per §12C Sprint 5 acceptance obligations.

### Preserved disclosures

Known Qt teardown aborts on some GUI test exits; Windows atomic-replace
observations; alternate-root GUI lifecycle unsupported; Session E crop
availability low with crop-safety policy unchanged.

---

## 13. Validation notes

### Final Increment 1E / Sprint 1 Core verification evidence

Retain the actual final verification results (do **not** double-count subset
suites):

- 25 Increment 1E focused tests passed.
- Combined 1A–1E first run: **170 passed**.
- Combined rerun: **169 passed**, one Windows `PermissionError` (see §12 Windows
  I/O note); isolated retry of the failed test passed.
- 39 editing/journal/ethogram regressions passed.
- 26 publication/QC/source/responsiveness regressions passed.
- Clean Ruff results.
- Clean targeted Mypy results.
- Exact reviewed bout identity equivalence (same-event-sequence proof).
- Complete headless Core acceptance scenario passed.
- Optimized-path safety and durability regressions passed.

Sprint 1 Core closure is **headless** acceptance only. Phase 1
eligibility-bypassed E-session evidence is **not** valid scientific laboratory
acceptance. Do not claim genuine eligible end-to-end lab validation or measured
NAS performance at this closure.

### Existing validation limitations

- Sprint 5B automated laboratory **API** acceptance is complete on Session E
  (§12E); Sprint 5C human layout / Timeline UX is accepted (§12F); remaining
  Sprint 5C functional human **GUI** obligations remain outstanding.
- NAS review-write-path reapproval was measured in an isolated single-host
  context; an entirely NAS-resident scientific session was not claimed.
- Sprint 2 provides read-only Bulk GUI + shared-scheduler playback;
  Sprint 3 interactive bulk decision wiring is complete (§12C); Sprint 4
  focal identity / fixed crop is complete (§12D).
- Synthetic fixture sizes remain much smaller than full laboratory sessions
  for unit/regression coverage (Session E laboratory evidence is separate).
- Callers must discard/reopen `BulkDecisionStore` after WriterLock release/reacquire; stale instances remain bound to the prior authorizing `holder_id`.
- Sprint 3 controller wiring invokes `reconcile_bulk_decisions_after_cursor_move`
  after relevant cursor moves (see §12C).

### Sprint 1 Core completion record

Completed Bulk Review Core provides:

- Complete immutable reviewable task inventory
- Stable task identities
- Durable sparse pending decisions
- Atomic whole-label approval
- Scientific removal without alternative behavior assignment
- Explicit retained acceptance
- Journal-authoritative applied approval
- Safe reopen and compensating reapproval
- Journal-derived restoration ownership
- Whole-label conflict blocking
- Durable Undo/Redo
- Restart and branch-truncation reconciliation
- Scoped equivalent batch regeneration
- Existing publication compatibility

**Not complete:** entire Bulk Review MVP; remaining Sprint 5C functional human
GUI laboratory obligations (see §12F); Product Quality Sprint 4.

**Sprint 2 complete separately:** animated read-only label gallery with
accepted shared-scheduler elapsed-time playback (see §12B).

**Sprint 3 complete separately:** interactive bulk marking/approval/async
GUI wiring (see §12C).

**Sprint 4 complete separately:** presentation-only focal identity indication
and conservative fixed focused crop, including accepted Case B/G corrections
(see §12D).

**Sprint 5D.1 + 5B complete separately:** D1 reapproval authority correction
and automated Session E laboratory API acceptance (see §12E).

**Sprint 5C layout / Timeline UX complete separately:** four-workspace layout
and Detailed Timeline UX accepted (see §12F). Remaining Sprint 5C functional
human GUI obligations are not verified.

---

## 14. Contract references

- S10-B: [`implementation_contract.md`](implementation_contract.md) (reviewed residual extension; bulk marker op; restoration precondition; 1E regeneration strategy)
- S8 P4 / finalize: automated `unresolved_invalid_evidence` only
- U15/R8: ordinary Reject status-only
- R9: do not silently transfer acceptance after geometry/identity change
