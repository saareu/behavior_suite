# Subsystem 10 — Bulk Behavioral Review MVP

**Status:** Increment 1A **architecturally accepted**. Increment 1B **architecturally accepted**. Increment 1C **architecturally accepted** (first-time Approve Label; D1–D4 corrections; Undo/Redo durable-cursor closure). Sprint 1 remains incomplete (1D–1E remain).  
**Date:** 2026-12-09  
**Baseline (1C start):** `fee9d9f224631fc7e621e4f4d43ac5628abd2f95`  
**Scope (1C):** Qt-independent first-time Approve Label; conflict scan; scientific removals + retained acceptances + authoritative `bulk_label_approval_marker`; one undo-group commit; post-commit sidecar reconciliation; unfiltered live eligibility; final write authorization; durable-cursor commit boundary (append/undo/redo); semantic approval-group authority.  
**Non-scope (1C):** Scientific reopen/reapprove; compensating restoration; selective undo of older approvals; full conflict-resolution workflow; global replay rewrite; batch-regeneration optimization (1E); Bulk GUI; gallery crop/overlays/playback; Product Quality Sprint 4; S8/S9 mutation; publication rule changes.

Binding decisions: Phase 2 Architecture Report + Final Architecture Addendum (accepted), including scientific residual `undefined` + `undefined_reason="manually_removed"`. Increments 1A/1B/1C implementations of the inventory, pending-decision, and first-time approval contracts are accepted.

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
| First-time whole-label Approve Label (1C) | Reopen / reapprove / compensating restore (1D) |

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
7. **Reopen Label** / reapprove with compensating events — **Increment 1D** (not implemented).
8. Publish remains journal-committed science only; pending sidecar marks are not published science.

---

## 6. Sprint 1 increments

| Increment | Scope | Status |
| --- | --- | --- |
| **1A** | Scientific contract docs; reason-aware reviewed handling; stable task inventory + tests | **Architecturally accepted** |
| **1B** | Pending decision sidecar; reopen staging; journal-derived approval detection / reconcile helpers; live write-time WriterLock ownership | **Architecturally accepted** |
| **1C** | First-time Approve Label; conflict scan; scientific removals + retained acceptances + marker; one-group commit; D1–D4 + Undo/Redo durable-cursor closure | **Architecturally accepted** |
| **1D** | Scientific reopen/reapprove; compensating restoration; ownership conflict resolution workflow | Planned (not started) |
| **1E** | Scoped batch regeneration + paired sequential equivalence; headless fault integration polish | Planned (not started) |

Sprint 1 is **not** complete until Increments 1D–1E are authorized and accepted.

GUI gallery/crop/playback belong to later product sprints after Sprint 1 science core.

---

## 7. Modules

Package: `src/behavioral_review/` (Qt-free).

| Module | Role |
| --- | --- |
| `contracts.py` | Reviewed `undefined_reason` vocabulary; bulk inventory + decisions schema stamps; evidence `manual_removal`; `OP_BULK_LABEL_APPROVAL` in `KNOWN_OPS` / `MARKER_OPS` |
| `undefined_reasons.py` | Reason normalize/classify; evidence mapping; QC summary helper |
| `apply.py` | Ordinary undefined stamp unchanged; bulk removal may request `manually_removed` + `expected_label` precondition |
| `ethogram.py` | Display evidence: `manually_removed` ≠ unobserved automation |
| `qc.py` | Additive reason-aware undefined summaries; total-label coverage preserved |
| `bulk_tasks.py` | Immutable automated exclusive task inventory (1A) |
| `bulk_decisions.py` | Sparse pending decision store + sidecar persistence + approval-boundary helpers + journal epoch extraction (1B/1C) |
| `bulk_apply.py` | First-time whole-label Approve Label API (1C) |

### Primary entry points

```text
build_bulk_task_inventory(behavior_bouts, *, package_run_id, package_dir=None, query=None)
    -> BulkTaskInventory

BulkTaskInventory.by_label(label) / .by_focal(focal_id) / .apply_query(query)

BulkDecisionStore.open_for_draft(draft, inventory, *, writable=None) -> BulkDecisionStore
store.mark_rejected(task_id) / store.restore(task_id) / store.is_marked(task_id)
store.marked_tasks(label) / store.retained_candidates(label) / store.counts(label|None)
store.begin_reopened_staging(label, relative_to_epoch=...)
derive_scientific_approval(...) / build_label_approval_views(...)
extract_structural_approval_epochs(events, *, require_complete_group=True)
extract_authoritative_approval_epochs(events, *, inventory=..., draft_pins=..., cursor_event_seq=...)
assert_approval_group_semantics(epoch, by_seq, *, inventory=..., draft_pins=..., cursor_event_seq=...)
build_proposed_approval_marker_payload(...)

approve_bulk_label(session, store, inventory, *, behavior_name) -> BulkLabelApprovalResult
EditingSession.approve_bulk_label(store, inventory, *, behavior_name)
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

**Remaining limitations (1C):** no scientific reopen/reapprove; no selective undo of older approvals; no generalized multi-file transaction beyond atomic cursor replace; sidecar approval-cache reconciliation on ordinary undo/redo remains reconstructible-cache only (journal cursor is scientific authority).

### Historical approval vs later detailed edits

An active journal approval marker means a complete committed approval group remains active under the cursor. It does **not** prove that every currently reviewed bout still matches the original approval intent after later detailed edits. Ordinary detailed `set_exclusive_label` / status voiding (including R9 status Reject) continue to append after the approval group; the prior epoch can remain active until Increment 1D reopen/reapprove and conflict handling redefine ownership. Do not treat marker presence as geometric or status immutability of the working projection.

### Publication compatibility

Publication eligibility rules are unchanged. Published artifacts reflect committed journal science only. Pending sidecar marks never become accepted science. Contact/SBS remain outside bulk review.

**Exact fixture limitations:** synthetic mini-packages remain ineligible without test-only `patch_s9_currently_eligible` / `hold_s9_currently_eligible`. Those patches are not laboratory end-to-end acceptance evidence and do not claim NAS validation or measured batch-regeneration performance.

### Performance limitations (1C reference path)

1C uses the existing sequential replay/regeneration path. Each rejected removal currently triggers a regeneration during replay (`regeneration_count_estimate ≈ n_rejected`). No global replay optimization and no batch-regeneration equivalence suite in this increment (reserved for **1E**).

Representative local Windows NTFS `tmp_path` timings are collected in `BulkLabelApprovalResult.timing_ms` (`validation_and_conflict_ms`, `compile_ms`, `projection_preview_ms`, `journal_commit_ms`, `sidecar_reconcile_ms`). Soft / machine-dependent only; no hard performance gates.

---

## 11. Architectural constraints for Increments 1D–1E

### Pending decisions and reopening (1D)

A journal-derived applied approval and an editable reopened review are different concepts. Reopened pending marks may coexist with an still-active prior journal epoch and must not be discarded by reconciliation.

### Restoration ownership (1D)

A matching current residual value is insufficient evidence of bulk-edit ownership. Restoration must account for later active overlapping exclusive writes, including same-value writes. Do not confuse independent Contact/SBS channel edits with exclusive-cell ownership unless an existing cross-channel contract establishes a genuine dependency.

### Conflict resolution (1D)

Any unresolved scientific conflict continues to block whole-label approval. Later implementation must provide an explicit achievable resolution path rather than permanent blocking or silent overwrite.

### Batch replay (1E)

Any scoped batch-regeneration optimization requires paired equivalence tests against the existing sequential reference semantics. Do not globally rewrite historical replay.

---

## 12. Validation notes

- Focused synthetic fixtures for 1A–1C acceptance.
- Phase 1 eligibility-bypassed E-session is **not** valid scientific acceptance evidence.
- Do not claim genuine eligible end-to-end lab validation at this increment.
- Do not claim measured NAS performance at this increment.
- Sprint 1 is **not** complete after 1C alone.

### Existing validation limitations

- No eligible end-to-end laboratory validation for bulk review.
- No measured NAS / shared-filesystem performance.
- No Bulk GUI, crop, playback.
- No Increment 1D reopen/reapprove / compensating restoration.
- No Increment 1E batch-regeneration optimization.
- Callers must discard/reopen `BulkDecisionStore` after WriterLock release/reacquire; stale instances remain bound to the prior authorizing `holder_id`.

---

## 13. Contract references

- S10-B: [`implementation_contract.md`](implementation_contract.md) (reviewed residual extension; bulk marker op)
- S8 P4 / finalize: automated `unresolved_invalid_evidence` only
- U15/R8: ordinary Reject status-only
