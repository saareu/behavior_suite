# Subsystem 10 — Bulk Behavioral Review MVP

**Status:** Increment 1A **architecturally accepted**. Increment 1B **architecturally accepted** (pending decision store + draft sidecar persistence + live write-time WriterLock ownership + approval-boundary helpers). Sprint 1 remains incomplete.  
**Date:** 2026-12-07  
**Baseline (1B start):** `a9f3d0e1ec7292b1cd72f7758adb28116ae215bf`  
**Scope (1B):** Sparse pending reject/restore decision store; `working/bulk_review_decisions.json` persistence under existing WriterLock; reconstructible approval-cache + reopen staging contract; pure reconciliation helpers with explicit authoritative approval inputs.  
**Non-scope (1B):** Scientific Approve Label paint; full reopen/reapprove engine; ownership conflict scanner; batch projection optimization; Bulk GUI; gallery crop/overlays/playback; Product Quality Sprint 4; S8/S9 mutation; publication changes.

Binding decisions: Phase 2 Architecture Report + Final Architecture Addendum (accepted), including scientific residual `undefined` + `undefined_reason="manually_removed"`. Increment 1A implementation of that contract is accepted.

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

`undefined` exclusive bouts are **not** bulk-reviewable positives (they are residuals, including post-removal).

---

## 2. Reviewed-only `undefined_reason` extension

Automated S8 publish semantics are unchanged:

| Path | `behavior_label` | `undefined_reason` | Notes |
| --- | --- | --- | --- |
| S8 finalize (automated) | `undefined` | `unresolved_invalid_evidence` | Weak/unresolved evidence; exclusive `pred_*` = 0 |
| Ordinary S10 `set_exclusive_label→undefined` | `undefined` | `manual_review` when empty | Historical ordinary edit stamp; **unchanged** |
| Bulk scientific removal (Approve, later increments) | `undefined` | `manually_removed` | Researcher rejected classification without assigning an alternative; `label_reconstruction=manual_review`; exclusive `pred_*` = 0 |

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
| Timing | Immediate status overlay | Only on whole-label Approve (later increments) |
| Authority | Status overlay / journal status ops | Active correction journal |

---

## 4. Automated S8/S9 immutability

- Bulk Review never rewrites S7/S8/S9 trees.
- Inventory reads packaged S9 exclusive bouts under existing eligibility and digest pins.
- Publication, CSV V1/V2, PI, and overlay contracts remain compatible; schemas are not silently widened for exports in 1A/1B.

---

## 5. Single-session workflow (Phase 2 agreed)

Shared S10 page chrome (session / S9 source / draft / publish) plus three modes:

`Detailed Timeline | Detailed Gallery | Bulk Review`

Bulk workspace (later increments implement UI):

1. Open eligible S9 package + working draft (existing pins/locks).
2. Build immutable automated exclusive task inventory for the package.
3. Select a reviewable exclusive label (source-derived; includes MD/engaged; excludes Contact/SBS/`undefined`).
4. Mark pending reject/restore per task in a draft sidecar (**not** scientific mutation) — **Increment 1B**.
5. **Approve Label…** confirms whole-label scope (both focals, all tasks of that label). Conflicts block the entire approval; no partial apply.
6. On success: one undo-group journal commit writes removals + retained acceptances + approval marker; then sidecar approval cache updates.
7. **Reopen Label** returns to editable pending marks without discarding later non-overlapping label epochs; reapprove uses compensating events + ownership checks.
8. Publish remains journal-committed science only; pending sidecar marks are not published science.

---

## 6. Sprint 1 increments

| Increment | Scope | Status |
| --- | --- | --- |
| **1A** | Scientific contract docs; reason-aware reviewed handling; stable task inventory + tests | **Architecturally accepted** |
| **1B** | Pending decision sidecar; reopen staging; journal-derived approval detection / reconcile helpers; live write-time WriterLock ownership | **Architecturally accepted** |
| **1C** | Conditional removal paint; ownership/conflict scanner; whole-label Approve/Reapprove commit | Planned (not started) |
| **1D** | Scoped batch regeneration + paired sequential equivalence tests | Planned (not started) |
| **1E** | Headless recovery/fault integration for approve/reopen paths (still no Bulk GUI) | Planned (not started) |

Sprint 1 is **not** complete until Increments 1B–1E are authorized and accepted.

GUI gallery/crop/playback belong to later product sprints after Sprint 1 science core.

---

## 7. Modules

Package: `src/behavioral_review/` (Qt-free).

| Module | Role |
| --- | --- |
| `contracts.py` | Reviewed `undefined_reason` vocabulary; bulk inventory + decisions schema stamps; evidence `manual_removal`; proposed approval-marker op constant (not wired into `KNOWN_OPS`) |
| `undefined_reasons.py` | Reason normalize/classify; evidence mapping; QC summary helper |
| `apply.py` | Ordinary undefined stamp unchanged; payload may request `manually_removed` |
| `ethogram.py` | Display evidence: `manually_removed` ≠ unobserved automation |
| `qc.py` | Additive reason-aware undefined summaries; total-label coverage preserved |
| `bulk_tasks.py` | Immutable automated exclusive task inventory (1A) |
| `bulk_decisions.py` | Sparse pending decision store + sidecar persistence + approval-boundary helpers (1B) |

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
build_proposed_approval_marker_payload(...)  # 1C payload shape only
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
- Filters/sorts are presentation-only and do not change identities or pending decisions.
- No silent row truncation.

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

Approved Increment 1B decisions:

- **Lazy sidecar creation.** Missing sidecar on a valid draft initializes an empty in-memory decision set and does not write until the first durable mutation (historical drafts remain compatible).
- **Sparse pending decisions.** Persist only `rejected_task_ids` per label; unmarked tasks are retained candidates by absence.
- **Live write-time ownership validation.** Durable writes re-check the originating draft's live `WriterLock` (same pattern as `EditingSession._require_editing_gate`), plus on-disk `holder_id` ownership (same idea as publication eligibility). Open-time boolean lock snapshots are not sufficient authorization.
- **Read-only reconciliation performs no writes.** Inspection / lockless opens never mutate the sidecar.
- **Writable cache repair requires valid ownership.** Approval-cache reconciliation that persists must pass the same live ownership gate.
- **Journal remains scientifically authoritative.** Sidecar `approval_state_cache` is reconstructible only.
- **Missing approval intent fails closed.** Helpers never invent journal approval evidence.
- **Applied approval and reopened staging remain distinct.** Reopened pending marks may coexist with an still-active prior journal epoch and must not be discarded by reconciliation.
- **Proposed approval marker stays outside `KNOWN_OPS` until 1C.**

Operational rules:

- Decision writes require a writable store bound to the originating `WorkingDraft`, a live held `WriterLock` on that draft, matching on-disk `holder_id`, and the same acquisition `holder_id` that authorized the store at open.
- No second writer lock. Do not redesign `WriterLock` globally for 1B.
- A lock belonging to another draft cannot authorize writes: path/pins remain draft-bound, and authorization always consults the store's own draft lock.
- Mark/restore/persist/`begin_reopened_staging`/writable cache reconciliation all share the centralized live ownership gate before replacing the sidecar.
- Mark/restore persist through `draft._atomic_write_json` (`*.tmp` + fsync + `os.replace`).
- On persistence or ownership failure: previous valid sidecar is preserved; in-memory mutation for that failed operation is rolled back; the caller observes an explicit domain error (success is never reported as durable).
- Load validates schema version, review-run identity, parent package identity, and required digest pins before accepting content. Corrupted / mismatched sidecars fail closed and are never silently reset to empty or retargeted to another S9 package.

#### Stale-store and lock-reacquisition behavior

`WriterLock.is_held` is an in-memory flag on one lock object. Release clears `_held` and `holder_id`. A later acquire (same object or a different `WriterLock` on the same draft path) mints a new `holder_id`.

| Scenario | Required outcome |
| --- | --- |
| Writable store with valid live lock | Persist allowed |
| Writable open without held lock | Rejected at open |
| Store mark/restore/persist after its lock is released | Rejected; sidecar unchanged; in-memory rolled back |
| Writable cache reconciliation after release | Rejected; sidecar unchanged; in-memory rolled back |
| Reopened staging persist after release | Rejected |
| Stale store A while draft B owns its own lock | Cannot write A's sidecar; cannot retarget B |
| Stale store A after same draft reopened by a new writable context | Cannot overwrite newer decisions |
| Same lock object released then reacquired | New `holder_id` does **not** revive the old store; reopen a new `BulkDecisionStore` under the new acquisition |
| Idempotent mark/restore no-ops | Remain no-ops without durable mutation |

Live `is_held` alone is **not** enough after release/reacquire of the same lock object: a stale in-memory decision set could otherwise overwrite decisions persisted by a newer writer. Binding the store to the authorizing acquisition `holder_id` closes that gap without introducing a second lock system or an elaborate generation protocol.

### Scientific isolation

Mark/restore must not:

- append correction events or advance the journal cursor;
- rebuild the scientific projection or regenerate reviewed bouts;
- change behavior labels, predictions, or existing bout review statuses;
- modify S8/S9 source artifacts;
- publish reviewed results.

### Future approval epoch interface (1C payload proposal)

Proposed journal marker op constant (not added to `KNOWN_OPS` in 1B):

`bulk_label_approval_marker`

Proposed payload (`behavioral_review_bulk_label_approval_marker_v1`) includes:

- `epoch_id`, `behavior_name`, `review_run_id`, `parent_package_run_id`
- `undo_group_id`, `first_event_seq`, `last_event_seq`
- `rejected_task_ids`, `retained_task_ids` (task-intent for deterministic recovery)
- `inventory_package_run_id`, `n_rejected`, `n_retained`

Helpers accept explicit `AuthoritativeApprovalEpoch` inputs only. Missing or incompatible approval intent fails closed. Reopened staging stores `relative_to_approval_epoch_id` so new pending marks survive restart even when a prior journal approval epoch remains active.

Approve commit order (later increments): validate → journal append/fsync → atomic cursor → **then** sidecar cache update.

---

## 10. Architectural constraints for Increments 1C–1D

### Pending decisions and reopening

A journal-derived applied approval and an editable reopened review are different concepts.

A reopened label may have:

- An active prior approval epoch in the journal.
- New pending decisions relative to that epoch.

Sidecar reconciliation must **not** discard those new pending decisions merely because an earlier approval remains active.

### Approval authority

Completed applied approvals are derived from the active committed journal.  
Sidecar flags alone cannot establish approval.  
Undo, redo, later detailed corrections, and restart must be handled consistently.

### Restoration ownership

A matching current residual value is insufficient evidence of bulk-edit ownership.  
Restoration must account for later active overlapping exclusive writes, including same-value writes.  
Do not confuse independent Contact/SBS channel edits with exclusive-cell ownership unless an existing cross-channel contract establishes a genuine dependency.

### Conflict resolution

Any unresolved scientific conflict blocks whole-label approval.  
No partial approval.  
Later implementation must provide an explicit achievable resolution path rather than permanent blocking or silent overwrite.

### Batch replay

Any scoped batch-regeneration optimization requires paired equivalence tests against the existing sequential reference semantics.  
Do not globally rewrite historical replay.

---

## 11. Validation notes

- Focused synthetic fixtures only for 1A/1B acceptance.
- Phase 1 eligibility-bypassed E-session is **not** valid scientific acceptance evidence.
- Do not claim genuine eligible end-to-end lab validation at this increment.
- Do not claim measured NAS performance at this increment.
- Sprint 1 is **not** complete after 1B alone.

### Local NTFS performance (populated sidecar)

Representative local Windows NTFS `tmp_path` measurements from Increment 1B acceptance (includes atomic persist + live ownership check; soft caps only; machine-dependent):

| Case | Mark | Restore |
| --- | --- | --- |
| 500 tasks | ~10.0 ms | ~7.6 ms |
| 5,000 tasks | ~13.1 ms | ~5.4 ms |
| 5,000 tasks with ~500 rejected already | ~4.8 ms additional mark | ~6.0 ms restore |

Mechanism: `tmp` + fsync + `os.replace` via `draft._atomic_write_json`.

### Existing validation limitations

- No eligible end-to-end laboratory validation for bulk review.
- No measured NAS / shared-filesystem performance.
- No Increment 1C scientific approval, conflict scanning, removal paint, GUI, crop, playback, or publication changes.
- Callers must discard/reopen `BulkDecisionStore` after WriterLock release/reacquire; stale instances remain bound to the prior authorizing `holder_id`.

---

## 12. Contract references

- S10-B: [`implementation_contract.md`](implementation_contract.md) (reviewed residual extension)
- S8 P4 / finalize: automated `unresolved_invalid_evidence` only
- U15/R8: ordinary Reject status-only
