# Subsystem 10 — Bulk Behavioral Review MVP

**Status:** Increment 1A **architecturally accepted** (scientific residual contract, reason-aware S10 QC, stable automated-bout inventory). Sprint 1 remains incomplete; do not begin Increment 1B until authorized.  
**Date:** 2026-12-07  
**Baseline:** `14ca3094c4dfa15ba8d3800b67af9e71ce90afd4`  
**Scope (1A):** Reviewed-only `undefined_reason` extension, reason-aware QC/evidence mapping, Qt-independent automated-bout inventory.  
**Non-scope (1A):** Pending decision store, bulk approval paint, reopen, gallery UI, crop/overlays/playback, Product Quality Sprint 4, S8 arbitration changes, scientific artifact mutation.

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
- Publication, CSV V1/V2, PI, and overlay contracts remain compatible; schemas are not silently widened for exports in 1A.

---

## 5. Single-session workflow (Phase 2 agreed)

Shared S10 page chrome (session / S9 source / draft / publish) plus three modes:

`Detailed Timeline | Detailed Gallery | Bulk Review`

Bulk workspace (later increments implement UI):

1. Open eligible S9 package + working draft (existing pins/locks).
2. Build immutable automated exclusive task inventory for the package.
3. Select a reviewable exclusive label (source-derived; includes MD/engaged; excludes Contact/SBS/`undefined`).
4. Mark pending reject/restore per task in a draft sidecar (**not** scientific mutation).
5. **Approve Label…** confirms whole-label scope (both focals, all tasks of that label). Conflicts block the entire approval; no partial apply.
6. On success: one undo-group journal commit writes removals + retained acceptances + approval marker; then sidecar approval cache updates.
7. **Reopen Label** returns to editable pending marks without discarding later non-overlapping label epochs; reapprove uses compensating events + ownership checks.
8. Publish remains journal-committed science only; pending sidecar marks are not published science.

---

## 6. Sprint 1 increments

| Increment | Scope | Status |
| --- | --- | --- |
| **1A** | Scientific contract docs; reason-aware reviewed handling; stable task inventory + tests | **Architecturally accepted** |
| **1B** | Pending decision sidecar; reopen staging; journal-derived approval detection / reconcile helpers | Planned (not started) |
| **1C** | Conditional removal paint; ownership/conflict scanner; whole-label Approve/Reapprove commit | Planned (not started) |
| **1D** | Scoped batch regeneration + paired sequential equivalence tests | Planned (not started) |
| **1E** | Headless recovery/fault integration for approve/reopen paths (still no Bulk GUI) | Planned (not started) |

Sprint 1 is **not** complete until Increments 1B–1E are authorized and accepted.

GUI gallery/crop/playback belong to later product sprints after Sprint 1 science core.

---

## 7. Modules (Increment 1A)

Package: `src/behavioral_review/` (Qt-free).

| Module | Role |
| --- | --- |
| `contracts.py` | Reviewed `undefined_reason` vocabulary; bulk inventory schema stamps; evidence `manual_removal` |
| `undefined_reasons.py` | Reason normalize/classify; evidence mapping; QC summary helper |
| `apply.py` | Ordinary undefined stamp unchanged; payload may request `manually_removed` |
| `ethogram.py` | Display evidence: `manually_removed` ≠ unobserved automation |
| `qc.py` | Additive reason-aware undefined summaries; total-label coverage preserved |
| `bulk_tasks.py` | Immutable automated exclusive task inventory |

### Primary entry points

```text
build_bulk_task_inventory(behavior_bouts, *, package_run_id, package_dir=None, query=None)
    -> BulkTaskInventory

BulkTaskInventory.by_label(label) / .by_focal(focal_id) / .apply_query(query)
summarize_undefined_reason_coverage(states) -> dict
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
- Filters/sorts are presentation-only and do not change identities.
- No silent row truncation.

---

## 9. Architectural constraints for Increments 1B–1D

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

## 10. Validation notes

- Focused synthetic fixtures only for 1A acceptance.
- Phase 1 eligibility-bypassed E-session is **not** valid scientific acceptance evidence.
- Do not claim genuine eligible end-to-end lab validation at this increment.

---

## 11. Contract references

- S10-B: [`implementation_contract.md`](implementation_contract.md) (reviewed residual extension)
- S8 P4 / finalize: automated `unresolved_invalid_evidence` only
- U15/R8: ordinary Reject status-only
