# S10 Bulk Review — Sprint 5D.1 Correction + Sprint 5B Laboratory Acceptance

**Date:** 2026-12-14  
**Integration baseline:** `ecf1a2e3b77aa549b15fe8c8b6299ada08ff79ab`  
**Genuine source package:** `results_package__20261029T182538`

| Gate | Status |
| --- | --- |
| Sprint 5D.1 D1 correction | **Accepted** and integrated |
| Sprint 5B automated laboratory acceptance | **Complete / accepted** |
| Sprint 5C human layout / Timeline UX | **Accepted** (see [`bulk_review_sprint5c_layout_acceptance.md`](bulk_review_sprint5c_layout_acceptance.md)) |
| Sprint 5C remaining functional human GUI obligations | **Not verified** |
| Entire Bulk Review MVP | **Incomplete** |

This record distinguishes **laboratory API acceptance** (Sprint 5B; complete)
from **human GUI acceptance**. Layout/Timeline UX acceptance is recorded
separately and does **not** close remaining Sprint 5C functional GUI workflow
obligations. Do **not** mark the Bulk Review MVP complete. Do **not** begin
Product Quality Sprint 4, crop policy changes, or alternate-root GUI support
from this integration alone.

Local operational evidence (not committed):

- `_ops_evidence/sprint_5d_d1_correction/`
- `_ops_evidence/sprint_5b_lab_validation__20261213T163810/`
- `_ops_evidence/sprint_5b_continuation_after_d1__20261214T145418/`

Compact machine-readable summary:
[`_bulk_review_sprint5b_5d1_acceptance_summary.json`](_bulk_review_sprint5b_5d1_acceptance_summary.json)

---

## 1. Sprint 5D.1 correction (accepted)

**Defect D1:** reapproval planning emitted two `carried_forward_evidence`
records for unchanged retained tasks (conflict-scan classification evidence +
planning prior-acceptance evidence). Session E approach reapproval produced
210 items / 106 unique task identities. Post-commit authority extraction
skipped the malformed epoch while the scientific journal/projection had
already committed; the reapproval path could fabricate an
`AuthoritativeApprovalEpoch` when extraction missed the new epoch.

**Correction (production):**

- `src/behavioral_review/bulk_reopen.py` — emit exactly one carried-forward
  evidence record per applicable task during planning; stop conflict-scan
  duplication; fail closed if post-commit extraction misses the committed
  reapproval epoch.
- `src/behavioral_review/bulk_decisions.py` —
  `assert_candidate_approval_events_authoritative(...)`.
- `src/behavioral_review/bulk_apply.py` / `bulk_reopen.py` — invoke pre-commit
  candidate approval-group authority validation for approve and reapprove.

**Preserved contracts:** restoration ownership; strict semantic authority
extraction; journal/durable cursor atomicity; WriterLock and source
eligibility; pending decision / reconciliation semantics; no marker-format
migration; no historical journal rewriting; no scientific changes outside D1.

**Malformed historical draft** retained as immutable defect evidence:
`_acceptance_runs/S10_sprint5/E_local/behavioral_review__20261213T144608`
(tip seq 256; 210/106 carried). Supported Undo → corrected reapproval was
demonstrated on a disposable copy only. Malformed active journal tips are
**not** claimed safe or automatically repaired.

---

## 2. Session E laboratory validation summary

Package `results_package__20261029T182538` (genuine production eligibility;
accepted S3 lineage; source digest
`3944c487782866660e1ac8490e32d45525bebf54a3dfab5578d3377b75690830` unchanged).

| Measurement | Result |
| --- | --- |
| Immutable reviewable tasks | **538** |
| Exclusive behavior labels | **7** |
| Crop eligible | **13 / 538** |
| Fallback `insufficient_body_extent` | **404** |
| Fallback `insufficient_reliable_evidence` | **121** |
| Mid-interval focal marker availability | **532 / 538** |
| Corrected reapproval carried-forward | **106 / 106 unique** |
| Post-conflict reapproval carried-forward | **107 / 107 unique** |
| Whole-label conflict blocking | No partial scientific mutation |
| Safe conflict resolution | Undo same-value Detailed Review → safe reapproval |
| Undo/Redo, reconciliation, draft reopen | Verified on corrected draft |
| Unrelated scientific work | Preserved (engaged + Detailed Review) |
| Published artifacts | Applied science included; unapplied pending intent excluded |
| Research-discovery isolation | Acceptance drafts/publications absent from default discovery |
| NAS reapproval carried-forward | **106 / 106 unique** |

Corrected continuous workflow draft:
`_acceptance_runs/S10_sprint5/E_local_5d_d1/behavioral_review__20261213T153551`

---

## 3. Performance and remaining limitations

Scientific **API** wall-clock only (not GUI-thread responsiveness):

| Measurement | Approx. |
| --- | --- |
| Local reapproval | **13.0 s** |
| Post-conflict reapproval | **27.3 s** |
| Blocked conflict validation | **0.1 s** |
| NAS reapproval | **13.5 s** |

- No recorded pre-D1 laboratory reapproval timing (original 5B stopped at D1).
- API timings do **not** establish GUI responsiveness.
- NAS validation used an isolated single-host review-write context, not an
  entirely NAS-resident scientific session.
- Crop availability is low on Session E; accepted crop policy remains unchanged.
- Alternate review-root GUI lifecycle remains unsupported.

Preserved disclosures: Windows atomic-replace `PermissionError` observations;
timestamp-boundary notes; historical native Qt shutdown / teardown aborts.

---

## 4. Regression evidence

| Evidence | Result | Exit |
| --- | --- | --- |
| Pre-fix deterministic D1 failure | AssertionError: 7 items / 4 unique (minimal fixture) | fail (expected) |
| Focused D1 regressions | 4 passed | 0 |
| Full Core 1A–1E + D1 | 174 passed | 0 |
| Genuine-source correction verification | 106/106 + undo/redo/reopen | — |
| Continuous laboratory workflow (post-D1) | Complete including conflict/publish/isolation | — |
| Targeted Ruff (changed files) | All checks passed | 0 |
| Targeted Mypy (3 production modules) | Success: no issues | 0 |
| Publication/QC discovery regressions | 13 passed | 0 |
| Sprint 3 async clean rerun | 13 passed | 0 |

### Sprint 3 async history (accurate; original run not successful)

1. Original isolated run showed `......F...` then
   `Fatal Python error: Aborted` during
   `test_page_undo_redo_after_async_approve`; exit **4294967295**;
   **no specific assertion failure preserved**.
2. Clean rerun: **13 passed**, exit **0**.
3. Root cause **not established**. Do not characterize the original run as
   successful.

---

## 5. Sprint 5C status (layout accepted; functional GUI remaining)

**Human layout / Timeline UX** for Sprint 5C is **accepted** (four-workspace
layout + Detailed Timeline refinements). Authoritative layout record:
[`bulk_review_sprint5c_layout_acceptance.md`](bulk_review_sprint5c_layout_acceptance.md).

Checklist retained locally at
`_ops_evidence/sprint_5b_continuation_after_d1__20261214T145418/reports/SPRINT_5C_HUMAN_CHECKLIST.md`.

Still required under human observation (not claimed by layout acceptance):
full-arena/crop presentation usefulness, marking and whole-label confirmation
UX, reopen/reapprove, Undo/Redo, conflict presentation, publication warning
dialog, visible E-scale responsiveness, and application shutdown — under a safe
isolated acceptance draft context.
