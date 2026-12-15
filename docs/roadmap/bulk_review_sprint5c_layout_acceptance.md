# S10 Bulk Review — Sprint 5C Layout & Timeline UX Acceptance

**Date:** 2026-12-15  
**Integration baseline (pre-commit):** `36e7397756d3fbb4e47a76df83b193c3dc445b0e`  
**Scope:** Presentation / workspace layout and Detailed Timeline editing UX only.

| Gate | Status |
| --- | --- |
| Four-workspace layout (human desktop) | **Accepted** by the researcher |
| Detailed Timeline UX refinements (human desktop) | **Accepted** by the researcher |
| Scientific Core | **Unchanged** |
| Sprint 5D.1 D1 correction | **Accepted** and integrated (prior) |
| Sprint 5B automated laboratory API acceptance | **Complete / accepted** (prior) |
| Sprint 5C remaining functional human GUI obligations | **Not verified** |
| Entire Bulk Review MVP | **Incomplete** |
| Product Quality Sprints 4–5 | **Deferred** (not authorized) |

This record covers **human layout acceptance** only. It does **not** close
Sprint 5C human GUI acceptance as a whole and does **not** mark the Bulk Review
MVP complete.

---

## 1. Accepted layout and Timeline UX

Accepted presentation corrections integrated in this closure:

- Four task-oriented workspaces: Detailed Timeline, Detailed Gallery, Bulk
  Review, Publish & Export.
- Gallery-first presentation with dominant geometry for gallery/bulk media.
- Detailed Timeline splitters and a scrollable editing rail.
- Behavior terminology (user-facing “Behavior” / “Apply behavior”).
- Collapsible Contact/SBS editing and edit history.
- Optional Contact/SBS ethogram lane visibility (presentation chrome only).
- Shared Undo/Redo controls (rail duplicates removed).
- Workspace lifecycle and state preservation across workspace switches.

Ethogram change is display-name presentation only
(`Exclusive …` → `Behavior …`); lane identities and scientific stores are
unchanged.

---

## 2. Explicitly not claimed

The following Sprint 5C human GUI obligations remain **outstanding** and were
**not** verified by this layout acceptance:

1. Complete user-facing GUI workflow under human observation (draft
   create/close/reopen, marking, whole-label approval, reopen/reapprove,
   conflict presentation/navigation, Undo/Redo, publication confirmation).
2. Practical usefulness assessment of full-arena and focused-crop modes on
   laboratory sessions (beyond prior Sprint 5B crop census).
3. Pose-enabled GUI playback responsiveness on laboratory sessions.
4. Application shutdown behavior in the intended laboratory GUI environment.

Do **not** treat researcher acceptance of layout/UX chrome as functional
workflow acceptance.

---

## 3. Preserved limitations

- Known Qt teardown / native abort observations on some GUI test exits
  (assertions may complete; process exit can still be non-zero).
- Windows atomic-replace `PermissionError` observations.
- Alternate review-root GUI lifecycle remains unsupported.
- Session E crop availability remains low; accepted crop-safety policy
  unchanged.
- Product Quality Sprints 4 and 5 remain deferred until explicitly authorized.

---

## 4. Regression evidence (layout/UX scope)

| Evidence | Result | Exit |
| --- | --- | --- |
| `tests/ui/test_s10_timeline_rail_polish.py` | 4 passed | 0 |
| Focused layout core (`four_workspace`, `detailed_timeline` reachability, splitter persistence) | 3 passed | 0 |
| `scripts/_s10_timeline_rail_polish_shots.py` (prior capture) | completed | 0 |
| Full `tests/ui/test_s10_workspace_layout_5c.py` | known Qt teardown abort on `test_open_in_editor_and_conflict_navigate_to_timeline` after assertions | non-zero (`-1073740791` / `0xC0000409`) |

Local operational evidence (not committed):

- `_ops_evidence/sprint_5c_workspace_layout__*/`
- `_ops_evidence/sprint_5c_timeline_accessibility__*/`
- `_ops_evidence/sprint_s10_timeline_rail_polish__20261215T144316Z/`

Authoritative prior laboratory API record:
[`bulk_review_sprint5b_5d1_acceptance.md`](bulk_review_sprint5b_5d1_acceptance.md).
