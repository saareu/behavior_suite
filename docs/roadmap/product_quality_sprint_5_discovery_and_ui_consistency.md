# Product Quality Sprint 5 — Discovery Cost & UI Consistency

**Status:** Authorized. Phase 0 accepted. Architectural decisions locked.
Increment A (GUI-thread isolation) is **accepted and integrated**.
Increment B (S9 discovery and authoritative source-consistent packaging),
including B.1–B.4, is **accepted and integrated**.
Increment C.0 (system-wide scientific validation safety audit) is **accepted**.
Increment C.1 (S7/S8 authoritative execution and publication), including the
publication-seal correction, is **accepted and integrated**.
Increment C.2a (S9 export and legacy CSV scientific authorization) is
**accepted and integrated**. Increment C.2b (S10 scientific authorization) is
the **next planned increment** and is not started. Increment C.5
(scientific output-integrity audit) is **planned and not started**.
Increments C.2c, C.3, C.4, and D–F are not started. Sprint 5 is **not**
complete.  
**Date:** 2026-12-30  
**Baseline (Phase 0 / Increment A):** `d087f1c150cc9d3245820d8003ba24d49e2e961a`  
**Baseline (Increment B):** `e1c79554fa696124e17f51099b6913b6c8553a0b`  
**Baseline (Increment C.0 / C.1):** `f8b46ad8c578f3e292f707c178333247780c866c`  
**Baseline (Increment C.2a integration):** `9e44c2ff2f454953091710b19f3f579195fe3ce9`  
**Scope:** Discovery cost reduction and cross-subsystem UI consistency (original
post-C3 P2 package), plus the accepted C.0 scientific-authorization sequence.  
**Authority:** Phase 0 Architecture, Performance and UI Consistency Audit
accepted; Increment A authorized, verified, and integrated; Increment B
including B.1–B.4 accepted and integrated; Increment C.0 accepted; Increment
C.1 accepted and integrated under the revised sequence below. Increment C.2a
is accepted and integrated. Increment C.2b is the next planned increment.
Increment C.5 is planned and not started.  
**Related:** [`active_development_priority.md`](active_development_priority.md),
[`product_quality_sprint_5_increment_b_architecture.md`](product_quality_sprint_5_increment_b_architecture.md),
[`product_quality_sprint_4_workflow_continuity.md`](product_quality_sprint_4_workflow_continuity.md),
[`product_quality_sprint_1_async_discovery.md`](product_quality_sprint_1_async_discovery.md).

Do **not** begin Increments C.2b, C.2c, C.3–C.5, or D–F from this document.
Do **not** mark Sprint 5 complete.
Do **not** mark the S10 Bulk Review MVP complete.

---

## Objective

Improve laboratory discovery cost and operator-facing UI consistency after
workflow Continuity (Sprint 4), without weakening eligibility, provenance, or
source-selection contracts.

---

## Locked architectural decisions (2026-12-17)

These decisions authorize Sprint 5 and bind Increments A and B. Increment C.0
accepted a revised scientific-authorization sequence. Increment C.1 is
accepted separately. These original decisions do not authorize Increments
C.2a–C.5 or D–F. C.2a was authorized, accepted, and integrated separately.

1. Preserve authoritative scientific validation, provenance, and dependency
   checks.
2. Prefer operation-scoped validation reuse.
3. Retain the existing process-local cache for now, but explicitly audit
   whether its fingerprint keys cover all relevant transitive dependencies
   before expanding its use.
4. Do not introduce persistent or TTL-based scientific eligibility caches.
5. For Increment B, investigate listing S9 packaging candidates separately
   from fully validating the selected source. Unvalidated candidates must
   never be represented as confirmed eligible.
6. Preserve authoritative validation at scientific execution and publication
   boundaries.
7. Prefer inline discovery errors.
8. Retain S2/S4 hard-navigation locks for now.
9. Discovery cancellation may be introduced only through existing task
   infrastructure with safe cancellation and stale-result handling.
10. S10 Refresh discovery must not silently close an active draft or release
    WriterLock.
11. Responsive layout correction, including the S10 Bulk minimum-height
    restriction, is included in Increment E.
12. No NAS session copying is authorized.
13. No broad Qt teardown or WriterLock redesign.
14. Reuse existing task runners and page-local status ownership.

---

## Increment plan

| Increment | Scope | Status |
| --- | --- | --- |
| A | GUI-thread isolation of remaining expensive session-open, handoff, rediscovery, and redundant PI-report refresh work | **Accepted and integrated** |
| B | S9 candidate listing vs selected-source validation; memoization audit before cache expansion | **Accepted and integrated** (including B.1–B.4) |
| C.0 | System-wide scientific validation safety audit | **Accepted** |
| C.1 | S7/S8 authoritative execution and publication | **Accepted and integrated** |
| C.2 | S9 exports, S10, Overlay and PI authorization | Subdivided into C.2a/C.2b/C.2c |
| C.2a | S9 exports and legacy CSV scientific authorization | **Accepted and integrated** |
| C.2b | S10 scientific authorization | **Next planned; not started** |
| C.2c | Overlay and PI authorization | Not started |
| C.3 | S6 execution and digest freshness | Not started |
| C.4 | Cross-session identity and legacy compatibility | Not started |
| C.5 | Scientific output-integrity audit | **Planned; not started** |
| D | Shared status and error presentation, including inline discovery-error consistency | Not started |
| E | Responsive layout, including S10 Bulk minimum-height | Not started |
| F | Remaining Sprint 5 verification and acceptance | Not started |

### Increment A — GUI-thread isolation

Move these expensive operations off the GUI thread:

1. S2 post-apply handoff validation.
2. S1 and S3 session-opening discovery work.
3. S4/S5/S6 post-cancellation and post-failure rediscovery.
4. S10 PI-report discovery triggered by UI refresh, where safe and
   demonstrably redundant.

Constraints:

- Separate filesystem and scientific validation work from Qt widget updates.
  Never move `QWidget` operations to worker threads.
- Reuse existing `GuiTaskRunner`, controller interfaces, request identity, and
  stale-result rejection.
- Preserve existing source-selection behavior, cancellation semantics, hard
  locks, session lifecycle, and scientific validation.
- Do not introduce automatic scientific processing.
- Keep synchronous controller APIs for tests and headless use. Pages schedule
  collect-on-worker / apply-on-GUI work.
- Do not change S10 Refresh so that it closes a draft or releases WriterLock.
  Decision 10 remains binding; Increment A item 4 is PI-report discovery only.

**Increment A status: accepted and integrated** against baseline
`d087f1c150cc9d3245820d8003ba24d49e2e961a`. Final concurrency and lifecycle
verification found no blocking defect. No new concurrency infrastructure was
introduced.

#### Verification (2026-12-20)

Focused coverage used deterministic `Gate` barriers rather than timing sleeps.

| Area | Result |
| --- | --- |
| S2 handoff identity | Changing the selected run while handoff validation is in flight cannot apply a stale result, change eligibility, or authorize Continue for a different run. Post-run S3 navigation still lands on the completed review session. |
| S1/S3 controller isolation | Stale open workers do not mutate live controller/session state before rejection. Overlapping opens, failed opens, retry, and close during an in-flight S3 open were covered. Widget updates remained on the GUI thread. |
| S4/S5/S6 serialization | Post-cancellation and post-failure rediscovery cannot re-enable scientific execution while the previous runner is still active. S2/S4 hard navigation locks and existing cancellation semantics were preserved. |
| S10 PI discovery | Stale-session and out-of-order completion were rejected. PI summary refresh runs after successful report creation and explicit refresh. Same-session reuse does not suppress those necessary updates. Draft/WriterLock refresh semantics were not modified. |

Suites:

- `tests/ui/test_increment_a_gui_isolation.py`
- `tests/ui/test_increment_a_concurrency_verification.py`
- Related S2/S3 handoff, S3 video, S4/S5/S6 discovery/cancellation, PI GUI,
  and Sprint 4 stabilization regressions

Recorded process outcomes for this verification: **14** focused concurrency
tests passed (exit **0**); **140** related GUI/regression tests passed
(exit **0**). Known Qt native-abort debt remains disclosed separately and is
not reclassified by these clean exits.

#### Measured performance (Session E, offscreen Qt)

Session: `test_cases/E_full_session_integration`.  
Mode: `QT_QPA_PLATFORM=offscreen`. Visible Windows GUI operator pass was not
run in this environment.

Sprint 1 left S2 selection-time S3 handoff validation on the GUI thread
(~0.8–2.7 s first-paint delay; very low timer-tick counts). Increment A moves
that work off the GUI thread.

| Path | Entry return | Until idle | Event-loop ticks while waiting |
| --- | ---: | ---: | ---: |
| S2 cold `set_session` (includes async handoff) | 3.1 ms | 3008 ms | 137 |
| S2 warm `set_session` | 2.7 ms | 1320 ms | 44 |
| S2 handoff only, after discovery | — | 1231 ms | 33 |
| S1 project open | 1.0 ms | 382 ms | — |
| S3 session open | 1.0 ms | 4655 ms | — |
| S4 cold `set_session` | 13.0 ms | 464 ms | 14 |
| S5 cold `set_session` | 2.0 ms | 5154 ms | 311 |
| S6 cold `set_session` | 2.4 ms | 3352 ms | 94 |
| S10 PI discovery after `refresh_from_state` | 71.8 ms page refresh | 15 ms PI idle | — |
| S10 explicit PI refresh schedule | 0.9 ms | — | — |

Interpretation: page entry points return immediately; scientific duration is
intentionally similar; the GUI event loop continues during S2 handoff. Same-
session S10 `refresh_from_state` returned in 50.7 ms and did not start a
redundant PI scan. Explicit PI refresh and successful report creation still
force a new scan.

#### Remaining Increment A limitations

- Headless/controller APIs remain synchronous for tests.
- S2 `finish_run` / Continue `build_s3_handoff` still perform authoritative
  discovery or handoff validation on the calling thread at the execution
  boundary.
- S4/S5/S6 successful-run rediscovery still uses the existing synchronous
  `refresh_discovery()` path; Increment A moved only post-cancellation and
  post-failure rediscovery.
- Destroying a page while its open/discovery/`QThread` is still running remains
  unsafe; MainWindow close waits on `has_running_task`.
- S2/S4 hard-navigation locks remain in force while discovery, handoff, or
  rediscovery is active.
- Cooperative cancellation only; stale-result discard is the safety net when
  workers cannot be interrupted mid-validation.
- S10 Refresh discovery must still not silently close an active draft or
  release WriterLock. That draft/WriterLock refresh issue remains **explicitly
  outstanding** and was not modified in Increment A.
- Known Windows/Qt native teardown aborts remain unresolved disclosed debt.
  Do not classify aborting runs as passed. The aborted
  `test_open_in_editor_and_conflict_navigate_to_timeline` run remains **not
  passed**.

### Increment B — S9 listing, authoritative validation, and consumed snapshots

Increment B lists S9 packaging candidates separately from fully validating the
selected source. Unvalidated candidates are never represented as confirmed
eligible. Authoritative scientific execution and publication collect fresh
evidence. Immutable consumed-byte snapshots bind hash and parse to the same
bytes. Independent publication revalidation remains a fresh live-source check.

Architecture:
[`product_quality_sprint_5_increment_b_architecture.md`](product_quality_sprint_5_increment_b_architecture.md).

**Increment B status: accepted and integrated** against baseline
`e1c79554fa696124e17f51099b6913b6c8553a0b`, including B.1 authoritative
execution validation, B.2/B.3 operation-scoped reuse, and B.4 consumed-byte
snapshots.

#### Verification (2026-12-24)

| Area | Result |
| --- | --- |
| Listing vs selected validation | Candidate listing does not packaging-validate every S8 run. Unvalidated sources cannot authorize packaging. Selected confirmation is asynchronous and identity-gated. |
| Authoritative scopes | Execution, selected confirmation, and publication collect fresh evidence. Nested publication revalidation uses an independent fresh scope. Historical process-local cache hits do not authorize packaging. |
| Consumed snapshots | Hash and parse use the same captured bytes. Files `<= 64 MiB` stay in memory; larger consumed files use a private temporary snapshot. Session E consumed tables remained in memory. The real `> 64 MiB` path was exercised with disposable synthetic artifacts. |
| Publication consistency | Demonstrated same-size preserved-mtime replacement between hash and parse cannot publish sibling science. Independent pre-publication revalidation remains live. |
| Missing `session_root` | Same-session historical artifacts without recorded `session_root` remain usable. Intact foreign S8 lineage with omitted `session_root` fails closed because prepared sync/video must belong to the packaging session. |

Suites:

- `tests/ui/test_increment_b_s9_discovery.py`
- `tests/ui/test_increment_b_final_safety.py`
- `tests/ui/test_increment_b1_authoritative_validation.py`
- `tests/ui/test_increment_b3_authoritative_reuse.py`
- `tests/ui/test_increment_b4_hash_consumption.py`
- `tests/project/test_authoritative_validation_policy.py`
- `tests/project/test_consumed_artifact_snapshot.py`
- `tests/results_packaging/test_missing_session_root_compat.py`
- Related S9 eligibility, publication, runner, GUI, and responsiveness regressions

Recorded process outcomes for this integration: **122** focused B.1–B.4 /
snapshot / packaging tests passed (exit **0**); **4** missing-`session_root`
compatibility tests passed (exit **0**); **39** S9 discovery/GUI/safety tests
had passing assertions, with process exit **`-1073740791`** (`0xC0000409`)
from known Qt teardown abort after assertions. That aborting run is **not**
classified as passed. Known Qt native-abort debt remains disclosed separately.

#### Remaining Increment B limitations

- Prepared video keeps the existing path / recorded-hash / size-mtime contract.
- Unparsed S6/S7 lineage files remain stream-hashed.
- Artifacts that omit recorded `session_root` skip the identity check. Intact
  foreign prepared sources still fail closed. Rewriting a foreign run's
  prepared-source paths onto the packaging session remains a compatibility
  limitation.
- Consumed files larger than 64 MiB use private temporary snapshots for the
  duration of one authoritative scope.
- Inline discovery-error consistency remains Increment D.
- S10 Refresh draft/WriterLock semantics remain outstanding.

### Increment C.1 — S7/S8 authoritative execution and publication

S7 inference and S8 arbitration collect fresh authoritative evidence at
execution. Scientific artifacts are staged while the run remains ineligible.
An independent `authoritative_validation_scope(fresh=True)` then revalidates
live sources against the identities recorded at execution. Only a successful
`run_meta.json` write seals completion. Success notifications run after that
seal. A callback failure after the seal does not delete or reclassify the
committed result.

The existing pre-publication revalidation was moved to after staging. No third
full validation walk was added. A normal publication uses two fresh
authoritative boundaries: execution and final publication.

**Increment C.1 status: accepted and integrated** against baseline
`f8b46ad8c578f3e292f707c178333247780c866c`, including the publication-seal
correction.

#### Verification (2026-12-29)

| Area | Result |
| --- | --- |
| Seal order | Staging, fresh revalidation, then the completion seal. Discovery while artifacts are staged stays ineligible. |
| Source drift | S3 supersession, same-size preserved-mtime replacement, model and feature-spec drift, S7 wide-table replacement or deletion, and invalidation at the latest pre-seal point fail closed. |
| Cleanup | Failed revalidation removes staged science where possible, records failed status, and leaves historical runs unchanged. Cleanup failure is reported and is not treated as success. |
| Cancellation | Cancellation immediately before publication cancels the run. Cancellation after publication starts is ignored. |
| Scientific outputs | Session E S7 prediction tables and S8 state/bout tables matched the earlier C.1 outputs. |

Recorded process outcomes:

- `tests/behavioral_inference`: **160 passed, 1 skipped**, exit **0**.
- `tests/behavioral_arbitration`: **149 passed**, exit **0**.
- S4, S5, S6, and project validation suites: exit **0**.
- Ruff on the C.1 paths: exit **0**. Repository-wide Ruff still reports 9
  pre-existing findings outside those paths, exit **1**.
- Mypy on the C.1 production modules: exit **1**, limited to missing pandas
  stubs already present on the baseline. The S8 page reports missing PySide6
  stubs and one pre-existing unused `type: ignore`.
- S8 GUI assertions: **17 passed**. The process then aborted with
  **`-1073740791`** (`0xC0000409`). That aborting run is **not** classified
  as passed. S7 GUI assertions likewise completed and then aborted with the
  same code. Cancellation and responsiveness GUI suites exited **0**.

#### Session E measurement

| Path | Final revalidation | Fresh scopes | Uncached S3–S6 walks |
| --- | ---: | ---: | --- |
| S7 publication | 1.299 s | 2 | 2 each |
| S8 publication | 1.081 s | 2 | 2 each |

#### Remaining Increment C.1 limitations

- The final walk is not atomic with the seal. A source can change after its
  hash is taken and before the `run_meta.json` write finishes.
- The seal is an in-place write, not an atomic replace.
- Final revalidation runs inside the non-cancellable publication section.
- If cleanup and the failed-status write both fail, leftover files or a
  non-failed record may remain. The runner still raises.
- S8 relies on live S6 validation for S6 parent identities.
- Known Qt native teardown aborts remain disclosed and are not classified as
  passed.

### Increment C.2a — S9 export and legacy CSV authorization

C.2a authorizes existing S9 CSV, media, and legacy framewise export paths.
Execution and completion use Increment B authoritative scopes and the C.1
publication order. Valid Session E exports matched the pre-C.2a scientific
hashes.

**Stale-source export policy.** Every new or retried S9 CSV, media, and legacy
framewise export requires current authoritative eligibility, including direct
publication and headless entry points. `allow_stale_source=True` cannot
authorize export creation. Historical discovery and inspection keep their
stale-source support. Archival export from stale packages remains deferred.

**Prepared-video concurrency.** Media export decodes the live prepared video.
Identity is checked at execution and again before completion, so a replacement
that is restored in between is not detected, and the fingerprint-only path
cannot detect a replacement that preserves size and mtime.

Architecture, audit, and verification:
[`product_quality_sprint_5_increment_c2a_architecture.md`](product_quality_sprint_5_increment_c2a_architecture.md).

**Increment C.2a status: accepted and integrated** against baseline
`9e44c2ff2f454953091710b19f3f579195fe3ce9`. C.2b is the next planned
increment. C.2b and C.2c are not started.

Increment C.5, the scientific output-integrity audit, is planned and was not
started.

---

## Recovered original scope (post-C3 audit)

**Source of truth:** Post-C3 System Architecture, Usability and Performance Audit
recommendation (accepted before Product Quality Sprint 1).

### Sprint 5 — Discovery cost & UI consistency (P2)

| Element | Original intent |
| --- | --- |
| Deliverables | Memoized eligibility summaries; inline errors; shared status strip; S9 discovery scaling |
| Evidence | S9 ~2.4 s cold discovery; modal density |
| Priority | P2 (after Continuity) |
| Explicitly later (P3) | U6, live overlays, D0-C |

---

## Gap status at original roadmap lock (informational)

| Requirement | Status at baseline | Notes |
| --- | --- | --- |
| Memoized eligibility summaries | Partially pre-satisfied | Some `memoized_validation` already exists in S6–S9 runners; not the full product-quality package |
| Inline errors | Outstanding | Not delivered as a consistency sprint |
| Shared status strip | Outstanding | Not delivered as a consistency sprint |
| S9 discovery scaling | Outstanding | ZoneInfo timestamp sort compatibility is **not** Sprint 5 scaling |
| Async discovery theme | Partially satisfied by PQ Sprint 1 | S2/S4/S5/S6 async discovery/open does not close Sprint 5 |

---

## Acceptance direction

Acceptance must demonstrate measured discovery and UI-consistency improvements
without weakening eligibility, lineage, or explicit source-selection contracts.
Increment A acceptance is GUI isolation with Session E before/after
measurement, eligibility equivalence, stale-result rejection, and recorded
test process exit codes. Increment B acceptance is S9 listing versus selected
authoritative validation, fresh operation scopes, immutable consumed snapshots,
independent publication revalidation, Session E consistency/performance
evidence, and recorded test process exit codes.

---

## Dependencies

| Dependency | Role |
| --- | --- |
| Product Quality Sprint 4 | Predecessor (Continuity), complete and accepted |
| Product Quality Sprint 1 | Related async discovery work; does not close Sprint 5 |
| Existing eligibility / discovery contracts | Must remain authoritative |

---

## Explicit non-goals

- Beginning Increments C.2b, C.2c, C.3–C.5, or D–F.
- Expanding process-local cache use beyond the Increment B operation-scoped
  reuse already accepted.
- Persistent or TTL scientific eligibility caches.
- Representing unvalidated S9 candidates as confirmed eligible.
- S10 Refresh closing an active draft or releasing WriterLock.
- Responsive layout work (Increment E), including S10 Bulk minimum-height.
- NAS session copying.
- Broad Qt teardown or WriterLock redesign.
- Automatic scientific processing.
- Marking Sprint 5 complete.
- Marking the S10 Bulk Review MVP complete.
- Creating a release tag from this document.
