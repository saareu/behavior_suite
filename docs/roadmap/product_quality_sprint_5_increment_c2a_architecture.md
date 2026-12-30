# Product Quality Sprint 5 Increment C.2a — S9 Export and Legacy CSV Authorization

**Status:** Accepted and integrated.  
**Date:** 2026-12-30  
**Implementation baseline:** `adc2d63b3e50ee02dd766fb035c3de07f66cac75`  
**Integration baseline:** `9e44c2ff2f454953091710b19f3f579195fe3ce9`  
**Next planned increment:** C.2b (S10 scientific authorization), not started.  
**Sprint 5:** not complete. Increment C.1 is accepted and integrated.  
**Related:** [`product_quality_sprint_5_discovery_and_ui_consistency.md`](product_quality_sprint_5_discovery_and_ui_consistency.md),
[`active_development_priority.md`](active_development_priority.md).

This note records the accepted C.2a architecture. It does not authorize
C.2b, C.2c, C.3–C.5, Sprint 5 completion, or S10 Bulk Review MVP completion.

---

## Subdivision of original Increment C.2

Original C.2 covered S9 exports, S10, Overlay and PI authorization. C.2 is
subdivided as:

| Increment | Scope | Status |
| --- | --- | --- |
| C.2a | S9 exports and legacy CSV scientific authorization | **Accepted and integrated** |
| C.2b | S10 scientific authorization | **Next planned; not started** |
| C.2c | Overlay and PI authorization | Not started |

C.2a does not modify S10 open/approve/publish authorization, overlay media
generation, or PI report generation.

---

## Covered export paths

| Path | Entry points |
| --- | --- |
| `package_bouts_automated` CSV | GUI S9 page → controller → `run_csv_export`; headless `run_csv_export`; direct `publish_csv_export` |
| Media MP4 export and same-job retry | GUI S9 page → `run_media_export` / `retry_media_export`; direct `publish_media_export` / `retry_media_export_job` |
| `legacy_framewise_v1` / `v2` automated | GUI/headless `run_csv_export` → `run_legacy_framewise_csv_export`; direct `publish_csv_export` and `publish_legacy_framewise_csv` |
| `legacy_framewise_v1` / `v2` from published S10 | S10 controller calls `run_legacy_framewise_csv_export`; S10 authorization itself is unchanged |

Overlay-enabled media export remains on the existing overlay entry point and
is C.2c.

---

## Final stale-source export policy

1. Every new or retried ordinary scientific export requires current
   authoritative eligibility. This applies to GUI, headless, and direct
   publication entry points.
2. `allow_stale_source=True` cannot authorize export creation. The field
   remains on `CsvExportRequest`, `MediaExportRequest`, and
   `LegacyFramewiseExportRequest` for call compatibility. Validation is always
   strict. An eligible source still exports normally. An ineligible source is
   rejected with its eligibility reason and a statement that the override
   cannot authorize a new export.
3. Historical discovery and inspection keep their existing stale-source
   support. `summarize_export_project` and `reopen_export_job` open sources
   with `allow_stale_source=True` and never rewrite jobs.
   `validate_package_for_export` and the legacy source resolvers remain
   read-only inspection functions and still accept the flag.
4. Direct publication treats a supplied snapshot only as an identity pin. It
   revalidates strictly and consumes the inputs loaded in its own
   authoritative scope. A snapshot opened while stale is rejected.
5. Archival export from stale packages is not authorized and remains deferred.

### Audit of `allow_stale_source` before closure

| Entry point | Previous behavior | Final behavior |
| --- | --- | --- |
| `run_csv_export` (bout table) | Forwarded the caller's flag | Always strict |
| `run_media_export` | Forwarded the caller's flag | Always strict |
| `retry_media_export` / `retry_media_export_job` | Already strict; no flag | Strict, inside an authoritative scope |
| `run_csv_export` / `run_legacy_framewise_csv_export` (v1/v2) | Forwarded the caller's flag | Always strict |
| Published S10 legacy export | Forwarded the flag, but S10 revalidation already required an eligible parent | Always strict |
| `publish_csv_export` (legacy branch) | Hardcoded `True` | Always strict |
| `publish_csv_export` / `publish_media_export` | Trusted the supplied snapshot; completion checked digests only | Strict at entry and completion |
| `publish_legacy_framewise_csv` | Trusted the supplied snapshot | Strict at entry and completion |
| `summarize_export_project` / `reopen_export_job` | `True` for inspection | Unchanged |

No production GUI or batch caller requested the override. The S9 controller
passes `False`, the S10 controller and `scripts/export_existing_sessions_v2.py`
use the default, and `scripts/_hala_ri_export_legacy_csv.py` passes `False`.
The only callers that created exports with `True` were one E-session test and
two one-off validation scripts (`scripts/_s9e2_e_session_validate.py`,
`scripts/_legacy_framewise_e_session_smoke.py`). The test now selects a
currently eligible package. The scripts are unchanged and now run under strict
validation.

### Reviewed contracts

- [`media_csv_export_contract.md`](../subsystem_09/media_csv_export_contract.md)
  §12.1 item 5 and [`media_csv_export_backend.md`](../subsystem_09/media_csv_export_backend.md)
  §6 and §8 require a currently eligible package for new GUI and headless
  exports and defer archival export.
- [`media_csv_export_architecture.md`](../subsystem_09/media_csv_export_architecture.md)
  decision E5 blocks stale-source creation. An earlier audit note in that
  document mentioned an operator override, which E5 did not adopt.
- [`media_csv_export_gui.md`](../subsystem_09/media_csv_export_gui.md) and the
  laboratory checklist record the same block.
- The legacy framewise v1, v2, and S10 documents define no stale-source
  override. S10 decision U12 prohibits stale-parent publication.

No accepted production contract or supported archival workflow requires
stale-source export creation.

---

## Authoritative execution

`run_csv_export`, `run_media_export`, `retry_media_export`,
`run_legacy_framewise_csv_export`, and the direct publication and retry
functions establish `authoritative_validation_scope()`. Historical
process-local eligibility and digest-cache hits cannot authorize execution.
Nested validators reuse identical successful evidence only inside that scope.

Consumed JSON, parquet, pose, and prepared-sync inputs are parsed from the
immutable snapshots already used by Increment B. Prepared video is not copied
to temporary storage.

Legacy v2 still requires accepted S3 `tracked_pose`, prepared-video frames,
existing prepared→nearest-dense behavior mapping, missingness/endpoint
handling, and existing direction/identity conventions.

Published S10 legacy export keeps its existing contract: a completed review
run, a currently eligible parent S9 package, matching parent manifest, sync,
and bouts pins, matching parent run identity, and matching reviewed artifact
digests. An explicit `package_dir` must equal the parent. Completion also
compares the package and review identities and the behavior-states path.

Media retry compares the recorded bouts, sync, and manifest digests. Direct
resume also requires a retryable job recorded for the same package.

---

## Completion boundary

1. Fresh execution validation.
2. Export computation from execution snapshots.
3. Artifact staging while the job remains `running`.
4. Independent `authoritative_validation_scope(fresh=True)` revalidation.
5. Durable completion metadata.
6. Success notification.

Failed revalidation cannot seal a newly successful export. CSV failures unlink
staged science files and record `failed`. Media revalidation failure, or a
batch aborted before revalidation, records `failed` or `incomplete`, never
`completed`. Historical exports are not removed. Existing overwrite refusal,
media same-job retry, and operator `accept_partial` for encoder failures are
preserved.

The S9 page restores its controls after a failed export and shows the reason,
both when execution raises and when a job is recorded as failed or incomplete.

CSV and legacy framewise jobs have no cooperative cancellation API. Overlay
media cancellation is unchanged and remains C.2c.

---

## Prepared-video concurrency limitations

Prepared-video identity remains the existing path plus recorded SHA256, or
size/mtime fingerprint when no content hash was recorded. Probe and ffmpeg
decode still open the live prepared video. Frames decoded during encode are
not bound to a private video snapshot. Completion revalidation rechecks live
video identity after encode. Copying entire prepared videos was not justified:
Session E prepared video is 417,320,437 bytes, and the frozen media contract
already forbids copying the session prepared video into the export job.

- A concurrent writer can replace or modify the video during encode.
- Decode can observe a mid-encode replacement that is restored before the
  completion seal. That export can still complete.
- On the fingerprint-only path, a replacement that preserves size and mtime is
  indistinguishable.
- If a package recorded neither a content hash nor a fingerprint, only the
  size/mtime observed at execution and at completion are compared.
- Same-job retry keeps clips already encoded. If the first attempt failed
  revalidation because of a transient video change that was later undone,
  retry can reuse clips encoded during that change.

Operators should not modify prepared video while an export is running.

---

## Baseline and scope review

Commits between `adc2d63` and `9e44c2f` change no production code under
`src/`. They add legacy-import and tracking-repair scripts that use the
existing runners and the default strict export path, adjust one batch report,
and replace hardcoded lab paths in tests and evidence. The C.2a fixture copy
uses the replacement path rewriter. These commits do not invalidate C.2a
assumptions and were left unchanged.

The `pose_finalization/dense_pose.py` change only routes
`load_tracked_pose_table` through `scoped_read_parquet`. Outside a validation
scope it performs the same `pd.read_parquet` call with the same errors. Inside
a scope it reads the same full table from scoped evidence. S4 execution opens
no such scope, and no S4 calculation changed.

---

## Verification (2026-12-30)

C.2a tests use a disposable copy of Session E, including a controlled S10
review published inside that copy.

| Area | Result |
| --- | --- |
| Override | `allow_stale_source=True` and inspection snapshots cannot create exports from invalid lineage. |
| Inspection | Discovery and reopen still expose completed jobs and report staleness. |
| Retry | Media retry uses current authoritative eligibility. |
| Published S10 | Parent and reviewed-source identity checks hold at execution and completion. |
| GUI | Controls recover and the stale-source reason is shown. |
| Classification | Failed and incomplete jobs are never classified as successful. |
| Science | Bout, v1, v2, and alignment hashes match the pre-C.2a baseline. |

- `tests/results_packaging/test_increment_c2a_s9_export_authoritative.py`:
  **29 passed**, exit **0**.
- `tests/ui/test_increment_c2a_export_gui.py`: **4 passed**, exit **0**.
- Other `tests/results_packaging` suites (excluding `test_e_session_*`),
  `tests/pose_finalization`, `tests/legacy_import`,
  `tests/test_session_paths.py`, and
  `tests/overlay/test_export_s9_overlay_media.py`: **269 passed**, exit **0**.
- `tests/ui/test_results_export_gui.py` and
  `tests/ui/test_overlay_s9_media_export_gui.py`: **12 passed**, exit **0**.
- `tests/ui/test_results_packaging_gui.py`: **12** assertions passed, then the
  process aborted with **`-1073740791`**. The same abort occurs on the
  baseline. That run is **not** classified as passed.
- Ruff on the changed paths except `dense_pose.py`: exit **0**.
  `dense_pose.py` keeps one pre-existing import-order finding.
- Mypy on the changed `results_packaging` modules: exit **0**. The remaining
  findings in `dense_pose.py` and the S9 GUI modules are on unchanged lines.

---

## Remaining limitations

- Discovery summaries may stay stale until Refresh; execution fails closed.
- The final live walk is not atomic with the completion seal.
- S10, Overlay, and PI authorization remain outstanding as C.2b/C.2c.
- `OverlayMediaExportRequest.allow_stale_source` is left for C.2c. Its only
  GUI caller passes `False`. Overlay completion shares
  `assert_source_unchanged`, so it now revalidates in a fresh scope.
- Cross-session omitted `session_root` remains C.4.
- Known Qt native teardown aborts remain disclosed separately.
