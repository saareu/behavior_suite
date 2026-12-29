# Task: import legacy mouseSocial sessions into behavior_suite

Read `../ai_coding_guide.md` first. Session list: `legacy_sessions.csv` (same folder).
Lab paths are placeholders here; the real ones are in the git-ignored `import_paths.local.yaml`
(template: `import_paths.example.yaml`).
Status: draft written 2026-12-23 against commit e1c7955 plus uncommitted working-tree changes.

## Goal
For each legacy session, create a session folder with the same layout as the existing ones under
`<SESSIONS_ROOT>\<session>\` (preprocess ... results_exports),
reusing legacy video, pose, tracking and blob features. Copy the final legacy_framewise CSV to `csv's\`.

## Owner decisions (Saar, 2026-12-23)
- Reuse legacy pose, tracking and blobs; do not rerun SLEAP where pose exists.
- Legacy tracking in `<LEGACY_REPO>\data\tracking` is valid and approved. Import it as
  accepted S3; record `imported_legacy`, approver and date in run_meta. Do not rerun the corrector.
- Output goes next to the existing sessions. Never overwrite an existing session folder.
- 9172 and 9522 already exist there: skip them.
- Use NIDAQ `frame_times_up` for timing, from `<NIDAQ_MAT>`.

## Sources (read-only)
- `<LEGACY_REPO>\data\{prepare,pose,tracking,blob_features}\<session>\v5\`
- Git LFS: some `*.npz` are pointer files; the objects are in `.git\lfs\objects`. Resolve them
  into the output, without modifying the source repo.
- `4050_up`: sync, meta and background are missing on disk but exist in git history (a650819, LFS).
- Raw video and NIDAQ file per session: `raw_video`, `nidaq_mat` in
  `import_paths.local.yaml`.

## Hard gates (stop and report the session; never guess)
1. Re-check each raw video's size_bytes against the CSV before using it.
   Matching done 2026-12-23: size and `len(frame_times_up) == raw_frames` agree for all 14; mtime
   also agrees for all except `9722_up` (source is the video in the session root, a different
   file from the one in its camera folder; confirm decoded frame count is 76120).
2. `len(frame_times_up) == raw_frames` (verified; keep as an assertion).
3. Legacy sync length, pose frame domain, tracking frame domain and prepared video frame count agree
   (the video container has one extra frame compared with the sync; check how S1 counts it).
4. `4050_up` (root Resident Intruder, holds the manual labels) and `4050_final_up` (Rep 3) are
   separate recordings of the same mouse. Keep them as separate sessions.
5. `9852_up` has no pose/tracking/blobs: run it through the normal app pipeline from raw, trim
   start 36080. It gets no automatic S3 acceptance; Saar reviews and accepts its tracking.

## Method
Write `scripts/import_legacy_sessions.py` with `--dry-run`, `--only`, `--output-root`.
Build artifacts with the app's own writers and schemas, then confirm each stage is accepted by the
app's eligibility/discovery functions. Do not weaken any validator.

- S1: `preprocess/` with prepared_video.mp4, cropped_background.png, prepared_sync.npz
  (`prepared_sync_v1`), prepare_meta.json (`prepare_meta_v1`), settings, log. Keep legacy geometry.
- S2: `pose_inference/v5__<ts>/` with pose.parquet (new column set; legacy has only
  frame, track, node, x, y, score, instance_score), pose.slp, pose_meta.json, job_manifest.yaml.
  Mark the run as imported. No overlay is required unless a validator needs it.
- S3: `tracking_correction/<run>/` from legacy tracks.parquet (add the timing columns),
  accepted, with tracked_pose_sha256.
- S4: run the app's finalization.
- S5: legacy blobs are on a 120 Hz grid built from video PTS. NIDAQ timing gives a slightly
  different sample count, so map the per-frame base features onto the new grid by orig_frame_idx,
  recompute the rolling mean/delta/std columns with the app's S5 functions, and add
  schema_version, sample_idx, time_sec. S6 requires S4 and S5 time_sec to match exactly and
  run_meta to record prepared_sync_sha256.
- S6 -> S9 and the legacy CSV export: use the existing runners (see `scripts/_hala_ri_*`).
  Use the same S7 model registry and settings as the latest runs of the existing sessions.

## Acceptance test (before any batch)
Legacy `9172_up` is the same raw video as the existing app session `9172` (73420 frames).
Import it to a temporary output root and compare with the app session, aligned on RAW frame index
(legacy trim 34038, app trim 33900).
Baseline already measured, legacy vs app blobs, Pearson r: cc_count 0.98, min_inter_contour_dist
0.995, eccentricity 0.98, circularity 0.98, solidity 0.99, num_dt_peaks 0.86, endpoint distance 0.97.
Absolute values differ (prepared-frame scaling differs: legacy 1.009, app 1.105).
Report agreement of pose, tracking, S7 predictions and S8 bouts, and wait for Saar's approval
before running the batch.

## Out of scope
Retraining, changing S7/S8 settings, editing source data, committing without being asked.
