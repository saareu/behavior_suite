"""Export legacy_framewise_v2 CSVs of existing app sessions from focal v1 runs.

Uses the latest eligible S9 package, which must descend from an S7 run with the
focal model ``focal/v1``. ``--rerun-s7`` first publishes new S7, S8 and S9 runs with
v1; older runs are kept. Every CSV must hold one row per raw frame from the trim
start to the trim end. ``--export-root`` writes everything outside the sessions.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from _hala_ri_resume_to_legacy_csv import _s7_config
from import_legacy_sessions import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    LegacyImportError,
    _require,
    check_framewise_csv,
    load_import_config,
)

from behavioral_arbitration.runner import (
    BehavioralArbitrationRequest,
    run_behavioral_arbitration_publication,
)
from behavioral_inference.run_discovery import find_latest_eligible_s6_for_s7
from behavioral_inference.runner import (
    BehavioralInferenceRequest,
    run_behavioral_inference_publication,
)
from preprocess.sync_writer import load_prepared_sync_npz
from results_packaging.legacy_framewise_csv import (
    LegacyFramewiseExportRequest,
    run_legacy_framewise_csv_export,
)
from results_packaging.run_discovery import find_latest_eligible_s9_run
from results_packaging.runner import run_publication_from_session

FOCAL_MODEL = "focal/v1"
RUN_PURPOSE = "focal_v1_rerun"


def rerun_from_s7(
    session_root: Path,
    registry_root: Path,
    s6_run_dir: Path | None = None,
    run_purpose: str = RUN_PURPOSE,
) -> Path:
    """Publish new S7-S9 runs with focal v1 and return the S9 package."""

    if s6_run_dir is None:
        s6 = find_latest_eligible_s6_for_s7(session_root)
        if s6 is None:
            raise LegacyImportError("No eligible S6 run.")
        s6_run_dir = Path(s6.run_dir)
    s7 = run_behavioral_inference_publication(
        BehavioralInferenceRequest(
            session_root=session_root,
            s6_run_dir=s6_run_dir,
            config=_s7_config(registry_root),
            run_purpose=run_purpose,
        )
    )
    _require(s7.success, f"S7 failed: {s7.error_message}")
    s8 = run_behavioral_arbitration_publication(
        BehavioralArbitrationRequest(
            session_root=session_root, s7_run_dir=s7.run_dir, run_purpose=run_purpose
        )
    )
    _require(s8.success, f"S8 failed: {s8.error_message}")
    s9 = run_publication_from_session(session_root, s8_run_dir=s8.run_dir)
    _require(s9.success, f"S9 failed: {s9.error_message}")
    return Path(s9.run_dir)


def package_focal_model(package_dir: Path, session_root: Path) -> tuple[str, str]:
    """Return the S7 run id and focal model behind an S9 package."""

    meta = json.loads((package_dir / "run_meta.json").read_text(encoding="utf-8"))
    run_id = str(meta["source_s7"]["run_id"])
    settings = session_root / "behavioral_inference" / run_id / "settings_used.yaml"
    payload = yaml.safe_load(settings.read_text(encoding="utf-8"))
    return run_id, str(payload["model_registry"]["focal_subdir"])


def export_session(
    session_root: Path, csv_path: Path, export_root: Path | None, package_dir: Path | None
) -> dict[str, Any]:
    """Export one session, check its frames, and copy the CSV to ``csv_path``."""

    _require(not csv_path.exists(), f"Final CSV already exists: {csv_path}")
    if package_dir is None:
        latest = find_latest_eligible_s9_run(session_root)
        if latest is None:
            raise LegacyImportError("No eligible S9 package.")
        package_dir = Path(latest.run_dir)
    s7_run_id, focal = package_focal_model(package_dir, session_root)
    _require(focal == FOCAL_MODEL, f"Package {package_dir.name} uses {focal}, not {FOCAL_MODEL}.")
    result = run_legacy_framewise_csv_export(
        LegacyFramewiseExportRequest(
            session_root=session_root,
            package_dir=package_dir,
            output_root=None if export_root is None else export_root / session_root.name,
        )
    )
    _require(bool(result.success and result.csv_path), f"Export failed: {result.error_message}")
    exported = Path(str(result.csv_path))
    raw = load_prepared_sync_npz(
        session_root / "preprocess" / "prepared_sync.npz"
    ).raw_decode_frame_idx
    meta = json.loads(
        (session_root / "preprocess" / "prepare_meta.json").read_text(encoding="utf-8")
    )
    end = meta["trim"]["end_frame_exclusive"]
    end = meta["raw_video"]["frame_count_opencv_readable"] if end is None else end
    start = int(meta["trim"]["start_frame"])
    _require(int(raw[0]) == start and int(raw[-1]) == int(end) - 1, "S1 sync differs from trim.")
    check = check_framewise_csv(exported, start, int(end))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exported, csv_path)
    return {
        "session": session_root.name,
        "s7_run_id": s7_run_id,
        "focal_model": focal,
        "s9_run_id": package_dir.name,
        "csv": str(csv_path),
        **check,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 1 when any session stopped."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", help="Session folder names.")
    parser.add_argument("--sessions-root", type=Path, help="Parent folder of the sessions.")
    parser.add_argument("--rerun-s7", action="store_true", help="Publish new v1 S7-S9 runs first.")
    parser.add_argument("--export-root", type=Path, help="Write exports and CSVs here instead.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--registry-root", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args(argv)
    config = load_import_config(args.config)
    sessions_root = (args.sessions_root or config.default_output_root).resolve()
    csv_dir = (args.export_root or sessions_root).resolve() / config.csv_dirname
    failures = 0
    for name in args.sessions:
        root = sessions_root / name
        try:
            _require((root / "preprocess").is_dir(), f"Not a session folder: {root}")
            csv_path = csv_dir / f"{name}.csv"
            _require(not csv_path.exists(), f"Final CSV already exists: {csv_path}")
            package = rerun_from_s7(root, args.registry_root.resolve()) if args.rerun_s7 else None
            export_root = None if args.export_root is None else args.export_root.resolve()
            report = export_session(root, csv_path, export_root, package)
            print(f"DONE {json.dumps(report)}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one session must not hide the others
            failures += 1
            print(f"STOPPED {name}: {type(exc).__name__}: {exc}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
