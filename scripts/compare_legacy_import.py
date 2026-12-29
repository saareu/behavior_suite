"""Compare an imported legacy session with an app session of the same raw video.

Everything is aligned on the raw video frame index, never on prepared frames or
dense samples, because the two sessions may use different trims. Pose is
compared in raw pixels, because they also use different crops. Read-only apart
from the JSON report.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

BLOB_FEATURES = (
    "cc_count",
    "min_inter_contour_dist",
    "ellipse_eccentricity",
    "circularity",
    "solidity",
    "num_dt_peaks",
    "furthest_endpoint_distance_px",
)
DYADIC_BEHAVIORS = ("contact", "nose_to_nose", "mutually_disengaged", "side_by_side")
FOCAL_BEHAVIORS = ("nose_to_body", "nose_to_tail", "approach", "retract")
STAGES = (
    "pose_inference",
    "tracking_correction",
    "pose_finalization",
    "blob_features",
    "combined_features",
    "behavioral_inference",
    "behavioral_arbitration",
)
BOUT_IOU = 0.5


class ComparisonError(RuntimeError):
    """The two sessions cannot be compared."""


class Session:
    """Latest run of each stage plus the prepared-to-raw mapping."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.runs = {stage: _latest_run(root / stage) for stage in STAGES}
        meta = json.loads((root / "preprocess" / "prepare_meta.json").read_text(encoding="utf-8"))
        self.to_raw = np.asarray(_find_key(meta, "H_prepared_to_raw_3x3"), dtype=float)
        with np.load(root / "preprocess" / "prepared_sync.npz", allow_pickle=False) as sync:
            self.raw_frame = np.asarray(sync["raw_decode_frame_idx"], dtype=np.int64)
        grid = self.table("blob_features", "blob_features.parquet")
        self.sample_raw = pd.Series(
            self.raw_frame[grid["orig_frame_idx"].to_numpy()],
            index=grid["sample_idx"].to_numpy(),
        )

    def table(self, stage: str, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.runs[stage] / name)

    def one_row_per_raw_frame(self, table: pd.DataFrame, sample_column: str) -> pd.DataFrame:
        """Index a dense table by raw frame, keeping the first sample of each."""

        raw = self.sample_raw.loc[table[sample_column].to_numpy()].to_numpy()
        out = table.set_axis(pd.Index(raw, name="raw"), axis=0)
        return out[~out.index.duplicated()]


def _latest_run(stage_dir: Path) -> Path:
    runs = [path for path in stage_dir.iterdir() if path.is_dir() and "__" in path.name]
    if not runs:
        raise ComparisonError(f"No runs in {stage_dir}")
    return max(runs, key=lambda path: path.name.rsplit("__", 1)[1])


def _find_key(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    """Pearson r over jointly finite values; None when undefined."""

    ok = np.isfinite(left) & np.isfinite(right)
    if ok.sum() < 3 or np.std(left[ok]) == 0 or np.std(right[ok]) == 0:
        return None
    return round(float(np.corrcoef(left[ok], right[ok])[0, 1]), 4)


def binary_agreement(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Frame agreement, Cohen kappa and F1 with the reference as truth."""

    left, right = np.asarray(reference) == 1, np.asarray(candidate) == 1
    observed = float((left == right).mean())
    chance = float(left.mean() * right.mean() + (~left).mean() * (~right).mean())
    positives = int(left.sum() + right.sum())
    return {
        "reference_fraction": round(float(left.mean()), 4),
        "candidate_fraction": round(float(right.mean()), 4),
        "agreement": round(observed, 4),
        "kappa": round((observed - chance) / (1 - chance), 4) if chance < 1 else None,
        "f1": round(2 * int((left & right).sum()) / positives, 4) if positives else None,
    }


def match_intervals(reference: np.ndarray, candidate: np.ndarray, min_iou: float) -> int:
    """Count one-to-one matches of inclusive ``(start, end)`` intervals."""

    pairs = []
    for i, (start, end) in enumerate(reference):
        for j, (other_start, other_end) in enumerate(candidate):
            overlap = min(end, other_end) - max(start, other_start) + 1
            if overlap > 0:
                union = (end - start + 1) + (other_end - other_start + 1) - overlap
                if overlap / union >= min_iou:
                    pairs.append((overlap / union, i, j))
    used_reference: set[int] = set()
    used_candidate: set[int] = set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_reference and j not in used_candidate:
            used_reference.add(i)
            used_candidate.add(j)
    return len(used_reference)


def _summary(values: np.ndarray) -> dict[str, float]:
    values = values[np.isfinite(values)]
    return {
        "n": len(values),
        "median": round(float(np.median(values)), 2),
        "p95": round(float(np.percentile(values, 95)), 2),
    }


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------


def _raw_points(
    session: Session, table: pd.DataFrame, frame_column: str, slot: pd.Series, nodes: list[str]
) -> np.ndarray:
    """Return ``(raw_frame, slot, node, xy)`` positions in raw pixels, NaN if absent."""

    out = np.full((int(session.raw_frame.max()) + 1, 2, len(nodes), 2), np.nan)
    points = np.column_stack([table["x"], table["y"], np.ones(len(table))]) @ session.to_raw.T
    raw = session.raw_frame[table[frame_column].to_numpy(dtype=np.int64)]
    node = table["node"].map({name: i for i, name in enumerate(nodes)}).to_numpy(dtype=int)
    slots = slot.to_numpy(dtype=int)
    keep = slots < 2
    out[raw[keep], slots[keep], node[keep]] = (points[:, :2] / points[:, 2:3])[keep]
    return out


def _slot_distance(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean node distance per frame for the direct and the swapped pairing."""

    with warnings.catch_warnings():
        # Frames without a common point are all-NaN on purpose.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        direct = np.nanmean(np.linalg.norm(left - right, axis=-1), axis=(1, 2))
        swapped = np.nanmean(np.linalg.norm(left - right[:, ::-1], axis=-1), axis=(1, 2))
    return direct, swapped


def _node_errors(
    left: np.ndarray, right: np.ndarray, swap: np.ndarray, nodes: list[str]
) -> dict[str, Any]:
    paired = np.where(swap[:, None, None, None], right[:, ::-1], right)
    error = np.linalg.norm(left - paired, axis=-1)
    here, there = np.isfinite(left[..., 0]), np.isfinite(paired[..., 0])
    return {
        "all_nodes_px": _summary(error.ravel()),
        "per_node_px": {name: _summary(error[:, :, i].ravel()) for i, name in enumerate(nodes)},
        "points_reference": int(here.sum()),
        "points_candidate": int(there.sum()),
        "points_in_both": int((here & there).sum()),
    }


def compare_pose(reference: Session, candidate: Session, frames: np.ndarray) -> dict[str, Any]:
    """Compare S2 instances, paired per frame by distance (tracks are arbitrary)."""

    tables = [item.table("pose_inference", "pose.parquet") for item in (reference, candidate)]
    nodes = sorted(set(tables[0]["node"]) | set(tables[1]["node"]))
    points, counts = [], []
    for item, table in zip((reference, candidate), tables, strict=True):
        slot = table.groupby("frame_idx")["instance_index"].rank(method="dense").astype(int) - 1
        points.append(_raw_points(item, table, "frame_idx", slot, nodes)[frames])
        per_frame = table.groupby("frame_idx")["instance_index"].nunique()
        raw_counts = pd.Series(per_frame.to_numpy(), index=item.raw_frame[per_frame.index])
        counts.append(raw_counts.reindex(frames, fill_value=0).to_numpy())
    direct, swapped = _slot_distance(*points)
    return {
        "frames_with_two_instances": [int((count == 2).sum()) for count in counts],
        "same_instance_count_fraction": round(float((counts[0] == counts[1]).mean()), 4),
        **_node_errors(points[0], points[1], swapped < direct, nodes),
    }


def compare_tracking(reference: Session, candidate: Session, frames: np.ndarray) -> dict[str, Any]:
    """Compare accepted S3 identities: track 0 is the implanted mouse in both."""

    tables = [
        item.table("tracking_correction", "tracked_pose.parquet") for item in (reference, candidate)
    ]
    nodes = sorted(set(tables[0]["node"]) | set(tables[1]["node"]))
    points = [
        _raw_points(item, table, "frame", table["track"], nodes)[frames]
        for item, table in zip((reference, candidate), tables, strict=True)
    ]
    direct, swapped = _slot_distance(*points)
    comparable = np.isfinite(direct) & np.isfinite(swapped)
    swap = comparable & (swapped < direct)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], swap.astype(int), [0]])))
    segments = sorted(
        ((int(frames[a]), int(frames[b - 1]), int(b - a)) for a, b in edges.reshape(-1, 2)),
        key=lambda item: -item[2],
    )
    return {
        "comparable_frames": int(comparable.sum()),
        "same_identity_fraction": round(float(1 - swap.sum() / comparable.sum()), 4),
        "opposite_identity_segments": len(segments),
        "longest_opposite_segments_raw_start_end_length": segments[:8],
        **_node_errors(points[0], points[1], swap, nodes),
    }


def compare_blobs(reference: Session, candidate: Session, frames: np.ndarray) -> dict[str, Any]:
    """Pearson r of base blob features at raw-frame lags -1, 0 and +1."""

    left, right = (
        item.one_row_per_raw_frame(
            item.table("blob_features", "blob_features.parquet"), "sample_idx"
        )
        for item in (reference, candidate)
    )
    result: dict[str, Any] = {}
    for name in BLOB_FEATURES:
        base = left[name].reindex(frames).to_numpy(dtype=float)
        result[name] = {
            f"r_lag_{lag:+d}": pearson(base, right[name].reindex(frames + lag).to_numpy(float))
            for lag in (-1, 0, 1)
        }
        other = right[name].reindex(frames).to_numpy(dtype=float)
        result[name]["median_reference"] = round(float(np.nanmedian(base)), 4)
        result[name]["median_candidate"] = round(float(np.nanmedian(other)), 4)
        result[name]["finite_reference_candidate_both"] = [
            int(np.isfinite(base).sum()),
            int(np.isfinite(other).sum()),
            int((np.isfinite(base) & np.isfinite(other)).sum()),
        ]
    return result


def compare_predictions(
    reference: Session, candidate: Session, frames: np.ndarray
) -> dict[str, Any]:
    """Compare S7 probabilities and thresholded predictions per raw frame."""

    result: dict[str, Any] = {}
    jobs = [("dyadic_predictions_wide.parquet", DYADIC_BEHAVIORS, None)]
    jobs += [("focal_predictions_wide.parquet", FOCAL_BEHAVIORS, focal) for focal in (0, 1)]
    for name, behaviors, focal in jobs:
        tables = []
        for item in (reference, candidate):
            table = item.table("behavioral_inference", name)
            if focal is not None:
                table = table[table["focal_id"] == focal]
            tables.append(item.one_row_per_raw_frame(table, "dense_frame_idx").reindex(frames))
        for behavior in behaviors:
            label = behavior if focal is None else f"{behavior}[focal {focal}]"
            valid = tables[0][f"pred_{behavior}"].notna() & tables[1][f"pred_{behavior}"].notna()
            left, right = tables[0][valid], tables[1][valid]
            result[label] = {
                "prob_r": pearson(
                    left[f"prob_{behavior}"].to_numpy(float),
                    right[f"prob_{behavior}"].to_numpy(float),
                ),
                "thresholds": [float(t[f"threshold_{behavior}"].iloc[0]) for t in (left, right)],
                **binary_agreement(left[f"pred_{behavior}"], right[f"pred_{behavior}"]),
            }
    return result


def compare_bouts(reference: Session, candidate: Session, frames: np.ndarray) -> dict[str, Any]:
    """Compare S8 bouts in raw frames and S8 labels per raw frame."""

    first, last = int(frames[0]), int(frames[-1])
    tables = []
    for item in (reference, candidate):
        bouts = item.table("behavioral_arbitration", "behavior_bouts.parquet")
        bouts["start"] = item.sample_raw.loc[bouts["start_sample_idx"].to_numpy()].to_numpy()
        bouts["end"] = item.sample_raw.loc[bouts["end_sample_idx"].to_numpy()].to_numpy()
        bouts = bouts[(bouts["end"] >= first) & (bouts["start"] <= last)].copy()
        bouts["start"] = bouts["start"].clip(lower=first)
        bouts["end"] = bouts["end"].clip(upper=last)
        bouts["focal"] = bouts["focal_id"].fillna(-1).astype(int)
        tables.append(bouts)
    keys = sorted({key for t in tables for key in zip(t["behavior_name"], t["focal"], strict=True)})
    per_behavior = {}
    for behavior, focal in keys:
        spans = [
            t.loc[
                (t["behavior_name"] == behavior) & (t["focal"] == focal), ["start", "end"]
            ].to_numpy(dtype=np.int64)
            for t in tables
        ]
        per_behavior[f"{behavior}[{'pair' if focal < 0 else f'focal {focal}'}]"] = {
            "bouts": [len(span) for span in spans],
            "total_frames": [int((span[:, 1] - span[:, 0] + 1).sum()) for span in spans],
            f"matched_iou_{BOUT_IOU}": match_intervals(*spans, BOUT_IOU),
            "matched_any_overlap": match_intervals(*spans, 0.0),
        }
    labels: dict[str, Any] = {}
    for focal in (0, 1):
        states = []
        for item in (reference, candidate):
            table = item.table("behavioral_arbitration", "behavior_states.parquet")
            table = table[table["focal_id"] == focal]
            table = item.one_row_per_raw_frame(table, "dense_frame_idx").reindex(frames)
            states.append(table["behavior_label"].astype(str).to_numpy())
        names = np.unique(np.concatenate(states))
        observed = float((states[0] == states[1]).mean())
        chance = sum(float((states[0] == n).mean() * (states[1] == n).mean()) for n in names)
        labels[f"focal {focal}"] = {
            "agreement": round(observed, 4),
            "kappa": round((observed - chance) / (1 - chance), 4) if chance < 1 else None,
        }
    return {
        "total_bouts": [len(t) for t in tables],
        "exclusive_label_per_frame": labels,
        "per_behavior": per_behavior,
    }


def compare_settings(reference: Session, candidate: Session) -> dict[str, Any]:
    """List settings that differ in S4-S8 (paths and provenance excluded)."""

    result = {}
    for stage in STAGES[2:]:
        flat = []
        for item in (reference, candidate):
            path = item.runs[stage] / "settings_used.yaml"
            flat.append(_flatten(yaml.safe_load(path.read_text(encoding="utf-8"))))
        result[stage] = {
            key: [flat[0].get(key), flat[1].get(key)]
            for key in sorted(set(flat[0]) | set(flat[1]))
            if flat[0].get(key) != flat[1].get(key)
            and not any(
                isinstance(side.get(key), str) and ("/" in side[key] or "\\" in side[key])
                for side in flat
            )
        }
    return result


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            out.update(_flatten(value, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): node}


def compare(reference_root: Path, candidate_root: Path) -> dict[str, Any]:
    """Run every comparison on the raw frames both sessions contain."""

    reference, candidate = Session(reference_root), Session(candidate_root)
    frames = np.intersect1d(reference.raw_frame, candidate.raw_frame)
    if len(frames) == 0:
        raise ComparisonError("The sessions share no raw frames.")
    return {
        "order": "every pair is [reference, candidate]",
        "reference": str(reference_root),
        "candidate": str(candidate_root),
        "reference_runs": {stage: run.name for stage, run in reference.runs.items()},
        "candidate_runs": {stage: run.name for stage, run in candidate.runs.items()},
        "raw_frames_compared": [int(frames[0]), int(frames[-1]), len(frames)],
        "s2_pose": compare_pose(reference, candidate, frames),
        "s3_tracking": compare_tracking(reference, candidate, frames),
        "s5_blobs": compare_blobs(reference, candidate, frames),
        "s7_predictions": compare_predictions(reference, candidate, frames),
        "s8_bouts": compare_bouts(reference, candidate, frames),
        "settings_differences": compare_settings(reference, candidate),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line comparison."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="App session folder.")
    parser.add_argument("candidate", type=Path, help="Imported session folder.")
    parser.add_argument("--output", type=Path, required=True, help="JSON report to write.")
    args = parser.parse_args(argv)
    report = compare(args.reference, args.candidate)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
