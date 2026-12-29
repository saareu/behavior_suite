"""Increment C.1: S7 model bytes consumed from authoritative snapshots."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import joblib
import numpy as np
import pytest

from behavioral_inference.loader import load_model_bundle
from behavioral_inference.registry import discover_model_registry
from combined_features.config import ModelRegistrySettings
from project.validation_policy import authoritative_validation_scope

MODELS = Path(__file__).resolve().parents[2] / "models"


@pytest.mark.skipif(not MODELS.is_dir(), reason="lab model registry absent")
def test_authoritative_model_load_uses_snapshot_bytes(tmp_path: Path) -> None:
    registry = tmp_path / "models"
    shutil.copytree(MODELS / "dyadic", registry / "dyadic")
    shutil.copytree(MODELS / "focal", registry / "focal")
    snapshot = discover_model_registry(
        ModelRegistrySettings(
            root=registry,
            dyadic_subdir="dyadic/v1",
            focal_subdir="focal/v1",
        )
    )
    bundle = snapshot.by_name()["nose_to_nose"]
    assert bundle.model_path is not None
    live = bundle.model_path.read_bytes()

    with authoritative_validation_scope() as scope:
        loaded = load_model_bundle(bundle)
        consumed = scope.snapshot_for(bundle.model_path.resolve())
        assert consumed is not None
        assert consumed.digest == bundle.model_sha256
        assert consumed.read_bytes() == live
        bundle.model_path.write_bytes(live[:-1] + bytes([live[-1] ^ 0x01]))
        again = load_model_bundle(bundle)
        matrix = np.zeros((1, bundle.n_features))
        assert float(loaded.positive_proba(matrix)[0]) == float(
            again.positive_proba(matrix)[0]
        )
        joblib.load(io.BytesIO(consumed.read_bytes()))
