"""Network-path rewriting used by tests that copy the lab session (dummy address only)."""

from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath

import pytest

from tests._session_paths import network_path_rewriter

SOURCE = Path("repo") / "test_cases" / "E_full_session_integration"
SESSION = PureWindowsPath(r"C:\tmp\session")
# 192.0.2.0/24 is reserved for documentation (RFC 5737).
RECORDED = r"\\192.0.2.10\Example-Share\Group\user\test_cases\E_full_session_integration"
OTHER = r"\\192.0.2.10\Example-Share\models\bottom up"


@pytest.fixture
def rewrite():
    return network_path_rewriter(SESSION, SOURCE)  # type: ignore[arg-type]


def test_plain_and_json_escaped_paths_are_rewritten(rewrite) -> None:
    recorded = RECORDED + r"\preprocess\prepare_meta.json"
    expected = str(SESSION) + r"\preprocess\prepare_meta.json"
    assert rewrite(f"path={recorded}\n") == f"path={expected}\n"
    assert json.loads(rewrite(json.dumps({"path": recorded}))) == {"path": expected}


def test_other_network_paths_are_kept(rewrite) -> None:
    assert rewrite(OTHER) == OTHER
    assert rewrite(json.dumps(OTHER)) == json.dumps(OTHER)
    line = f"predict --model {OTHER} --output {RECORDED}\\out"
    assert rewrite(line) == f"predict --model {OTHER} --output {SESSION}\\out"
    assert json.loads(rewrite(json.dumps(line))) == rewrite(line)
