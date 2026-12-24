"""Every label that a pod setup script installs must pass BlockFlow's own parser."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.remote_comfyui.manifest import parse_manifest

LABELS = sorted((Path(__file__).parents[1] / "pods").glob("*/blockflow/*.json"))


@pytest.mark.parametrize("path", LABELS, ids=lambda path: path.stem)
def test_label_is_valid(path: Path) -> None:
    assert parse_manifest(json.loads(path.read_text(encoding="utf-8"))).id == path.stem
