"""Exercise both series and individual look instructions without starting ComfyUI."""

import json
import re
from pathlib import Path

import pytest

LABEL = Path(__file__).parents[1] / "pods/persona/blockflow/persona-krea.json"
API = json.loads(LABEL.read_text(encoding="utf-8"))["api"]


def apply_notes(node, text):
    spec = API[node]
    if spec["class_type"] != "RegexReplace":
        return text
    data = spec["inputs"]
    return re.sub(
        data["regex_pattern"],
        data["replace"],
        apply_notes(data["string"][0], text),
        flags=re.I if data["case_insensitive"] else 0,
    )


@pytest.mark.parametrize("generator", ["43", "44"])
@pytest.mark.parametrize(
    "idea",
    [
        "Bikini mit Pumps",
        "Bikini mit Pumps\nBikini am Pool",
        "nude lipstick and a black dress",
        "offene Tür im Café",
        "dunkelblaues Kleid im Sonnenlicht",
        "evening bar with blue neon lights",
    ],
)
def test_preserve_look(generator, idea):
    inputs = API[generator]["inputs"]
    result = apply_notes(inputs["prompt"][0], idea)
    assert result.startswith(idea)
    for conflict in ("barefoot", "She is nude", "garment is open", "one small warm lamp"):
        assert conflict not in result
    rule = API[inputs["system_prompt"][0]]["inputs"]["value"]
    assert "Then add only what is missing" not in rule
    assert "no shoes" not in rule


def test_persona_workflow_links():
    from backend.remote_comfyui.manifest import parse_manifest

    parse_manifest(json.loads(LABEL.read_text(encoding="utf-8")))
    for node in API.values():
        for link in node["inputs"].values():
            if isinstance(link, list):
                assert link[0] in API
    assert "below her shoes" not in API["46"]["inputs"]["on_false"]
