import ast
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_colab_pins_match_lock_and_runtime_checks():
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    for filename in ("train_colab.ipynb", "infer_colab.ipynb"):
        nb = json.loads((ROOT / "notebooks" / filename).read_text(encoding="utf-8"))
        cell = "".join(nb["cells"][1]["source"])
        install, check = cell.split("\n", 1)
        specs = install.removeprefix("%pip install -q ").split()
        loop = next(n for n in ast.parse(check).body if isinstance(n, ast.For))
        assert ast.literal_eval(loop.iter) == specs
        assert all(not c.get("outputs") for c in nb["cells"])
        pins = dict(spec.split("==") for spec in specs)
        assert {"unsloth", "transformers", "trl", "datasets", "fsspec", "peft"} <= pins.keys()
        for name, version in pins.items():
            assert {p["version"] for p in packages if p["name"] == name} == {version}


def test_trainer_uses_processing_class():
    tree = ast.parse((ROOT / "train.py").read_text(encoding="utf-8"))
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "SFTTrainer"
    ]
    assert len(calls) == 1
    args = {kw.arg for kw in calls[0].keywords}
    assert "processing_class" in args
    assert "tokenizer" not in args
