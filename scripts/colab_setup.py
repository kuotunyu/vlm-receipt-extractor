"""Build Colab installation and validation from the reviewed lock, without installing it."""

import tomllib
from pathlib import Path


def _dependency_version(deps: list[dict], name: str) -> str:
    versions = {dep.get("version") for dep in deps if dep["name"] == name}
    if len(versions) != 1 or None in versions:
        raise ValueError(f"Expected one locked GPU version for {name}")
    return versions.pop()


def install_cell(*, demo: bool) -> str:
    packages = tomllib.loads((Path(__file__).parents[1] / "uv.lock").read_text("utf-8"))["package"]
    project = next(p for p in packages if p["name"] == "vlm-receipt-extractor")
    gpu = project["optional-dependencies"]["gpu"]
    dataset_version = _dependency_version(gpu, "datasets")
    dataset = next(p for p in packages if p["name"] == "datasets" and p["version"] == dataset_version)
    selected = {
        "datasets": dataset_version,
        "fsspec": _dependency_version(dataset["dependencies"], "fsspec"),
    }
    names = [
        "unsloth",
        "unsloth-zoo",
        "transformers",
        "trl",
        "datasets",
        "fsspec",
        "peft",
        "accelerate",
        "bitsandbytes",
    ]
    if demo:
        names.append("gradio")
    pins = []
    for name in names:
        versions = {p["version"] for p in packages if p["name"] == name}
        if name in selected:
            versions.intersection_update({selected[name]})
        if len(versions) != 1:
            raise ValueError(f"Expected one Colab version for {name}")
        pins.append(f"{name}=={versions.pop()}")
    return (
        "%pip install -q " + " ".join(pins) + "\n"
        "from importlib import import_module\nfrom importlib.metadata import version\n"
        f"for spec in {pins!r}:\n"
        '    package, expected = spec.split("==")\n'
        "    if version(package) != expected:\n"
        '        raise RuntimeError(f"{package} version mismatch: restart with a clean runtime")\n'
        "torch = import_module('torch')\n"
        'print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))'
    )
