"""Offline pairing and provenance checks for the receipt comparison report."""

import json
import sys
from pathlib import Path

import pytest

import report


def row(sid):
    return {
        "id": sid,
        "image": f"{sid}.png",
        "gt": {"items": [], "total": 123},
        "parsed": {"items": [], "total": 123 if sid == "A" else 0},
        "raw_output": "{}",
    }


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    baseline = tmp_path / "predictions_base.jsonl"
    tuned = tmp_path / "predictions_tuned.jsonl"
    out = tmp_path / "comparison.md"
    argv = ["report.py", "--baseline", str(baseline), "--finetuned", str(tuned)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out), "--examples", "0"])

    def run(left, right):
        for path, rows in [(baseline, left), (tuned, right)]:
            path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
        report.main()
        return out.read_text(encoding="utf-8")

    return run


@pytest.mark.parametrize("left,right", [("AAB", "AB"), ("AB", "ABA")])
def test_duplicate_not_overwritten_or_counted_twice(comparison, tmp_path, left, right):
    previous = tmp_path / "comparison.md"
    previous.write_text("prior report", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        comparison(list(map(row, left)), list(map(row, right)))
    assert previous.read_text(encoding="utf-8") == "prior report"


@pytest.mark.parametrize("right", ["A", "ABC", "AC"])
def test_no_silent_intersection(comparison, right):
    with pytest.raises(ValueError, match="IDs"):
        comparison([row("A"), row("B")], list(map(row, right)))


def test_empty_inputs_have_no_comparison(comparison):
    with pytest.raises(ValueError, match="empty"):
        comparison([], [])


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", " "),
        ("image", ""),
        ("gt", None),
        ("image", "B.png"),
        ("gt", {"items": [], "total": 321}),
    ],
)
def test_invalid_or_conflicting_sample_identity(comparison, field, value):
    with pytest.raises(ValueError, match=field):
        comparison([row("A")], [dict(row("A"), **{field: value})])


def test_boolean_is_not_a_numeric_ground_truth(comparison):
    left, right = row("A"), row("A")
    left["gt"]["items"] = [{"count": 1}]
    right["gt"]["items"] = [{"count": True}]
    with pytest.raises(ValueError, match="gt"):
        comparison([left], [right])


def test_equivalent_numeric_ground_truth_is_allowed(comparison):
    other = dict(row("A"), gt={"total": 123.0, "items": []})
    assert "共同樣本數：1" in comparison([row("A")], [other])


def test_reordered_predictions_without_metadata_do_not_claim_test_or_greedy(comparison):
    text = comparison([row("A"), row("B")], [row("B"), row("A")])
    assert "共同樣本數：2" in text
    assert "| total exact match | 50.0% | 50.0% |" in text
    assert "未核對" in text
    assert "test split" not in text and "greedy" not in text and "相同 prompt" not in text


def write_metadata(tmp_path, **changes):
    config = dict(model="base", split="validation", decoding="greedy", max_new_tokens=32, seed=2)
    for name, cfg in [("base", config), ("tuned", {**config, **changes})]:
        (tmp_path / f"metrics_{name}.json").write_text(
            json.dumps({"n": 1, "config": cfg}), encoding="utf-8"
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("split", "test"),
        ("decoding", "sampling"),
        ("max_new_tokens", 64),
        ("model", "other"),
        ("seed", 3),
    ],
)
def test_conflicting_run_settings_stop_report(comparison, tmp_path, key, value):
    write_metadata(tmp_path, **{key: value})
    with pytest.raises(ValueError, match=key):
        comparison([row("A")], [row("A")])


def test_matching_metadata_cannot_verify_the_prompt(comparison, tmp_path):
    write_metadata(tmp_path)
    text = comparison([row("A")], [row("A")])
    assert "validation" in text and "greedy" in text and "32" in text
    assert "prompt 未核對" in text and "相同 prompt" not in text


def test_original_report_is_reproducible_without_touching_artifacts(tmp_path, monkeypatch):
    root = Path(report.__file__).parent
    monkeypatch.chdir(root)
    out = tmp_path / "comparison.md"
    monkeypatch.setattr(sys, "argv", ["report.py", "--out", str(out)])
    report.main()
    expected = (root / "results/comparison.md").read_text(encoding="utf-8")
    assert "prompt 未核對" in expected
    assert out.read_text(encoding="utf-8") == expected
