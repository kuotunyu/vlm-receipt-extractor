"""Field-level scoring tests for receipt extraction predictions."""

from __future__ import annotations

from src.metrics import Tally, align_items, compute_metrics, format_metrics_table, values_equal


def _target(*, total=55_000):
    return {
        "items": [
            {"name": "Nasi Goreng", "count": 2, "unit_price": 25_000, "price": 50_000}
        ],
        "subtotal": 50_000,
        "discount": None,
        "service": None,
        "tax": None,
        "total": total,
    }


def test_compute_metrics_accepts_formatting_only_differences():
    metrics = compute_metrics(
        [
            {
                "gt": _target(),
                "parsed": {
                    "items": [
                        {
                            "name": "  nasi   goreng ",
                            "count": "x2",
                            "unit_price": "25.000",
                            "price": "50,000",
                        }
                    ],
                    "subtotal": "Rp 50.000",
                    "total": "55.000",
                },
            }
        ]
    )

    assert metrics["valid_json_rate"] == 1.0
    assert metrics["total_exact_match"] == 1.0
    assert metrics["overall"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 6}


def test_unparseable_output_counts_all_present_ground_truth_as_false_negatives():
    metrics = compute_metrics([{"gt": _target(), "parsed": None}])

    assert metrics["valid_json_rate"] == 0.0
    assert metrics["overall"]["precision"] == 0.0
    assert metrics["overall"]["recall"] == 0.0
    assert metrics["overall"]["support"] == 6


def test_wrong_value_counts_as_both_false_positive_and_false_negative():
    tally = Tally()
    tally.score(10, 12)
    assert (tally.tp, tally.fp, tally.fn) == (0, 1, 1)


def test_alignment_is_one_to_one_and_prefers_best_name_match():
    gt = [{"name": "coffee"}, {"name": "coffee milk"}]
    pred = [{"name": "coffee milk"}, {"name": "coffee"}, {"name": "unrelated"}]

    matches, used_gt, used_pred = align_items(gt, pred)

    assert matches == [(0, 1), (1, 0)]
    assert used_gt == {0, 1}
    assert used_pred == {0, 1}


def test_numeric_and_text_value_equality_are_type_appropriate():
    assert values_equal(10, 10.0000001)
    assert values_equal("  ES TEH", "es   teh ")
    assert not values_equal(None, None)
    assert not values_equal(10, "ten")


def test_empty_dataset_and_table_rendering_are_stable():
    metrics = compute_metrics([])
    rendered = format_metrics_table(metrics)

    assert metrics["n"] == 0
    assert metrics["overall"]["support"] == 0
    assert "valid_json_rate=0.00%" in rendered
    assert rendered.splitlines()[-1].startswith("overall")
