"""Receipt schema conversion and tolerant parsing tests (offline only)."""

from __future__ import annotations

import json

import pytest

from src.schema import (
    build_messages,
    canonical_json,
    coerce_to_schema,
    gt_to_target,
    normalize_name,
    parse_count,
    parse_money,
    tolerant_json_parse,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Rp 25.000", 25_000),
        ("1,500,000", 1_500_000),
        ("10,5", 10.5),
        ("(2,000)", -2_000),
        ("2.000-", -2_000),
        (["not available", "3.500"], 3_500),
        (True, None),
        ("N/A", None),
    ],
)
def test_parse_money_handles_cord_variants(raw, expected):
    assert parse_money(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("x2", 2), ("12 pcs", 12), (3.9, 3), ([None, "4x"], 4), (False, None), ("", None)],
)
def test_parse_count_handles_common_formats(raw, expected):
    assert parse_count(raw) == expected


def test_gt_to_target_flattens_sub_items_and_records_anomalies():
    gt_parse = {
        "menu": [
            {
                "nm": ["Nasi", "Goreng"],
                "cnt": "2x",
                "unitprice": "25.000",
                "price": "50,000",
                "sub": [{"nm": "Telur", "cnt": "1", "price": "5.000"}, "bad row"],
            },
            None,
        ],
        "sub_total": [
            {"subtotal_price": "55.000"},
            {"tax_price": "5,5"},
        ],
        "total": {"total_price": "60.500"},
    }

    target, info = gt_to_target(gt_parse)

    assert target == {
        "items": [
            {"name": "Nasi Goreng", "count": 2, "unit_price": 25_000, "price": 50_000},
            {"name": "Telur", "count": 1, "unit_price": None, "price": 5_000},
        ],
        "subtotal": 55_000,
        "discount": None,
        "service": None,
        "tax": 5.5,
        "total": 60_500,
    }
    assert info["sub_items"] == 2
    assert "menu.sub: non-dict item skipped" in info["anomalies"]
    assert "menu: non-dict entry skipped" in info["anomalies"]
    assert "sub_total: list group merged" in info["anomalies"]


def test_tolerant_json_parse_ignores_fences_prose_and_braces_inside_strings():
    output = 'Result:\n```json\n{"items": [{"name": "Set {A}"}], "total": 42}\n```\nextra'
    assert tolerant_json_parse(output) == {
        "items": [{"name": "Set {A}"}],
        "total": 42,
    }


@pytest.mark.parametrize("output", [None, "", "no object", "{broken json}", "[1, 2]"])
def test_tolerant_json_parse_rejects_invalid_output(output):
    assert tolerant_json_parse(output) is None


def test_coerce_to_schema_normalizes_single_item_and_missing_fields():
    coerced = coerce_to_schema(
        {
            "items": {
                "name": ["  ES", "TEH  "],
                "count": "x2",
                "unit_price": "Rp 7.500",
                "price": "15,000",
            },
            "discount": "1,5",
            "total": "13.500",
        }
    )

    assert coerced == {
        "items": [{"name": "ES TEH", "count": 2, "unit_price": 7_500, "price": 15_000}],
        "subtotal": None,
        "discount": 1.5,
        "service": None,
        "tax": None,
        "total": 13_500,
    }


def test_canonical_json_has_stable_schema_order_and_unicode():
    target = {
        "total": 120,
        "items": [{"price": 120, "name": "咖啡", "count": 1, "unit_price": 120}],
    }
    encoded = canonical_json(target)

    assert encoded == (
        '{"items":[{"name":"咖啡","count":1,"unit_price":120,"price":120}],'
        '"subtotal":null,"discount":null,"service":null,"tax":null,"total":120}'
    )
    assert json.loads(encoded)["items"][0]["name"] == "咖啡"


def test_messages_use_image_placeholder_and_shared_prompt():
    messages = build_messages()
    assert messages[0]["role"] == "user"
    assert messages[0]["content"][0] == {"type": "image"}
    assert '"items"' in messages[0]["content"][1]["text"]
    assert normalize_name("  NASI\tGoreng ") == "nasi goreng"
