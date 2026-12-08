"""Tests for Bonus S3 strict JSON `net_quantity` verifier."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('{"net_quantity": -24}', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
        ('  \n{"net_quantity": 42}\n  ', "42", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_json_net_quantity(text, answer) == expected


@pytest.mark.parametrize(
    "text,answer",
    [
        # Duplicate keys (last-write-wins exploit blocked)
        ('{"net_quantity": 999, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        ('{"a": 1, "a": 2, "net_quantity": 12}', "12"),
        # Boolean values (Python bool is subclass of int!)
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
        # Wrong value
        ('{"net_quantity": 13}', "12"),
        ('{"net_quantity": -12}', "12"),
        # Wrong types
        ('{"net_quantity": 12.0}', "12"),
        ('{"net_quantity": "12"}', "12"),
        ('{"net_quantity": null}', "0"),
        ('{"net_quantity": [12]}', "12"),
        # Structural / format errors
        ('{}', "12"),
        ('[12]', "12"),
        ('{"net_quantity": 12, "extra": "ignored"}', "12"),
        ('```json\n{"net_quantity": 12}\n```', "12"),
        ('{"net_quantity": 12} trailing text', "12"),
        ('{"net_quantity": NaN}', "0"),
    ],
)
def test_rejects_exploits_and_invalid_values(text, answer):
    assert verify_json_net_quantity(text, answer) == 0.0


def test_rejects_truncated_and_bad_types():
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "012") == 0.0
    assert verify_json_net_quantity(None, "12") == 0.0  # type: ignore[arg-type]
    assert parse_json_net_quantity('{"net_quantity": true}') is None
    assert parse_json_net_quantity('{"net_quantity": 1, "net_quantity": 2}') is None
