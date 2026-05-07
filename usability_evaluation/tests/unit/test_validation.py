from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from l4ee.core.models import DatasetSchema
from l4ee.validate.runner import parse_raw_output, validate_prediction_output


class ValidationTests(unittest.TestCase):
    def test_parse_raw_output_with_prefix(self) -> None:
        raw = 'Result: {"id":"x","events":[]}'
        parsed = parse_raw_output(raw)
        self.assertTrue(parsed["parse_ok"])
        self.assertIn("NON_JSON_PREFIX", parsed["error_codes"])

    def test_validate_prediction_output(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]}
                },
            },
            "toy",
        )
        validated = validate_prediction_output(
            {"events": [{"event_type": "Attack", "arguments": [{"role": "Attacker", "text": "Alice"}]}]},
            schema,
        )
        self.assertTrue(validated["schema_ok"])

    def test_validate_prediction_output_role_type_mismatch_and_offset(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]}
                },
            },
            "toy",
        )
        validated = validate_prediction_output(
            {
                "events": [
                    {
                        "event_type": "Attack",
                        "arguments": [
                            {"role": "Place", "text": "Paris", "offset": [0, 5]},
                            {"role": "Attacker", "text": "Alice", "offset": ["a", 5]},
                        ],
                    }
                ]
            },
            schema,
            "Alice attacked Bob.",
        )
        self.assertIn("ILLEGAL_ROLE", validated["error_codes"])
        self.assertIn("OFFSET_FORMAT_ERROR", validated["error_codes"])

    def test_validate_prediction_output_malformed_trigger_offset_does_not_crash(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]}
                },
            },
            "toy",
        )
        validated = validate_prediction_output(
            {
                "events": [
                    {
                        "event_type": "Attack",
                        "trigger": {"text": "attacked", "offset": [5]},
                        "arguments": [{"role": "Attacker", "text": "Alice"}],
                    }
                ]
            },
            schema,
            "Alice attacked Bob.",
        )
        self.assertIn("OFFSET_FORMAT_ERROR", validated["error_codes"])
        self.assertEqual(validated["validated_output"]["events"][0]["trigger"]["start"], None)
        self.assertEqual(validated["validated_output"]["events"][0]["trigger"]["end"], None)

    def test_validate_prediction_output_recovers_offsets_by_exact_text_match(self) -> None:
        schema = DatasetSchema.from_payload(
            {
                "dataset_name": "toy",
                "event_types": {
                    "Attack": {"roles": ["Attacker", "Target"], "core_roles": ["Attacker", "Target"]}
                },
            },
            "toy",
        )
        validated = validate_prediction_output(
            {
                "events": [
                    {
                        "event_type": "Attack",
                        "trigger": {"text": "attacked", "offset": [2, 10]},
                        "arguments": [
                            {"role": "Attacker", "text": "Alice", "offset": [4, 9]},
                            {"role": "Target", "text": "Bob", "offset": [18, 30]},
                        ],
                    }
                ]
            },
            schema,
            "Alice attacked Bob.",
        )
        self.assertTrue(validated["schema_ok"])
        self.assertNotIn("OFFSET_OUT_OF_RANGE", validated["error_codes"])
        self.assertEqual(validated["validated_output"]["events"][0]["trigger"]["start"], 6)
        self.assertEqual(validated["validated_output"]["events"][0]["trigger"]["end"], 14)
        self.assertEqual(validated["validated_output"]["events"][0]["arguments"][0]["start"], 0)
        self.assertEqual(validated["validated_output"]["events"][0]["arguments"][0]["end"], 5)
        self.assertEqual(validated["validated_output"]["events"][0]["arguments"][1]["start"], 15)
        self.assertEqual(validated["validated_output"]["events"][0]["arguments"][1]["end"], 18)
        self.assertEqual(len(validated["offset_grounding_trace"]), 3)


if __name__ == "__main__":
    unittest.main()
